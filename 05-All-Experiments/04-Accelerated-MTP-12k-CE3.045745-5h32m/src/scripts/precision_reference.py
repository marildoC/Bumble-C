"""Independent fixed-state VJP. Healthy eager BF16 decoder and chunked FP32 output.

No optimizer update. Use the same positions and sampled vocabulary as the compiled
measurements. Recompute each decoder block separately to retain K=40960 on 24 GiB.
"""
import argparse
import math
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import future_supervision as fs
from scripts.check_acceleration import ANCHORS, emit, restore, setup


@torch.no_grad()
def output_vjp(hidden, weight, targets, alpha, chunk=2048):
    """Gradient of one microbatch mean. Weight is the actual sampled/full FP32 table."""
    labels = targets.reshape(-1)
    n = labels.numel()
    h = hidden.float().reshape(n, -1)
    assert weight.dtype == torch.float32 and len(h) == n
    dh, dw = torch.empty_like(h), torch.zeros_like(weight)
    ce = h.new_zeros(())
    total = h.new_zeros(())
    if alpha is not None:
        a2, a3 = alpha.reshape(2, n)
        # Row ends and BOS transitions have zero coefficient; do not wrap indices.
        last = torch.arange(n, device=h.device)
        last = last - last % hidden.shape[1] + hidden.shape[1] - 1
        future = [(a, labels[torch.minimum(torch.arange(n, device=h.device)+i, last)])
                  for i, a in enumerate((a2, a3), 1)]
    for start in range(0, n, chunk):
        s = slice(start, start+chunk)
        x, y = h[s], labels[s]
        logits = x @ weight.T
        idx = torch.arange(len(y), device=h.device)
        actual = logits[idx, y]
        hard = (logits.logsumexp(1) - actual).sum()
        ce += hard
        total += hard
        g = logits.softmax(1)
        g[idx, y] -= 1.
        if alpha is not None:
            for a, later in future:
                total += ((actual - logits[idx, later[s]]) * a[s]).sum()
                g[idx, y] += a[s]
                g[idx, later[s]] -= a[s]
        g /= n
        dh[s] = g @ weight
        dw.addmm_(g.T, x)
    return total/n, ce/n, dh.view_as(hidden), dw


def derivatives(raw, x, y, ids, alpha, aggregate):
    def cast():
        return torch.autocast("cuda", dtype=torch.bfloat16)

    def inputs():
        e = raw._cast_embedding_activation(raw.token_embedding(x))
        return e * math.sqrt(raw.cfg.d_model), raw._build_ple(x, e)

    def collect(params, grads):
        for p, g in zip(params, grads, strict=True):
            aggregate[p].add_(g)

    with torch.no_grad(), cast():
        z, memory = inputs()
        layers = []
        for i, block in enumerate(raw.blocks):
            layers.append(z)
            z = block(z, memory[:, :, i], raw.local_mask)
        h = raw.final_norm(z).to(z.dtype)
    w = raw.token_embedding.weight
    table = w.detach() if ids is None else w.detach().index_select(0, ids)
    loss, hard, dh, dw = output_vjp(h, table, y, alpha)
    if ids is None:
        aggregate[w].add_(dw, alpha=.25)
    else:
        aggregate[w].index_add_(0, ids, dw, alpha=.25)
    z.requires_grad_()
    with cast():
        last = raw.final_norm(z).to(z.dtype)
    params = list(raw.final_norm.parameters())
    v, *gs = torch.autograd.grad(last, [z]+params, (dh*.25).to(z.dtype))
    collect(params, gs)
    dm = torch.empty_like(memory)
    for i in reversed(range(len(layers))):
        b = raw.blocks[i]
        a = layers[i].detach().requires_grad_()
        p = memory[:, :, i].detach().requires_grad_()
        with cast():
            out = b(a, p, raw.local_mask)
        params = list(b.parameters())
        v, gp, *gs = torch.autograd.grad(out, [a, p]+params, v)
        collect(params, gs)
        dm[:, :, i] = gp
    with cast():
        start, m = inputs()
    params = [w, raw.ple_embedding.weight, raw.ple_context_proj.weight, raw.ple_context_norm.weight]
    collect(params, torch.autograd.grad((start, m), params, (v, dm)))
    return loss, hard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "stress-dir", "cache"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    args.arm = "fp32-head"
    start = time.monotonic()
    raw = setup(args)
    torch.backends.cuda.matmul.allow_tf32 = False
    for anchor in (0, *ANCHORS):
        opt, loader, builder = restore(raw, args, anchor)
        del opt
        versions = [p._version for p in raw.parameters()]
        grads = {p: torch.zeros_like(p) for p in raw.parameters()}
        pos, sweep = loader.pos, builder.state_dict()
        width = 0 if anchor in (6000, 9000, 9250) else 10240
        weights = fs.future_weights(anchor+1)
        losses, native, widths, events = [], [], [], []
        for _ in range(4):
            x, y, cpu = loader.next_batch(return_cpu_targets=True)
            ix, mapped, size = builder.build(width, cpu)
            ids = None if ix is None else torch.from_numpy(ix).cuda()
            target = y if ids is None else torch.from_numpy(mapped).cuda()
            coeff, counts = (None, (0, 0))
            if any(weights):
                arr, counts = fs.coefficients(cpu.reshape(y.shape), *weights)
                coeff = torch.from_numpy(arr).cuda()
            loss, hard = derivatives(raw, x, target, ids, coeff, grads)
            losses.append(loss)
            native.append(hard)
            widths.append(size)
            events.append(counts)
        assert versions == [p._version for p in raw.parameters()]
        assert all(p.grad is None for p in raw.parameters()) and loader.pos == pos+163840
        norm = torch.nn.utils.get_total_norm(list(grads.values()), error_if_nonfinite=True)
        fingerprint = dict(anchor=anchor, pos=pos, sweep=sweep, end_sweep=builder.state_dict(),
                           widths=widths, events=events)
        with (args.cache/f"precision-{anchor}.pt").open("xb") as file:
            torch.save((fingerprint, {k:grads[p].cpu() for k,p in raw.named_parameters()}), file)
        emit(kind="precision", inputs=fingerprint, loss=float(torch.stack(losses).mean()),
             hard=float(torch.stack(native).mean()), norm=float(norm), tensors=len(grads),
             checkpoint_sha256=ANCHORS[anchor][1] if anchor else None)
        del grads
    emit(kind="finish", training_updates=0, seconds=time.monotonic()-start)


if __name__ == "__main__":
    main()
