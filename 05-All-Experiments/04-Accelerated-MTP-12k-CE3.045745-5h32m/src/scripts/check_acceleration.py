"""Fixed-state RTX 3090 comparison. Never updates model weights or advances a training run."""
import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import future_supervision as fs
import train
from model import MiniPLEConfig
from sampled_softmax import CandidateBuilder
from scripts.run_future_supervision import GPU, gpu_idle
from validation_reference import sha256_file

ANCHORS = {
    3000: ("milestone_3000.pt", "ebe36a40b41d52b911d8d5c440ac9c1954486d54bce5342c1b9c0d6e60d0276f"),
    6000: ("milestone_6000.pt", "8eee43d660390e3d98422413c8d5b6d2587aeb25af5f14143ca3a73c327b23e1"),
    9000: ("latest.pt", "34a7be214eb2f2e49466095c9761e3ff3b7712175eb3b2d3dd21d2503b2e65ae"),
    9250: ("partial_9250.pt", "27bb21fc3d975c6fa86e104ba2f44a9a19c722dcb84ebfa669f7db1a552491b5"),
    4738: ("update-4738.pt", "dcd45b101abc1278ca637c1963f69178b63b797ab646d3fb89ce1377962b76ce"),
}
CORPUS = "84c04b007c58caad8626253ddc00f8c24b20119b619c74931d212a50a5db47fa"


def emit(**info):
    print(json.dumps(info, allow_nan=False), flush=True)


def setup(args):
    gpu_idle()
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("Select exactly one allocated BF16 CUDA device")
    gpu = subprocess.check_output(["nvidia-smi", "-i", GPU, "--query-gpu=name,uuid,power.limit,driver_version",
                                   "--format=csv,noheader"], text=True).strip()
    if "RTX 3090" not in gpu:
        raise ValueError(gpu)
    torch.manual_seed(1337)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.data = args.project / "data/ultrafineweb_3b"
    args.parent = args.project / "runs/track_c_temporary_multitoken"
    if sha256_file(args.data / "track_c_manifest.json") != CORPUS:
        raise ValueError("Unexpected corpus")
    cfg = MiniPLEConfig(attn_backend="flash", loss_backend="liger")
    raw = fs.FutureSupervisionModel(cfg).cuda().train()
    if raw.num_parameters() != 146496016:
        raise ValueError("Parameter count changed")
    emit(kind="setup", gpu=gpu, torch=torch.__version__, arm=args.arm, seed=1337, training_updates=0,
         sources={p.name: sha256_file(p) for p in sorted(ROOT.glob("*.py"))},
         verifier=sha256_file(Path(__file__)), corpus=CORPUS,
         precision_verifier=sha256_file(ROOT / "scripts/precision_reference.py"))
    return raw


def restore(raw, args, anchor):
    # Read only trusted local checkpoints after verifying the file identity.
    ck = None
    if anchor:
        name, digest = ANCHORS[anchor]
        path = (args.stress_dir if anchor == 4738 else args.parent) / name
        if sha256_file(path) != digest:
            raise ValueError(path)
        ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        if ck["step"] + 1 != anchor:
            raise ValueError("Anchor step mismatch")
        raw.load_state_dict(ck["model"])
    opt = train.MuonAdamW(raw, lr=.0006, muon_lr=.0008, weight_decay=.1, betas=(.9, .95),
                          normuon=True, compile_ns=False)
    if ck:
        opt.load_state_dict(ck["optimizer"])
    device = torch.device("cuda")
    loader = train.MemmapTokenLoader(args.data / "stage1_l2.bin", 20, 2048, device, 1347)
    builder = CandidateBuilder(32768)
    if anchor:
        loader.load_state_dict(ck["loader_states"]["stage1"])
        builder.load_state_dict(ck["loader_states"]["sampled_softmax"])
    # Stable L2 is exhausted at 9250. Use the same fixed L2 panel as the 6000 full-head check.
    if anchor == 9250:
        loader.reset(6000 * 163840)
    return opt, loader, builder


def measure(raw, runner, args, anchor, opt, loader, builder):
    from contextlib import nullcontext
    sampled = anchor not in (6000, 9000, 9250)
    modern = args.arm in ("continuous", "fp16")
    if modern:
        from range_execution import make_scaler
        scaler = make_scaler("cuda", torch.bfloat16, args.arm)
    if args.arm == "parent" or args.arm == "phased" and not sampled:
        region = nullcontext
    else:
        from range_execution import decoder_math
        region = decoder_math
    weights = fs.future_weights(anchor + 1)
    state, sweep = loader.state_dict(), builder.state_dict()
    versions = [p._version for p in raw.parameters()]
    times = []
    torch.cuda.reset_peak_memory_stats()
    reps = args.reps if anchor in (0, 3000, 6000) else 1
    for _ in range(reps + 1):
        loader.load_state_dict(state)
        builder.load_state_dict(sweep)
        torch.cuda.synchronize()
        start = time.monotonic()
        raw.zero_grad(set_to_none=True)
        losses, hard, widths, events = [], [], [], []
        with region():
            if hasattr(runner, "prepare_update"):
                runner.prepare_update(full=not sampled)
            for _ in range(4):
                loss, width, counts, n, native = fs.sampled_batch(
                    runner, loader, builder, 10240 if sampled else 0, torch.device("cuda"), torch.bfloat16, weights)
                losses.append(loss.detach())
                hard.append(native.detach())
                widths.append(width)
                events.append(counts)
                mean = loss / 4
                (scaler.scale(mean) if modern else mean).backward()
        if modern:
            scaler.unscale_(opt)
            scaler.update()  # Reset only the scaler. Reject any invalid norm below.
        if not torch.isfinite(torch.stack(losses).mean()).item():
            raise ValueError("Nonfinite loss")
        # No clipping or optimizer mutation. Apply the clipping factor only in the shadow calculation.
        norm = torch.nn.utils.get_total_norm([p.grad for p in raw.parameters()], error_if_nonfinite=True)
        torch.cuda.synchronize()
        times.append(time.monotonic() - start)
    if versions != [p._version for p in raw.parameters()] or loader.pos != state["pos"] + 163840:
        raise ValueError("Model changed or loader did not replay the same inputs")
    fingerprint = dict(anchor=anchor, pos=state["pos"], sweep=sweep, end_sweep=builder.state_dict(),
                       widths=widths, events=events)
    snapshot = args.cache / f"{anchor}.pt"
    emit(kind="group", arm=args.arm, inputs=fingerprint, seconds=times, median=statistics.median(times[1:]),
         loss=float(torch.stack(losses).mean()), hard=float(torch.stack(hard).mean()), grad_norm=float(norm),
         allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
         free=torch.cuda.mem_get_info()[0], optimizer_entries=len(opt.state))
    if args.arm == "parent":
        with snapshot.open("xb") as stream:
            torch.save((fingerprint, {k: p.grad.cpu() for k, p in raw.named_parameters()}), stream)
    elif anchor != 9000:
        reference, grads = torch.load(snapshot, map_location="cpu", weights_only=True, mmap=True)
        if fingerprint != reference:
            raise ValueError("Reference inputs differ")
        compare(raw, opt, grads, anchor)
    if modern:
        truth = args.cache / f"precision-{anchor}.pt"
        reference, grads = torch.load(truth, map_location="cpu", weights_only=True, mmap=True)
        if fingerprint != reference:
            raise ValueError("High precision reference input mismatch")
        compare(raw, opt, grads, anchor, kind="precision_comparison")
    replay = None
    if args.audit and anchor == 3000 and args.arm != "parent":
        replay = {k: p.grad.cpu() for k, p in raw.named_parameters()}
    raw.zero_grad(set_to_none=True)
    return replay


@torch.no_grad()
def compare(raw, opt, reference, anchor, kind="comparison"):
    # Use the actual NorMuon bucket calculation on scratch buffers and zero
    # destinations, to measure pre-decay directions without stepping the optimizer.
    from muon import update_bucket
    stats = {}
    def metric(name, a, b):
        a, b = a.flatten(), b.flatten()
        stats[name] = torch.stack((a @ a, b @ b, a @ b, (a-b).square().sum()))

    params = dict(raw.named_parameters())
    incoming = {name: g.cuda() for name, g in reference.items()}
    for name, p in params.items():
        metric(name, incoming[name], p.grad)
    ref_clip = (1. / (torch.nn.utils.get_total_norm(list(incoming.values())) + 1e-6)).clamp(max=1.)
    clip = (1. / (torch.nn.utils.get_total_norm([p.grad for p in params.values()]) + 1e-6)).clamp(max=1.)
    group = opt.param_groups[0]
    for name, sizes in zip(group["param_names"], group["splits"]):
        p = params[name]
        state = opt.state.get(p, {})
        offset = 0
        for size in sizes:
            sl = slice(offset, offset+size)
            def direction(g, scale):
                dest = torch.zeros_like(g[sl])
                momentum = state["momentum_buffer"][sl].clone() if state else dest.clone()
                row = state["row_second_moment"][sl].clone() if state else dest.new_zeros(size, 1)
                update_bucket([dest], [g[sl]*scale], [momentum], 1., group["momentum"], 0.,
                              group["ns_steps"], [row])
                return dest
            metric(f"direction/{name}/{offset}", direction(incoming[name], ref_clip), direction(p.grad, clip))
            offset += size

    def summary(row):
        aa, bb, ab, dd = row
        if not all(map(math.isfinite, row)):
            raise ValueError("Nonfinite gradient comparison")
        return dict(norm=math.sqrt(aa), candidate=math.sqrt(bb),
                    cosine=ab/math.sqrt(aa*bb) if aa*bb else float(aa == bb),
                    relative=math.sqrt(dd/aa) if aa else None)
    all_stats = torch.stack(list(stats.values())).double().cpu()
    by_name = {k: summary(v) for k, v in zip(stats, all_stats.tolist())}
    emit(kind=kind, anchor=anchor, total=summary(all_stats[:len(params)].sum(0).tolist()),
         direction_total=summary(all_stats[len(params):].sum(0).tolist()),
         details=by_name)


@torch.no_grad()
def audit_score(raw, args, anchor):
    from future_run import FutureRun
    device = torch.device("cuda")
    val = train.MemmapTokenLoader(args.data / "val_l2.bin", 20, 2048, device, 1387)
    probe = FutureRun.__new__(FutureRun)
    torch.cuda.synchronize()
    start = time.monotonic()
    with probe.health_probe(raw):
        ce = train.evaluate(raw, val, 128, device, torch.bfloat16)
    torch.cuda.synchronize()
    emit(kind="validation", anchor=anchor, ce=ce, seconds=time.monotonic()-start, **probe.health)
    if anchor == 9250 and abs(ce - 3.0841070264577866) > 1.e-6:
        raise ValueError("Frozen endpoint score changed")


@torch.no_grad()
def audit_optimizer(raw, args, candidate):
    """Time the real compiled kernels on an independent, never-forwarded scratch copy.

    Restore all inputs before each measurement. The trainer and the evaluated
    models never receive these outputs. The gradient here was already checked
    on the exact next four microbatches at the 3000 anchor.
    """
    scratch = fs.FutureSupervisionModel(raw.cfg).cuda()
    optimizer = train.MuonAdamW(scratch, lr=.0006, muon_lr=.0008, weight_decay=.1,
                                betas=(.9, .95), normuon=True, compile_ns=True)
    name, digest = ANCHORS[3000]
    if sha256_file(args.parent / name) != digest:
        raise ValueError("Optimizer source changed")
    checkpoint = args.parent / name
    _, grads = torch.load(args.cache / "3000.pt", map_location="cpu", mmap=True, weights_only=True)
    seconds = []
    baseline = {}
    agreement = {}
    for i in range(1 + max(6, args.reps)):
        # No previous scratch result is ever an operand in the next calculation.
        source = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
        scratch.load_state_dict(source["model"])
        optimizer.load_state_dict(source["optimizer"])
        for name, p in scratch.named_parameters():
            p.grad = (candidate if i and candidate is not None else grads)[name].cuda()
        optimizer.record_diagnostics = i == 0
        torch.cuda.synchronize()
        start = time.monotonic()
        torch.nn.utils.clip_grad_norm_(scratch.parameters(), 1., foreach=True, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        seconds.append(time.monotonic() - start)
        if not torch.stack([p.isfinite().all() for p in scratch.parameters()]).all().item():
            raise ValueError("Nonfinite scratch optimizer output")
        if i < 2:
            for name, p in scratch.named_parameters():
                delta = p - source["model"][name].cuda()
                if not i:
                    baseline[name] = delta
                else:
                    ref = baseline[name]
                    agreement[name] = torch.stack((ref.square().sum(), delta.square().sum(),
                                                   (ref * delta).sum(), (delta - ref).square().sum()))
    values = torch.stack(list(agreement.values())).double().cpu()
    aa, bb, ab, dd = values.sum(0).tolist()
    cosines = values[:,2] / (values[:,0] * values[:,1]).sqrt().clamp_min(1.e-30)
    worst = int(cosines.argmin())
    delta_summary = dict(tensors=len(values), cosine=ab/math.sqrt(aa*bb), relative=math.sqrt(dd/aa),
                         min_cosine=float(cosines[worst]), parameter=list(agreement)[worst])
    emit(kind="shadow", anchor=3000, seconds=seconds, median=statistics.median(seconds[1:]),
         actual_delta=delta_summary,
         training_updates=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--stress-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=("parent", "wide", "phased", "continuous", "fp16"), required=True)
    parser.add_argument("--reps", default=5, type=int)
    parser.add_argument("--audit", action="store_true", help="Replay validation and time isolated optimizer algebra")
    args = parser.parse_args()
    if args.arm == "parent" and args.audit:
        parser.error("Use --audit on the candidate and the read-only parent snapshots")
    if args.reps < 1:
        parser.error("Provide at least one warm repetition")
    start = time.monotonic()
    raw = setup(args)
    mode = "max-autotune-no-cudagraphs"
    if args.arm == "parent":
        runner = train.compile_training_model(raw, mode)
    else:
        from range_execution import RangeScaledTrainingModel
        runner = RangeScaledTrainingModel(raw, mode, args.arm)
    replay = None
    anchors = (0, 3000, 6000, 9250, 4738)
    if args.arm in ("continuous", "fp16"):
        anchors += (9000,)
    for anchor in anchors:
        opt, loader, builder = restore(raw, args, anchor)
        result = measure(raw, runner, args, anchor, opt, loader, builder)
        if result is not None:
            replay = result
        del opt
        if args.audit and anchor:
            audit_score(raw, args, anchor)
    if args.audit:
        audit_optimizer(raw, args, replay)
    emit(kind="finish", training_updates=0, seconds=time.monotonic()-start)


if __name__ == "__main__":
    main()
