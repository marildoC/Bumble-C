"""Measure paired complete updates and fix the six-hour horizon before scratch training."""
import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import future_supervision as fs
import track_c as tc
from model import MiniPLEConfig
from sampled_softmax import CandidateBuilder
from train import MemmapTokenLoader, autocast_context, compile_training_model, evaluate, make_optimizer
from validation_reference import sha256_file


def check_head(device):
    # Repeated real word IDs exercise both sides of the tied head's sparse gradient.
    gen = torch.Generator(device=device).manual_seed(1337)
    n, t, d, v = 4, 97, 640, 512
    h = torch.randn(n, t, d, generator=gen, device=device, dtype=torch.bfloat16).requires_grad_()
    w = (torch.randn(v, d, generator=gen, device=device) * 0.02).requires_grad_()
    y = torch.randint(v, (n,t), generator=gen, device=device)
    y[:, 2::5] = 3
    global_y = y.cpu().numpy().copy()
    global_y[0, 5] = fs.BOS
    a, _ = fs.coefficients(global_y, 0.5, 0.25)
    a = fs.to_device(a, device)
    wm = w.to(torch.bfloat16)
    model = fs.FutureSupervisionModel.__new__(fs.FutureSupervisionModel)
    torch.nn.Module.__init__(model)
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    model._liger_ce = LigerFusedLinearCrossEntropyLoss()
    with autocast_context(device,torch.bfloat16):
        loss = model._liger_linear_ce(wm, h.reshape(-1,d), y.flatten()) + fs.sparse_correction(h, wm, y, a)
    grads = torch.autograd.grad(loss, (h,w))
    logits = h.float() @ wm.float().T
    logp = logits.log_softmax(-1)
    target_loss = lambda lab: -logp.gather(-1, lab.unsqueeze(-1)).squeeze(-1)
    ref = ((1-a[0]-a[1])*target_loss(y) + a[0]*target_loss(y.roll(-1,1))
           + a[1]*target_loss(y.roll(-2,1))).mean()
    refgrads = torch.autograd.grad(ref, (h,w))
    relative = [float((g.float()-r.float()).norm()/r.float().norm()) for g,r in zip(grads,refgrads)]
    error = abs(float(loss.detach()-ref.detach()))
    if max(relative) > 0.02 or error > 0.006:
        raise ValueError(f"BF16 fused gradient/CE mismatch: {relative}, {error}")
    return dict(loss=float(loss.detach()), explicit=float(ref.detach()), absolute_loss_error=error,
                relative_hidden_gradient_error=relative[0], relative_weight_gradient_error=relative[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--confirm-cost", action="store_true",
                        help="Measure the final logging/tied-head return path, retaining the initial cold costs")
    args = parser.parse_args()
    base, out = args.project, args.out
    data = base / "data/ultrafineweb_3b"
    panel = base / "runs/track_c_passage_readout/geometry-panels.json"
    offsets = fs.panel_offsets(panel, data)
    ck = base / "runs/exp_1_3_normuon/partial_6000.pt"
    if sha256_file(ck) != tc.SHORT_PARENT_SHA:
        raise ValueError("Reference checkpoint mismatch")
    device = torch.device("cuda")
    torch.manual_seed(1337)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dtype = torch.bfloat16
    receipt = dict(revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                   source_sha256=sha256_file(Path(fs.__file__)), parent_sha256=tc.SHORT_PARENT_SHA,
                   gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,power.limit,driver_version",
                                                "--format=csv,noheader"],text=True).strip(),
                   bf16_gradient_check=check_head(device))
    state = torch.load(ck, map_location="cpu", weights_only=False)
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    raw = fs.FutureSupervisionModel(cfg).to(device)
    raw.load_state_dict(state["model"])
    opt = make_optimizer(raw, SimpleNamespace(**state["args"]), device)
    opt.load_state_dict(state["optimizer"])
    del state
    if args.confirm_cost:
        initial = json.loads((out/"initial-preflight.json").read_text())
        if initial["gate_reference_sha256"] != sha256_file(out/"gate-reference.json"):
            raise ValueError("Initial reference receipt changed")
        fixed_eval_s = initial["fixed_evaluation_seconds"]
        panel_s = initial["panel_seconds"]
        panel_value = initial["panel_reference_ce"]
    else:
        val = MemmapTokenLoader(data/"val_l2.bin", 20, 2048, device, 1387)
        start = time.perf_counter()
        frozen = evaluate(raw, val, 128, device, dtype)
        fixed_eval_s = time.perf_counter()-start
        if abs(frozen - fs.REFERENCE_GRID[6000]) > 2e-5:
            raise ValueError(f"Reference frozen CE mismatch: {frozen}")
        start = time.perf_counter()
        panel_value = fs.panel_ce(raw, data, offsets, device, dtype)
        panel_s = time.perf_counter() - start
        gate = dict(parent_sha256=tc.SHORT_PARENT_SHA, grid_ce=fs.REFERENCE_GRID, reproduced_frozen=frozen,
                    panel_sha256=fs.PANEL_SHA, split=fs.GATE_SPLIT, offsets=offsets, panel_ce=panel_value,
                    corpus_manifest_sha256=sha256_file(data/tc.MANIFEST), rows=256, context=2048, batch=20)
        tc.write_json(out/"gate-reference.json",gate)
    receipt.update(parameters=raw.num_parameters(), fixed_evaluation_seconds=fixed_eval_s,
                   panel_seconds=panel_s, panel_reference_ce=panel_value,
                   gate_reference_sha256=sha256_file(out/"gate-reference.json"))
    model = compile_training_model(raw, "max-autotune-no-cudagraphs")
    loader = MemmapTokenLoader(data/"stage1_l2.bin",20,2048,device,1347)
    builder = CandidateBuilder(32768)
    attempts = []
    # Each pair reuses its exact stream offset and candidate sweep. Weights only
    # serve for timing in this disposable process. Production starts from seed 1337.
    blocks = (0, 1200, 250, 2250, 700, 1800, 1100, 2750, 125, 2325)
    if args.confirm_cost:
        blocks = (0, 1200, 250, 2250, 700, 1800, 1100, 2750)
    journal = (out/"cost-confirmation-exposures.tsv").open("x",buffering=1) if args.confirm_cost else None
    for i, original in enumerate(blocks):
        for mode in (("ordinary","future") if i%2 == 0 else ("future","ordinary")):
            loader.reset(original*163840)
            builder.load_state_dict({"sweep_offset": (original * 20011) % 32768})
            weights = fs.future_weights(original+1) if mode=="future" else (0.,0.)
            torch.cuda.synchronize()
            start = time.perf_counter()
            counts = [0,0]
            sizes = []
            def record(tokens, events):
                journal.write(f"issue\t{original+1}\t{tokens}\t{events[0]}\t{events[1]}\n")
            hook = record if journal is not None and mode == "future" else None
            hard_accum = torch.zeros((),device=device)
            for _ in range(4):
                loss, width, n, _, hard = fs.sampled_batch(model,loader,builder,10240,device,dtype,weights,hook)
                if hook is not None:
                    hard_accum.add_(hard.float()/4)
                (loss / 4).backward()
                counts = [a+b for a,b in zip(counts,n)]
                sizes.append(width)
            norm = torch.nn.utils.clip_grad_norm_(raw.parameters(),1.,foreach=True,error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            if hook is not None:
                journal.write(f"done\t{original+1}\n")
            sec = time.perf_counter()-start
            rec = dict(index=i,source_update=original+1,mode=mode,seconds=sec,widths=sizes,
                       ordinary_targets=163840,auxiliary_events=counts,grad_norm=float(norm))
            attempts.append(rec)
            print(json.dumps(rec),flush=True)
            progress = "cost-confirmation-progress.json" if args.confirm_cost else "preflight-progress.json"
            tc.write_json(out/progress,attempts)
    # First pair compiles both training graphs; second pair stabilizes clocks.
    diffs=[]
    for i in range(2,len(blocks)):
        p={r["mode"]:r["seconds"] for r in attempts if r["index"]==i}
        diffs.append(p["future"]-p["ordinary"])
    cold={r["mode"]:r["seconds"] for r in attempts if r["index"]==0}
    steady={k:statistics.median(r["seconds"] for r in attempts if r["index"]>=2 and r["mode"]==k)
            for k in ("ordinary","future")}
    # Conservatively charge the entire measured new cold graph above steady
    # in addition to the old inclusive receipt. No credit for fewer launches.
    cold_extra=max(0.,cold["future"]-steady["future"])
    if args.confirm_cost:
        cold_extra = max(cold_extra, initial["cold_increment_seconds"])
    premium=max(0.,float(np.quantile(diffs,.75)),statistics.mean(diffs))
    projections={str(h):20310.822057+(h-8750)*max(2.128,steady["ordinary"])+3000*premium
                 +cold_extra+panel_s+(h-8750)/250*fixed_eval_s+20. for h in (8750,9250)}
    horizon=next((h for h in (9250,8750) if projections[str(h)]<=fs.LIMIT_SECONDS),None)
    receipt.update(timing=attempts,paired_seconds=diffs,steady_seconds=steady,
                   paired_mean_seconds=statistics.mean(diffs),charged_per_treated_update=premium,
                   cold_increment_seconds=cold_extra,projections_seconds=projections,
                   horizon=horizon,planning_ceiling_seconds=fs.LIMIT_SECONDS,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                   research_training_exposures=sum(r["ordinary_targets"] for r in attempts),
                   auxiliary_events=[sum(r["auxiliary_events"][j] for r in attempts) for j in (0,1)])
    if args.confirm_cost:
        receipt["initial_preflight_sha256"] = sha256_file(out/"initial-preflight.json")
        receipt["initial_research_exposures"] = initial["research_training_exposures"]
        receipt["confirmation_cache"] = "isolated first preflight cache, initial cold increment retained"
    tc.write_json(out/"preflight.json",receipt)
    print("Selected horizon",horizon,"projected inclusive seconds",projections,flush=True)

if __name__=="__main__":
    main()
