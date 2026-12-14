"""Compare gradients at the trusted fixed MTP anchor on cropped CPU or full-shape RTX 3090 inputs."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import future_supervision as fs
import track_c as tc
import train
from future_run import FutureRun
from model import MiniPLEConfig
from range_execution import RangeScaledTrainingModel, decoder_math
from sampled_softmax import CandidateBuilder
from validation_reference import sha256_file


def compare(reference, model):
    metrics = {}
    totals = [0., 0., 0., 0.]
    for name, p in model.named_parameters():
        a = reference.pop(name).reshape(-1)
        b = p.grad.detach().cpu().reshape(-1)
        # Bound temporary memory even for the full PLE table.
        aa = bb = ab = dd = 0.
        for start in range(0, a.numel(), 1 << 20):
            x = a[start:start + (1 << 20)].double()
            y = b[start:start + (1 << 20)].double()
            aa += torch.dot(x, x).item()
            bb += torch.dot(y, y).item()
            ab += torch.dot(x, y).item()
            dd += (x - y).square().sum().item()
        if not math.isfinite(aa + bb + ab + dd) or min(aa, bb) <= 0:
            raise ValueError(f"Nonfinite or missing gradient: {name}")
        metrics[name] = dict(cosine=ab / math.sqrt(aa * bb), relative_l2=math.sqrt(dd / aa))
        for i, v in enumerate((aa, bb, ab, dd)):
            totals[i] += v
    aa, bb, ab, dd = totals
    worst = min(metrics, key=lambda k: metrics[k]["cosine"])
    return dict(parameter_tensors=len(metrics), reference_norm=math.sqrt(aa), candidate_norm=math.sqrt(bb),
                cosine=ab / math.sqrt(aa * bb), relative_l2=math.sqrt(dd / aa),
                worst_tensor=worst, worst=metrics[worst],
                block7_sink=metrics["blocks.7.attn.sink_logits"],
                last_layer={k: v for k, v in metrics.items() if k.startswith("blocks.17.")})


def inspect(project, plan, scratch, device):
    production = device.type == "cuda"
    hardware = None
    if production:
        from scripts.run_future_supervision import GPU, gpu_idle
        gpu_idle()
        hardware = subprocess.check_output(["nvidia-smi", "-i", GPU,
            "--query-gpu=name,uuid,power.limit,driver_version", "--format=csv,noheader"], text=True).strip()
    parent = project / "runs/track_c_temporary_multitoken"
    data = project / "data/ultrafineweb_3b"
    original = json.loads((parent / "environment-at-launch.json").read_text())
    command = original["command"]
    anchor = parent / "milestone_3000.pt"
    argv = command[command.index("train.py"):] + ["--out-dir", str(scratch), "--data-dir", str(data),
              "--range-scaled-mlp", "--branch-from", str(anchor), "--stop-after-update", "4250"]
    with patch.object(sys, "argv", argv):
        args = train.parse_args()
    sid = "fixed-weight-inspection"
    seg = scratch / "segments" / sid
    seg.mkdir(parents=True)
    for artifact in ("preflight.json", "gate-reference.json"):
        shutil.copyfile(plan / artifact, scratch / artifact)
    sources = {f: sha256_file(ROOT / f) for f in tc.training_sources(True, True)}
    tc.write_json(seg / "environment.json", dict(run_id=sid, command=argv, source_sha256=sources,
                                                 corpus=json.loads((data / tc.MANIFEST).read_text())))
    (scratch / "attempts.jsonl").write_text(json.dumps({"segment": sid}) + "\n")
    with patch.dict(os.environ, MINIPLE_LAUNCH_NS=str(time.monotonic_ns()), MINIPLE_SEGMENT=sid):
        meter = tc.RunMeter(args)
    future = FutureRun(args, meter, data, train.load_metadata(data))
    try:
        ck = meter.load_checkpoint(args, anchor)
        future.restore(ck["track_c"]["future_supervision"])
    finally:
        future.journal.close()
    states = ck["loader_states"]
    cfg = MiniPLEConfig.from_checkpoint(ck["model_config"])
    if production:
        if (torch.cuda.device_count() != 1 or "RTX 3090" not in torch.cuda.get_device_name(device)
                or not torch.cuda.is_bf16_supported()):
            raise ValueError("Select the allocated BF16-capable RTX 3090 for the full-shape probe")
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        cfg.attn_backend, cfg.loss_backend = "sdpa", "chunked"
    model = fs.FutureSupervisionModel(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    opt = train.make_optimizer(model, args, device)
    opt.load_state_dict(ck["optimizer"])
    inherited = dict(step=meter.parent["step"], targets=meter.tokens, prefix_sha256=meter.parent["sha256"],
                     prefix_seconds=tc.future_prefix_seconds(scratch, "candidate", True),
                     auxiliary_events=[future.second, future.third], optimizer_version=ck["optimizer"]["muon_version"],
                     optimizer_groups=[g["kind"] for g in opt.param_groups], normuon_state_entries=len(opt.state),
                     adamw_state_entries=len(opt.adamw.state),
                     empty_scaler=ck["scaler"] == {}, cuda_rng_present="cuda_rng" in ck,
                     corpus_sha256=sha256_file(data / tc.MANIFEST), sweep_offset=states["sampled_softmax"]["sweep_offset"])
    del ck
    if not production:
        del opt
    loader = train.MemmapTokenLoader(data / "stage1_l2.bin", 20, 2048, torch.device("cpu"), args.seed + 10)
    loader.load_state_dict(states["stage1"])
    builder = CandidateBuilder(cfg.vocab_size)
    builder.load_state_dict(states["sampled_softmax"])
    inherited["source_start"] = loader.pos
    batches, widths = [], []
    digest = hashlib.sha256()
    for _ in range(4):
        x, y, full_y = loader.next_batch(return_cpu_targets=True)
        words, positions, width = builder.build(10240, full_y)
        for array in (full_y, words, positions):
            digest.update(array.tobytes())
        widths.append(width)
        if not production:
            x, y, positions = x[:1, :128], y[:1, :128], positions[:128]
        batches.append((x.contiguous().to(device), y.contiguous().to(device),
                        dict(sampled_candidates=torch.from_numpy(words).to(device),
                             sampled_targets=torch.from_numpy(positions).to(device))))
    if (fs.future_weights(3001) != (0., 0.) or widths != [10240] * 4 or inherited["step"] != 3000
            or inherited["targets"] != 491520000 or inherited["auxiliary_events"] != [489707143, 244361269]):
        raise ValueError("Unexpected checkpoint, supervision or candidate regime")

    losses, timings = {}, {}
    reference = {}
    phases = ("parent", "candidate", "candidate_warm") if production else ("parent", "candidate")
    for kind in phases:
        model.train()
        if kind == "parent":
            runner = train.compile_training_model(model, args.compile_mode) if production else model
        elif kind == "candidate":
            if production:
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            runner = RangeScaledTrainingModel(model, mode=args.compile_mode if production else None)
        if production:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        model.zero_grad(set_to_none=True)
        values = []
        with decoder_math() if production and kind != "parent" else nullcontext():
            for x, y, kwargs in batches:
                with torch.autocast(device.type, torch.bfloat16):
                    loss = runner(x, y, **kwargs)
                values.append(loss.detach())
                (loss / 4).backward()
        if production:
            torch.cuda.synchronize(device)
            timings[kind] = dict(seconds=time.perf_counter()-start, peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                                 peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
        losses[kind] = [v.item() for v in values]
        # Identical parent scoring route with and without the training-only flag.
        model.eval()
        with torch.no_grad(), torch.autocast(device.type, torch.bfloat16):
            native = model(batches[0][0][:1, :128], batches[0][1][:1, :128]).item()
        if kind == "parent":
            native_parent = native
            reference = {name: p.grad.detach().cpu() for name, p in model.named_parameters()}
        elif native != native_parent:
            raise ValueError("Raw evaluation differs at identical weights")
    agreement = compare(reference, model)
    method = ("RTX 3090, four complete 20 x 2048 microbatches, resident restored optimizer state, compiled BF16 parent and cold/warm compiled candidate"
              if production else "CPU BF16 eager SDPA; production widths and weights; four ordered 1 x 128 row prefixes with negatives selected on complete 20 x 2048 batches")
    return dict(method=method, device=str(device),
                training_updates=0, torch=str(torch.__version__), parameters=model.num_parameters(), inherited=inherited,
                batch_and_sampler_digest=digest.hexdigest(), sampled_widths=widths,
                positions_per_fixed_weight_readout=sum(x.numel() for x, _, _ in batches),
                sampled_ce_by_micro=losses, mean_sampled_ce_difference=sum(losses["candidate"])/4-sum(losses["parent"])/4,
                raw_full_head_ce_on_first_crop=dict(parent=native_parent, candidate=native),
                gradient_agreement=agreement, sources=sources, cuda_timings=timings, gpu=hardware,
                scope="No optimizer application, data loading in timers, learning curve or frozen-protocol CE measurement")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="CUDA explicitly selects the full-shape fixed-weight hardware check")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh diagnostic output")
    with tempfile.TemporaryDirectory() as tmp:
        cache = dict(TORCHINDUCTOR_CACHE_DIR=tmp+"/inductor", TRITON_CACHE_DIR=tmp+"/triton",
                     CUDA_CACHE_PATH=tmp+"/cuda", TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE="0",
                     TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE="0")
        with patch.dict(os.environ, cache):
            result = inspect(args.project.resolve(), args.plan.resolve(), Path(tmp), torch.device(args.device))
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: result["gradient_agreement"][k] for k in ("cosine", "relative_l2", "worst_tensor", "worst")}))
