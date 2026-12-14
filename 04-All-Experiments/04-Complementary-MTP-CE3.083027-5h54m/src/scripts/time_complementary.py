"""Price the matched 9,250-update trajectory with paired, disposable full 3090 updates."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import future_supervision as fs
import track_c as tc
from model import MiniPLEConfig
from sampled_softmax import CandidateBuilder
from train import MemmapTokenLoader, autocast_context, compile_training_model, make_optimizer
from validation_reference import sha256_file
from run_future_supervision import gpu_idle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    project, out = args.project, args.out
    gpu_idle()
    data = project / "data/ultrafineweb_3b"
    previous = project / "runs/track_c_temporary_multitoken"
    anchor = previous / "milestone_6000.pt"
    manifest_sha = sha256_file(data/tc.MANIFEST)
    if sha256_file(anchor) != fs.MTP_6000_SHA or manifest_sha != "84c04b007c58caad8626253ddc00f8c24b20119b619c74931d212a50a5db47fa":
        raise ValueError("Incumbent or original corpus identity changed")
    offsets = fs.panel_offsets(project/"runs/track_c_passage_readout/geometry-panels.json", data)
    events = tc.events(previous)
    gate = next(e for e in events if e["event"] == "learning_decision")
    if (gate["frozen5750"], gate["frozen6000"], gate["panel_ce"]) != (*fs.MTP_GRID.values(), fs.MTP_PANEL_CE):
        raise ValueError("Archived predeclared comparison differs")
    tc.write_json(out/"gate-reference.json", dict(parent_sha256=fs.MTP_6000_SHA, grid_ce=fs.MTP_GRID,
                  panel_sha256=fs.PANEL_SHA, split=fs.GATE_SPLIT, offsets=offsets, panel_ce=fs.MTP_PANEL_CE,
                  corpus_manifest_sha256=manifest_sha))
    archive = json.loads((previous/"outcome.json").read_text())
    if archive["sha256"] != "27bb21fc3d975c6fa86e104ba2f44a9a19c722dcb84ebfa669f7db1a552491b5":
        raise ValueError("Incumbent endpoint receipt differs")
    device = torch.device("cuda")
    torch.manual_seed(1337)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    state = torch.load(anchor, map_location="cpu", mmap=True, weights_only=False)
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    raw = fs.ComplementarySupervisionModel(cfg).to(device)
    opt = make_optimizer(raw, SimpleNamespace(**state["args"]), device)
    if raw.num_parameters() != 146496016 or cfg.d_ff != 3072 or len(raw.blocks) != 18:
        raise ValueError("Unexpected dense architecture")
    compiled = compile_training_model(raw, "max-autotune-no-cudagraphs")
    loader = MemmapTokenLoader(data/"stage1_l2.bin", 20, 2048, device, 1347)
    builder = CandidateBuilder(cfg.vocab_size)
    raw.load_state_dict(state["model"], strict=True)
    with torch.no_grad(), autocast_context(device,torch.bfloat16):
        fixture = torch.from_numpy(np.asarray(loader.tokens[:2048]).astype(np.int64))[None].to(device)
        h, unscaled = raw.complementary_states(fixture)
        native_error = (h-raw._decoder(fixture)).abs().max().item()
        ratio = (unscaled.square().mean()/h.float().square().mean()).sqrt().item() * (3/7)
        if native_error or not (math.isfinite(ratio) and ratio > 0):
            raise ValueError("Non-native center or inactive signed field at mature weights")
    # Each pair starts from identical mature weights and moments, sees exactly the
    # same text and candidate sweep, and includes all four backwards and NorMuon.
    # The first two pairs are excluded from the steady-state estimate.
    updates = (1, 1201, 251, 2251, 701, 1801, 1101, 2751, 126, 2326)
    results = []
    with (out/"pilot-exposures.tsv").open("x",buffering=1) as journal:
        for pair, update in enumerate(updates):
            order = ("multi","complementary") if pair%2 == 0 else ("complementary","multi")
            for mode in order:
                raw.load_state_dict(state["model"], strict=True)
                opt.load_state_dict(state["optimizer"])
                loader.reset((update-1)*163840)
                builder.load_state_dict({"sweep_offset": ((update-1)*20011)%cfg.vocab_size})
                weights = fs.future_weights(update)
                def issue(n, events):
                    journal.write(f"issue\t{pair}\t{mode}\t{n}\t{events[0]}\t{events[1]}\n")
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = time.monotonic()
                meter = torch.zeros((),device=device)
                for micro in range(4):
                    key = (update-1)*4 + micro if mode == "complementary" else None
                    loss, width, _, _, hard = fs.sampled_batch(compiled, loader, builder, 10240,
                            device, torch.bfloat16, weights, issue, signed_microbatch=key)
                    if width != 10240:
                        raise ValueError("Unexpected timing-batch candidate support")
                    meter.add_(hard.float()/4)
                    (loss/4).backward()
                norm = torch.nn.utils.clip_grad_norm_(raw.parameters(),1.,foreach=True,error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                journal.write(f"done\t{pair}\t{mode}\n")
                seconds = time.monotonic()-started
                result = dict(pair=pair, mode=mode, source_update=update, seconds=seconds,
                              hard_view_ce=float(meter), grad_norm=float(norm),
                              allocated_bytes=torch.cuda.max_memory_allocated(),
                              reserved_bytes=torch.cuda.max_memory_reserved())
                results.append(result)
                print(json.dumps(result),flush=True)
                tc.write_json(out/"pilot-progress.json",results)
    diffs = []
    for pair in range(2,len(updates)):
        values = {r["mode"]:r["seconds"] for r in results if r["pair"] == pair}
        diffs.append(values["complementary"]-values["multi"])
    steady = {m:statistics.median(r["seconds"] for r in results if r["pair"]>=2 and r["mode"]==m)
              for m in ("multi","complementary")}
    premium = max(0., statistics.mean(diffs), float(np.quantile(diffs,.75)))
    cold = next(r["seconds"] for r in results if r["pair"]==0 and r["mode"]=="complementary")
    # Charge the entire candidate graph startup above its steady rate on top of
    # the previous inclusive clock. Reserve another 30 s for variable overhead.
    cold_charge = max(0.,cold-steady["complementary"])
    projected = archive["inclusive_seconds_to_save"] + 3000*premium + cold_charge + 30
    peak = max(r["reserved_bytes"] for r in results if r["mode"]=="complementary")
    capacity = torch.cuda.get_device_properties(0).total_memory
    feasible = projected <= 21600 and peak < capacity
    receipt = dict(mode="complementary",horizon=9250 if feasible else None,
                   revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                   parameters=raw.num_parameters(), mode_parameters=dict(ffn=cfg.d_ff,width=cfg.d_model,depth=cfg.n_layers),
                   native_center_max_error=native_error, mature_write_to_native_rms_first_dose=ratio,
                   steady_seconds=dict(steady,ordinary=steady["multi"]), paired_deltas=diffs,
                   charged_per_treated_update=premium,cold_charge=cold_charge,fixed_reserve=30.,
                   incumbent_inclusive_seconds=archive["inclusive_seconds_to_save"],projected_save_seconds=projected,
                   limit_seconds=21600, peak_reserved_bytes=peak, capacity_bytes=capacity,
                   anchor_sha256=fs.MTP_6000_SHA,gate_reference_sha256=sha256_file(out/"gate-reference.json"),
                   pilot_targets=len(results)*163840, paid_as="separate disposable research timing",
                   gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,power.limit,driver_version",
                                                "--format=csv,noheader"],text=True).strip(),
                   compiler_cache=os.environ.get("TORCHINDUCTOR_CACHE_DIR"), rows=results)
    tc.write_json(out/"preflight.json",receipt)
    print("Feasible",feasible,"projected seconds",projected,flush=True)


if __name__ == "__main__":
    main()
