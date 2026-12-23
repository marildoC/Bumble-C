"""One bounded plateau continuation. Never start the mixed-data run here."""
import argparse
import fcntl
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import joint_study as js
import track_c as tc
from scripts.joint_rates import (OLD_LOG, PANEL_SHA, commit, lock, read, rehearse, require)
from scripts.run_future_supervision import GPU, gpu_idle, published_result, recovery_state
from scripts.track_c_launch import check_manifest
from validation_reference import sha256_file


def prepare_recipe(project, prior, parent):
    fork = parent/"milestone_4250.pt"
    data = project/"data/ultrafineweb_3b"
    require(sha256_file(parent/"metrics.jsonl") == js.FORK_LOG and
            sha256_file(parent/"preflight.json") == js.FORK_LOCK and
            sha256_file(fork) == js.FORK_SHA and
            (parent/"run_id").read_text().strip() == js.FORK_RUN and
            read(parent/"experiment.json")["revision"] == js.FORK_REV, "Unexpected 4250 parent")
    save = next(e for e in tc.events(parent) if e["event"] == "checkpoint" and e["step"] == js.START)
    require(save["seconds"] == js.FORK_SECONDS and fork.name in save["roles"], "Invalid inherited time")
    require(sha256_file(prior/"metrics.jsonl") == OLD_LOG and
            sha256_file(prior/"gate-reference.json") == tc.MTP_GATE_SHA and
            sha256_file(data/tc.MANIFEST) == js.CORPUS and
            sha256_file(project/"runs/track_c_passage_readout/geometry-panels.json") == PANEL_SHA,
            "Incorrect reference or corpus")
    ref = next(e for e in tc.events(prior) if e["event"] == "learning_decision")
    require([ref["frozen5750"], ref["frozen6000"], ref["panel_ce"]] ==
            [*js.PRODUCTION.values(), js.GEOMETRY], "Incorrect production comparator")
    receipt = lock("double", prior)
    old = read(parent/"preflight.json")
    old_src = old["acceleration"]["sources"]
    src = receipt["acceleration"]["sources"]
    changed = {"train.py", "future_run.py", "joint_study.py", "track_c.py"}
    require(old_src.keys() == src.keys() and all(src[k] == old_src[k] for k in src.keys()-changed)
            and old["acceleration"]["recipe"] == js.recipe(js.EXTEND), "Training math changed")
    updates = js.STOP-js.START
    forecast = js.FORK_SECONDS + 1.02*updates*receipt["steady_seconds"]["ordinary"] + 250 + 7*5 + 10
    require(forecast <= js.LIMIT[js.EXTEND], "Clock budget insufficient")
    contract = js.contract(js.EXTEND)
    receipt.update(horizon=js.HORIZON, joint_study=contract, forecast_seconds=forecast)
    cmd = ["bash", "scripts/train.sh", "--track-c", "--normuon", "--future-supervision", "candidate",
           "--range-scaled-mlp", "--accelerator", "fp16", "--joint-study", js.EXTEND,
           "--dense-endpoint", str(js.HORIZON), "--stop-after-update", str(js.STOP),
           "--branch-from", str(fork)]
    proposal = dict(track="C research", revision=commit(), command=cmd, parent_revision=js.FORK_REV,
                    parent_run=js.FORK_RUN, joint_study=contract, seed=1337, data=str(data),
                    inherited_targets=js.START*163840, issued_budget=updates*163840,
                    logical_targets=js.STOP*163840, inherited_seconds=js.FORK_SECONDS,
                    comparison="5750/6000 mean frozen CE and 6000 confirm_geometry versus b99174e")
    return proposal, receipt


def audit(out, result):
    import torch
    rows = tc.surviving(tc.events(out))
    end = result["step"]
    require(rows[0]["parent"]["sha256"] == js.FORK_SHA and js.START < end <= js.STOP
            and result["inherited_process_seconds"] == js.FORK_SECONDS and
            result["issued_auxiliary_events"] == [0, 0] and result["logical_auxiliary_events"] == list(js.AUX)
            and result["issued_new_target_visits"] == (end-js.START)*163840 and result["eligible"]
            and not result["torn_journal"], "Replay or incomplete accounting")
    vals = [e for e in rows if e["event"] == "validation"]
    require([e["step"] for e in vals] == list(range(js.START+250, end+1, 250)) and
            all(e["eligible"] and e["full_vocabulary"] and math.isfinite(e["loss"]) for e in vals),
            "Wrong validation grid")
    seen = js.START
    for e in rows:
        if e["event"] != "train":
            continue
        seen += e["averaged_steps"]
        require(e["step"] == seen and e["candidate_min"] == e["candidate_max"] == 10240 and
                e["backward_scale"] == 65536 and e["future_weights"] == [0., 0.] and
                all(e[k] == js.recipe(js.EXTEND)[k] for k in ("muon_lr", "lr")), "Schedule deviation")
    require(seen == end, "Missing training windows")
    path = out/result["checkpoint"]
    require(sha256_file(path) == result["sha256"], "Saved state differs")
    ck = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
    require(ck["step"]+1 == end and ck["loader_states"]["stage1"]["pos"] == end*163840
            and ck["track_c"]["run_id"] == (out/"run_id").read_text().strip()
            and ck["schedule"]["cooldown_start"] == 9250 and ck["args"]["stop_after_update"] == js.STOP
            and ck["track_c"]["future_supervision"]["preflight_sha256"] == sha256_file(out/"preflight.json")
            and [g["lr"] for g in ck["optimizer"]["param_groups"]] == [.0016,.0012], "Invalid state")

    def check(v):
        if isinstance(v, dict):
            for item in v.values():
                check(item)
        elif isinstance(v, (tuple, list)):
            for item in v:
                check(item)
        elif torch.is_tensor(v):
            require(bool(torch.isfinite(v).all()), "Nonfinite tensor")
    check(ck["model"])
    check(ck["optimizer"])
    print("Verified", result, "next sweep", ck["loader_states"]["sampled_softmax"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "recover"))
    for name in ("project", "prior", "parent", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    gpu_idle()
    require(not subprocess.check_output(["git","status","--porcelain","--untracked-files=no"], cwd=ROOT),
            "Uncommitted source")
    proposal, receipt = prepare_recipe(args.project, args.prior, args.parent)
    data = Path(proposal["data"])
    if args.action == "prepare":
        check_manifest(data)
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        js.check_capacity(out, js.EXTEND)
        tc.write_json(out/"preflight.json", receipt)
        tc.write_json(out/"experiment.json", proposal)
        shutil.copyfile(args.prior/"gate-reference.json", out/"gate-reference.json")
        rehearse(out, data, js.EXTEND, proposal)
        tc.write_json(out/"ready.json", dict(revision=commit(), parent=js.FORK_SHA))
        print("Verified fork and recovery", proposal, flush=True)
        return
    with (out/"study.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(read(out/"ready.json") == dict(revision=commit(), parent=js.FORK_SHA)
                and read(out/"preflight.json") == receipt and read(out/"experiment.json") == proposal
                and sha256_file(out/"gate-reference.json") == tc.MTP_GATE_SHA, "Modified plan")
        cmd = proposal["command"]
        if args.action == "recover":
            stops = [v for v in tc.events(out) if v["event"] == "future_supervision_finish"]
            require(not stops or stops[-1]["reason"] == "projection_review", "Terminal state")
            cmd = cmd[:-2] + ["--resume", str(recovery_state(out))]
        else:
            require(not (out/"run_id").exists(), "Already launched")
        env = dict(os.environ, PYTHON=sys.executable, GPU_ID="0", CUDA_VISIBLE_DEVICES=GPU,
                   DATA_DIR=str(data), OUT_DIR=str(out), OMP_NUM_THREADS="4",
                   TORCHINDUCTOR_COMPILE_THREADS="4", PYTHONDONTWRITEBYTECODE="1")
        print("Starting", cmd, flush=True)
        with (out/"launch.log").open("a") as log:
            subprocess.run(cmd, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = published_result(out)
        require(result is not None, "Missing endpoint")
        audit(out, result)
        gpu_idle()
        subprocess.run([sys.executable, "scripts/evaluate_loss.py", "--checkpoint", str(out/result["checkpoint"]),
                        "--data-dir", str(data), "--batch-size", "20", "--device", "cuda", "--dtype", "bf16",
                        "--out", str(out/f"validation_{result['step']}.json")], cwd=ROOT, env=env, check=True)
        val = read(out/f"validation_{result['step']}.json")
        require(val["checkpoint_sha256"] == result["sha256"] and val["loss"] == result["ce"],
                "Independent validation mismatch")


if __name__ == "__main__":
    main()
