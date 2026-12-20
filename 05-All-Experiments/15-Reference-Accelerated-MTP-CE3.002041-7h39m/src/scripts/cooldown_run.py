"""Prepare or explicitly launch the locked 72% continuation. Preparation never trains."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cooldown as cd
import joint_study as js
import track_c as tc
from scripts.joint_rates import OLD_LOG, PANEL_SHA, commit, lock, read, rehearse, require
from scripts.run_future_supervision import GPU, gpu_idle, published_result, recovery_state
from scripts.track_c_launch import check_manifest, query
from validation_reference import sha256_file


def recipe(project, prior, parent, out):
    data = project/"data/ultrafineweb_3b"
    fork = out/"weights"/"parent"/"partial_6000.pt"
    require(sha256_file(parent/"preflight.json") == cd.LOCK and
            sha256_file(parent/"metrics.jsonl") == cd.LOG and
            sha256_file(fork) == cd.SHA and (parent/"run_id").read_text().strip() == cd.RUN and
            read(parent/"experiment.json")["revision"] == cd.REV, "Wrong 6000 evidence")
    result = read(parent/"outcome.json")
    save = next(e for e in tc.events(parent) if e["event"] == "checkpoint" and e["step"] == cd.START)
    require(save["seconds"] + js.FORK_SECONDS == result["inclusive_seconds_to_save"] == cd.PAID and
            result["sha256"] == cd.SHA and result["ce"] == cd.CE and result["eligible"] and
            result["consumed_tokens"] == cd.START*163840 and result["reason"] == "bounded_window",
            "Inconsistent parent receipt")
    require(sha256_file(prior/"metrics.jsonl") == OLD_LOG and
            sha256_file(prior/"gate-reference.json") == tc.MTP_GATE_SHA and
            sha256_file(data/tc.MANIFEST) == js.CORPUS and
            sha256_file(project/"runs/track_c_passage_readout/geometry-panels.json") == PANEL_SHA,
            "Reference or corpus changed")
    receipt = lock("double", prior)
    old = read(parent/"preflight.json")
    src = receipt["acceleration"]["sources"]
    src["cooldown.py"] = sha256_file(ROOT/"cooldown.py")
    cd.check_sources(old["acceleration"]["sources"], src)
    rates = receipt["steady_seconds"]
    require((rates["ordinary"], rates["exact"]) == (cd.SAMPLED, cd.FULL) and
            old["acceleration"]["recipe"] == js.recipe(cd.ARM), "Incorrect timing or peak rates")
    forecast = cd.PAID + 250 + (cd.SWITCH-cd.START)*cd.SAMPLED + cd.TAIL*cd.FULL + 25*cd.GRID_SECONDS
    require(forecast+cd.RESERVE < tc.MTP_RUNTIME, "Default horizon does not fit")
    contract = js.contract(cd.ARM)
    receipt.update(horizon=js.HORIZON, joint_study=contract, forecast_seconds=forecast)
    cmd = ["bash", "scripts/train.sh", "--track-c", "--normuon", "--future-supervision", "candidate",
           "--range-scaled-mlp", "--accelerator", "fp16", "--joint-study", cd.ARM,
           "--dense-endpoint", str(js.HORIZON), "--branch-from", str(fork)]
    proposal = dict(track="C research", revision=commit(), command=cmd, parent_revision=cd.REV,
                    parent_run=cd.RUN, joint_study=contract, seed=1337, data=str(data),
                    inherited_targets=cd.START*163840, inherited_seconds=cd.PAID,
                    logical_targets=[h*163840 for h in (js.HORIZON, js.HORIZON+cd.EXTRA)],
                    goal_ce=3., reference_ce=3.0457446351647377, storage="disk journal + tmpfs + SSH archive",
                    triton_store_binary_only=True)
    return proposal, receipt


def restore_parent(parent, weights):
    """Expand a read-only archive into new storage. Never overwrite another run or a different parent."""
    directory = weights/"parent"
    directory.mkdir(exist_ok=True)
    dst = directory/"partial_6000.pt"
    if not dst.exists():
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            src = Path(tmp)/dst.name
            with src.open("xb") as f:
                subprocess.run(["zstd", "-qdc", parent/"partial_6000.pt.zst"], stdout=f, check=True)
            require(sha256_file(src) == cd.SHA, "Corrupt compressed 6000 archive")
            os.link(src, dst)
    require(sha256_file(dst) == cd.SHA, "Parent copy changed")


def check(out, project, prior, parent, prepare):
    gpu_idle()
    require(not query("git","status","--porcelain","--untracked-files=normal"), "Uncommitted source")
    require(query("nvidia-smi","-i",GPU,"--query-gpu=power.limit","--format=csv,noheader,nounits")=="310.00",
            "Unexpected GPU power setting")
    if prepare:
        check_manifest(project/"data/ultrafineweb_3b")
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        (out/"weights").symlink_to(tempfile.mkdtemp(prefix="miniple-cool72-", dir="/dev/shm"))
    cd.check_capacity(out)
    restore_parent(parent, out/"weights")
    proposal, receipt = recipe(project, prior, parent, out)
    if prepare:
        tc.write_json(out/"preflight.json", receipt)
        tc.write_json(out/"experiment.json", proposal)
        shutil.copyfile(prior/"gate-reference.json", out/"gate-reference.json")
        rehearse(out, Path(proposal["data"]), cd.ARM, proposal)
        tc.write_json(out/"ready.json", dict(revision=commit(), parent=cd.SHA,
                                             preflight=sha256_file(out/"preflight.json")))
    require(read(out/"ready.json") == dict(revision=commit(), parent=cd.SHA,
                                           preflight=sha256_file(out/"preflight.json"))
            and read(out/"preflight.json") == receipt and read(out/"experiment.json") == proposal
            and sha256_file(out/"gate-reference.json") == tc.MTP_GATE_SHA, "Modified continuation")
    return proposal


def audit(out, result):
    import torch
    rows = tc.surviving(tc.events(out))
    end = result["step"]
    require(rows[0]["parent"]["sha256"] == cd.SHA and cd.START < end <= js.HORIZON+cd.EXTRA and
            result["inherited_process_seconds"] == cd.PAID and
            result["inclusive_seconds_to_save"] <= tc.MTP_RUNTIME and
            result["issued_auxiliary_events"] == [0,0] and result["logical_auxiliary_events"] == list(js.AUX),
            "Wrong inherited time, auxiliary or training budget")
    path = out/result["checkpoint"]
    require(sha256_file(path) == result["sha256"], "Saved state differs")
    ck = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
    s = ck["track_c"]
    require(ck["step"]+1 == end and s["run_id"] == (out/"run_id").read_text().strip() and
            s["future_supervision"]["preflight_sha256"] == sha256_file(out/"preflight.json") and
            s["tokens"] == end*163840 and s["tokens"] + s["replay_bound"] == result["charged_token_bound"],
            "Incorrect saved state")
    choice = cd.lock_choice(out, s["run_id"], end, ck["schedule"].get("cooldown_choice"))
    cd.validate_resume(ck["schedule"], end, choice)
    k = choice["cooldown_after"] if choice else cd.SWITCH
    require(result["reason"] != "planned_endpoint" or end == k+cd.TAIL, "Premature endpoint")
    seen = cd.START
    for e in rows:
        if e["event"] != "train":
            continue
        seen += e["averaged_steps"]
        f = .72 if seen <= k else .72*(1-math.sqrt((seen-k-1)/2749))
        require(e["step"] == seen and e["future_weights"] == [0.,0.] and
                e["requested_width"] == (10240 if seen <= k else 32768) and
                math.isclose(e["lr"],.0012*f) and math.isclose(e["muon_lr"],.0016*f)
                and e["backward_scale"] == 65536, "Schedule deviation")
    require(seen == end, "Missing training windows")
    if not s["replay_bound"]:
        vals = [e for e in rows if e["event"] == "validation" and e["eligible"]]
        require([e["step"] for e in vals] == list(range(6250, end+1, 250)) and
                all(e["full_vocabulary"] and math.isfinite(e["loss"]) for e in vals), "Validation grid differs")
    print("Verified", result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare","verify","run","recover"))
    for name in ("project","prior","parent","out"):
        parser.add_argument("--"+name, type=Path, required=True)
    a = parser.parse_args()
    out = a.out
    proposal = check(out, a.project, a.prior, a.parent, a.action=="prepare")
    if a.action != "prepare":
        hw = read(out/"hardware.json")
        require(hw["revision"] == commit() and hw["parent"] == cd.SHA and hw["ce"] == cd.CE and
                hw["training_updates"] == 0 and hw["preflight"] == sha256_file(out/"preflight.json"),
                "Missing hardware verification for this preparation")
    if a.action in ("prepare","verify"):
        print(json.dumps(read(out/"ready.json")), flush=True)
        return
    with (out/"study.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cmd = proposal["command"]
        if a.action == "recover":
            stops = [v for v in tc.events(out) if v["event"] == "future_supervision_finish"]
            require(not stops or stops[-1]["reason"] == "projection_review", "Terminal state")
            cmd = cmd[:-2] + ["--resume", str(recovery_state(out))]
        else:
            require(not (out/"run_id").exists(), "Already launched")
        env = dict(os.environ, PYTHON=sys.executable, GPU_ID="0", CUDA_VISIBLE_DEVICES=GPU,
                   DATA_DIR=proposal["data"], OUT_DIR=str(out), OMP_NUM_THREADS="4",
                   TORCHINDUCTOR_COMPILE_THREADS="4", PYTHONDONTWRITEBYTECODE="1", TRITON_STORE_BINARY_ONLY="1")
        with (out/"launch.log").open("a") as log:
            subprocess.run(cmd, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = published_result(out)
        require(result is not None, "Missing endpoint")
        audit(out, result)
        gpu_idle()
        dst = out/f"validation_{result['step']}.json"
        subprocess.run([sys.executable, "scripts/evaluate_loss.py", "--checkpoint", str(out/result["checkpoint"]),
                        "--data-dir", proposal["data"], "--batch-size", "20", "--device", "cuda",
                        "--dtype", "bf16", "--out", str(dst)], cwd=ROOT, env=env, check=True)
        val = read(dst)
        require(val["checkpoint_sha256"] == result["sha256"] and val["loss"] == result["ce"],
                "Independent validation mismatch")


if __name__ == "__main__":
    main()
