"""Persistent launch and costs for the approved multirate experiment."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import track_c as tc
from multirate_budget import ENDPOINT, GPU, PREFLIGHT, RESERVE, TOTAL, TRAIN, receipt_seconds


def call(cmd, env, log, timeout):
    with log.open("ab",buffering=0) as f:
        p = subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            return p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGTERM)
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGKILL)
                p.wait()
            return 124


def preflight(out,data,env):
    with (out/"job.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prev = receipt_seconds(out)
        budget = PREFLIGHT-prev-8
        if budget <= 0 or (out/"run_id").exists():
            raise ValueError("Preflight budget or run identity forbids another preflight")
        if subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"]).strip():
            raise RuntimeError("Allocated device is busy")
        subprocess.run([sys.executable,"scripts/track_c_launch.py","verify",str(data)],cwd=ROOT,check=True)
        with tempfile.TemporaryDirectory(prefix="multirate-preflight-") as cache:
            env.update(TORCHINDUCTOR_CACHE_DIR=cache+"/inductor",TRITON_CACHE_DIR=cache+"/triton",
                       CUDA_CACHE_PATH=cache+"/cuda",TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE="0",
                       TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE="0")
            tag = "preflight-"+time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())
            start = time.monotonic()
            (out/(tag+".start")).write_text(str(time.time()))
            try:
                rc = call([sys.executable,"-u","scripts/multirate_preflight.py",str(out),str(data)],
                          env,out/(tag+".log"),budget)
            finally:
                (out/(tag+".seconds")).write_text(str(time.monotonic()-start))
            print(tag, "exit", rc,flush=True)
            return rc


def endpoint(out, data, env, checkpoint):
    start = time.monotonic()
    prior = sum(json.loads(f.read_text())["seconds"] for f in out.glob("endpoint-*.receipt"))
    seconds = min(ENDPOINT-prior,TOTAL-receipt_seconds(out)-training_seconds(out)-prior)
    commands = [
        [sys.executable,"scripts/evaluate_loss.py","--checkpoint",str(checkpoint),"--data-dir",str(data),
         "--batch-size","20","--dtype","bf16","--out",str(out/"validation.json")],
        [sys.executable,"scripts/multirate_diagnostics.py",str(checkpoint),str(data),str(out/"components.json")],
        [env.get("EVAL_PYTHON",sys.executable),"scripts/evaluate.py",
         "--checkpoint",str(checkpoint),"--data-dir",str(data),"--batch-size","8","--out",str(out/"evaluation.json")]]
    rc = 0
    try:
        for cmd in commands:
            remain = seconds-(time.monotonic()-start)-8
            if remain<=0:
                rc = 124
                break
            rc = call(cmd,env,out/"endpoint.log",remain)
            if rc:
                break
    finally:
        tc.write_json(out/f"endpoint-{time.time_ns()}.receipt",{"seconds":time.monotonic()-start,"rc":rc})
    subprocess.run([sys.executable,"scripts/report_run.py",str(out),"--baseline",str(out.parent/"control")],cwd=ROOT)
    return rc


def training_seconds(out):
    return sum(json.loads(path.read_text())["seconds"] for path in out.glob("segments/*/exit.json"))


def run(out,data,env):
    gate = json.loads((out/"feasibility.json").read_text())
    if not gate["passed"] or receipt_seconds(out)>PREFLIGHT:
        raise ValueError("Deferring scored run after preflight")
    with (out/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (out/"controller.pid").write_text(str(os.getpid()))
        cmd = ["bash","scripts/train.sh","--track-c","--recipe","multirate-copy"]
        while True:
            rows = tc.events(out)
            if (out/"run_id").exists():
                if not rows or rows[-1]["event"] not in ("complete","partial"):
                    raise ValueError("Unclean interruption: exact recoverable exposures need reconciliation")
                ck = out/"segments"/rows[-1]["segment"]/rows[-1]["checkpoint"]
                if not ck.is_file():
                    raise ValueError("Missing published checkpoint")
                reason = next((r["reason"] for r in reversed(rows)
                               if r["event"]=="funding_stop" and r["segment"]==rows[-1]["segment"]),None)
                if reason=="planned_interruption":
                    if (out/"interrupt.request").exists():
                        (out/"interrupt.request").unlink()
                    launch = [*cmd,"--resume",str(ck)]
                else:
                    target = out/"target.pt"
                    return endpoint(out,data,env,target if target.is_file() else ck)
            else:
                launch = cmd
            rc = call(launch,env,out/"launch.log",max(1,TRAIN-training_seconds(out)+RESERVE))
            if rc:
                return rc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("preflight","run"))
    parser.add_argument("out",type=Path)
    parser.add_argument("data",type=Path)
    args = parser.parse_args()
    out,data = args.out.resolve(),args.data.resolve()
    out.mkdir(parents=True,exist_ok=True)
    env = dict(os.environ,PYTHON=sys.executable,DATA_DIR=str(data),OUT_DIR=str(out),GPU_ID="0",
               CUDA_VISIBLE_DEVICES=GPU,OMP_NUM_THREADS="4",TORCHINDUCTOR_COMPILE_THREADS="4",PYTHONUNBUFFERED="1")
    if args.action=="preflight":
        return preflight(out,data,env)
    rc = run(out,data,env)
    (out/"controller.exit").write_text(str(rc))
    return rc


if __name__=="__main__":
    sys.exit(main())
