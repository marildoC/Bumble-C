"""Own the persistent candidate, its recovery and its conditional matched control."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import track_c as tc
from validation_reference import sha256_file

GPU = os.environ.get("MINIPLE_GPU_UUID", "")


def gpu_idle():
    uuid=subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    busy=subprocess.check_output(["nvidia-smi","-i",GPU,"--query-compute-apps=pid","--format=csv,noheader"],text=True).strip()
    if uuid != GPU or busy:
        raise RuntimeError(f"Allocated GPU unavailable, detected {uuid}, compute PIDs {busy}")


def recovery_state(out):
    import torch
    identity=(out/"run_id").read_text().strip()
    paths=[out/"latest.pt", out/"target.pt", *out.glob("milestone_*.pt"),out/"mix_start.pt",
           *out.glob("partial_*.pt"),out/"research_goal.pt"]
    best, high=None,-1
    for p in paths:
        if p.is_file():
            ck=torch.load(p,weights_only=False,map_location="cpu",mmap=True)
            state=ck["track_c"]
            if state["run_id"] != identity or state["completed_updates"] != ck["step"]+1:
                raise ValueError(f"Foreign or invalid restart state {p}")
            if state["completed_updates"]>high:
                best,high=p,state["completed_updates"]
            del ck
    if best is None:
        raise RuntimeError("No published recovery checkpoint")
    return best


def published_result(out):
    events = tc.events(out)
    finished = next((v for v in reversed(events) if v["event"] == "future_supervision_finish"), None)
    if finished is None:
        return None
    step = finished["step"]
    val = next(v for v in reversed(events) if v["event"] == "validation" and v["step"] == step)
    save = next(v for v in reversed(events) if v["event"] == "checkpoint" and v["step"] == step)
    path = out / f"partial_{step}.pt"
    if not path.is_file() or path.name not in save["roles"]:
        raise RuntimeError("Missing published endpoint")
    start = next(r for r in events if r["event"] == "start")
    inherited_tokens = start["tokens"]
    inherited_time = tc.SHORT_PREFIX_SECONDS if inherited_tokens else 0.0
    seconds, issued, aux2, aux3 = 0.0, 0, 0, 0
    to_save = None
    torn = False
    for attempt in (out / "attempts.jsonl").read_text().splitlines():
        sid = json.loads(attempt)["segment"]
        segment = out / "segments" / sid
        if sid == save["segment"]:
            to_save = inherited_time + seconds + save["seconds"]
        seconds += json.loads((segment / "exit.json").read_text())["seconds"]
        journal = segment / "training-exposures.tsv"
        if journal.exists():
            with journal.open() as stream:
                for line in stream:
                    if not line.endswith("\n"):
                        torn = True
                    elif line.startswith("issue\t"):
                        _, _, n, a, b = line.split()
                        issued += int(n)
                        aux2 += int(a)
                        aux3 += int(b)
    if save["consumed_tokens"] is not None and (torn or issued + inherited_tokens != save["consumed_tokens"]):
        raise ValueError("Measured exposure count disagrees with trainer accounting")
    train = next(r for r in reversed(events) if r["event"] == "train" and r["step"] == step)
    summary = dict(reason=finished["reason"], step=step, ce=val["loss"], eligible=val["eligible"],
                   inclusive_seconds_to_save=to_save, own_process_seconds=seconds,
                   inherited_process_seconds=inherited_time, checkpoint=path.name, sha256=sha256_file(path),
                   consumed_tokens=save["consumed_tokens"], charged_token_bound=save["charged_tokens"],
                   logical_targets=save["tokens"], inherited_targets=inherited_tokens,
                   issued_new_target_visits=issued, issued_auxiliary_events=[aux2, aux3],
                   torn_journal=torn, logical_auxiliary_events=[train["logical_second_events"],
                                                               train["logical_third_events"]],
                   source_positions=save["source_positions"])
    tc.write_json(out / "outcome.json", summary)
    return summary


def run_arm(out, project, mode, horizon):
    attempts = out / "attempts.jsonl"
    finished = published_result(out)
    if finished is not None:
        return finished
    for retry in range(2):
        gpu_idle()
        cmd=["bash","scripts/train.sh","--track-c","--normuon","--future-supervision",mode,
             "--dense-endpoint",str(horizon)]
        if attempts.exists():
            cmd+=["--resume",str(recovery_state(out))]
        elif mode=="control":
            cmd+=["--branch-from",str(project/"runs/exp_1_3_normuon/partial_6000.pt")]
        env=dict(os.environ,PYTHON=sys.executable,GPU_ID="0",OUT_DIR=str(out),
                 DATA_DIR=str(project/"data/ultrafineweb_3b"),OMP_NUM_THREADS="4",TORCHINDUCTOR_COMPILE_THREADS="4")
        with (out/"launch.log").open("a") as log:
            print("Command",json.dumps(cmd),"UTC epoch",time.time(),file=log,flush=True)
            rc=subprocess.call(cmd,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if rc==0:
            # Finalization is read-only and uses the trainer's durable receipt.
            finished = published_result(out)
            if finished is None:
                raise RuntimeError("Trainer exited without a scientific stop decision")
            return finished
        # Retry once for a terminated worker with a closed segment clock and a
        # durable anchor; scientific/numerical errors and the hard budget stop propagate.
        if rc not in (137,143,-9,-15) or retry or not attempts.exists():
            raise RuntimeError(f"{mode} launcher exited {rc}; evidence retained")
        sid=json.loads(attempts.read_text().splitlines()[-1])["segment"]
        if not (out/"segments"/sid/"exit.json").is_file():
            raise RuntimeError("Cannot charge the interrupted process")
    raise RuntimeError("Recovery attempts exhausted")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("--complementary", action="store_true",
                        help="Run the matched single-trunk candidate against the archived multi-token result")
    args=parser.parse_args()
    project=args.project.resolve()
    out=project/"runs"/("track_c_single_trunk_complementary" if args.complementary else "track_c_temporary_multitoken")
    with (out/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipt=json.loads((out/"preflight.json").read_text())
        horizon=receipt["horizon"]
        if horizon not in (8750,9250):
            raise ValueError("No feasible locked horizon")
        proposal=json.loads((out/"experiment.json").read_text())
        rev=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
        if (proposal["candidate_revision"]!=rev or proposal["optimization_endpoint_update"]!=horizon
                or proposal["preflight_sha256"]!=sha256_file(out/"preflight.json")
                or subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],cwd=ROOT)):
            raise ValueError("Study source or locked proposal differs from launch")
        if args.complementary:
            if (horizon != 9250 or receipt.get("mode") != "complementary"
                    or receipt["projected_save_seconds"] > 21600):
                raise ValueError("The matched complementary trajectory did not pass timing")
            # A post-pilot change to the trainer, launcher or optimizer requires
            # its own timing. Reporting and supervision of the process are separate.
            paths = [":(top,glob)*.py", "scripts/train.sh", "scripts/track_c_launch.py", "scripts/time_complementary.py"]
            subprocess.run(["git","diff","--quiet",receipt["revision"],rev,"--",*paths],cwd=ROOT,check=True)
            result = run_arm(out,project,"complementary",horizon)
            tc.write_json(out/"comparison-decision.json",dict(candidate=result,
                          comparator="track_c_temporary_multitoken",comparator_ce=3.0841070264577866))
            verify_start = time.monotonic()
            gpu_idle()
            cmd = [sys.executable, "-u", "scripts/confirm_complementary.py",str(project),str(out)]
            with (out/"endpoint-confirmation.log").open("a") as log:
                status = subprocess.call(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            tc.write_json(out/"endpoint-process.json",dict(command=cmd,seconds=time.monotonic()-verify_start,
                                                         returncode=status,accounting="separate post-save evaluation"))
            if status:
                raise RuntimeError("Endpoint confirmation failed; retained the saved result")
            return
        result=run_arm(out,project,"candidate",horizon)
        run_control=(horizon==9250 and result["eligible"] and result["ce"]<3.101557359099388
                     and result["reason"] in ("planned_endpoint","research_goal"))
        decision=dict(candidate=result,launch_control=run_control)
        tc.write_json(out/"comparison-decision.json",decision)
        if run_control:
            control=out.parent/"track_c_temporary_multitoken_control"
            control.mkdir(exist_ok=True)
            if not (control/"experiment.json").exists():
                for fname in ("preflight.json","gate-reference.json"):
                    shutil.copy2(out/fname,control/fname)
                tc.write_json(control/"experiment.json",dict(proposal,arm="ordinary matched horizon",parent_sha256=tc.SHORT_PARENT_SHA))
            elif json.loads((control/"experiment.json").read_text()).get("preflight_sha256") != proposal["preflight_sha256"]:
                raise ValueError("Existing comparator belongs to a different study")
            decision["control"]=run_arm(control,project,"control",horizon)
        tc.write_json(out/"comparison-decision.json",decision)

if __name__=="__main__":
    main()
