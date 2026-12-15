"""Train one arm on the matched schedule through its own Track C launcher.

Follows the snapshot's ``scripts/train.sh``: CPU data validation, frozen-corpus check,
the GPU selected by UUID and idle, then ``scripts/track_c_launch.py launch``. The
launcher starts the primary clock, uses fresh compiler caches and stores the source,
environment and exit time of each process segment under ``RUN/segments/``. The run
directory keeps every published checkpoint: the qualifying ``target.pt``, the endpoint,
update milestones and the corpus-boundary states used for later ablations.

Usage:

  python development/matched-schedule/scripts/train_arm.py --arm ARM --suite-dir DIR \\
      --data-dir data/ultrafineweb_3b --out OUT [--stop-after-update N --discard-checkpoints]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from common import ROOT, arm_source, load_arms, summarize_run, write_json


def gpu_uuid() -> str:
    uuid = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=uuid", "--format=csv,noheader"],
                                   text=True).strip()
    busy = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-compute-apps=pid",
                                    "--format=csv,noheader"], text=True).strip()
    if busy:
        raise RuntimeError(f"GPU {uuid} is busy with processes {busy}")
    return uuid


def train_command(src: Path, data: Path, run_dir: Path, train_args: list[str],
                  stop_after: int | None) -> list[str]:
    command = [sys.executable, "-u", "train.py", "--data-dir", str(data), "--out-dir", str(run_dir),
               *train_args]
    if stop_after is not None:
        command += ["--stop-after-update", str(stop_after)]
    return [sys.executable, "scripts/track_c_launch.py", "launch", str(data), "--out", str(run_dir),
            "--", *command]


def discard_checkpoints(run_dir: Path) -> list[str]:
    removed = sorted({str(p.relative_to(run_dir)) for p in run_dir.rglob("*.pt")})
    for path in run_dir.rglob("*.pt"):
        path.unlink()
    return removed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", required=True)
    parser.add_argument("--suite-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stop-after-update", type=int, help="Short pilot on the unchanged schedule")
    parser.add_argument("--discard-checkpoints", action="store_true", help="Delete pilot checkpoints")
    args = parser.parse_args(argv)
    config = load_arms()
    spec = config["arms"][args.arm]
    src = arm_source(args.suite_dir, args.arm)
    data = (ROOT / args.data_dir).resolve() if not args.data_dir.is_absolute() else args.data_dir
    run_dir = (args.out / "run").resolve()
    env = dict(os.environ, PYTHONUNBUFFERED="1", **spec["threads"])

    subprocess.run([sys.executable, "-u", "train.py", "--data-dir", str(data), "--validate-data-only"],
                   cwd=src, check=True, env=dict(env, CUDA_VISIBLE_DEVICES=""))
    subprocess.run([sys.executable, "scripts/track_c_launch.py", "verify", str(data)], cwd=src, check=True)
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid()
    # Match scripts/train.sh: accelerated-mtp's launcher checks disk_usage(run_dir) before mkdir.
    run_dir.mkdir(parents=True, exist_ok=True)
    command = train_command(src, data, run_dir, spec["train_args"], args.stop_after_update)
    write_json(args.out / "arm.json", {"arm": args.arm, "spec": spec, "command": command,
                                       "source": str(src), "pilot_stop": args.stop_after_update})
    print("+", " ".join(command), flush=True)
    with (args.out / "train.log").open("w") as log:
        proc = subprocess.Popen(command, cwd=src, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
        code = proc.wait()
    summary = summarize_run(run_dir, config["target_ce"])
    summary["launcher_exit_code"] = code
    if args.discard_checkpoints:
        summary["discarded_checkpoints"] = discard_checkpoints(run_dir)
    write_json(args.out / "run_summary.json", summary)
    print({k: summary.get(k) for k in ("status", "finish_reason", "qualifying", "primary_seconds_to_target")})
    return code


if __name__ == "__main__":
    sys.exit(main())
