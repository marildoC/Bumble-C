"""Score one arm's submission checkpoint: frozen validation CE and the four zero-shot tasks.

The course asks for the first qualifying checkpoint when the target is reached and for
the best observed result otherwise. This picks ``target.pt`` for a qualifying run and the
endpoint (``final_l3_mix.pt`` or the last ``partial_<update>.pt``) for any other run.
Both evaluators come from the arm's own source with the settings of the published
Bumble-C scores: BF16, batch 20 for the frozen CE and batch 8 for zero-shot, no limit.

Usage:

  python development/matched-schedule/scripts/evaluate_arm.py --arm ARM --suite-dir DIR --run-dir RUN --out OUT
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from common import arm_source, load_arms, sha256_file, summarize_run, write_json


def submission_checkpoint(run_dir: Path, summary: dict) -> Path:
    if summary["status"] == "reached":
        return run_dir / "target.pt"
    final = run_dir / "final_l3_mix.pt"
    if final.is_file():
        return final
    partials = sorted(run_dir.glob("partial_*.pt"), key=lambda p: int(re.search(r"\d+", p.name).group()))
    if not partials:
        raise FileNotFoundError(f"No endpoint checkpoint in {run_dir}")
    return partials[-1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", required=True)
    parser.add_argument("--suite-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    config = load_arms()
    src = arm_source(args.suite_dir, args.arm)
    summary = summarize_run(args.run_dir, config["target_ce"])
    checkpoint = submission_checkpoint(args.run_dir.resolve(), summary)
    record = {"arm": args.arm, "status": summary["status"], "checkpoint": checkpoint.name,
              "checkpoint_sha256": sha256_file(checkpoint), "checkpoint_bytes": checkpoint.stat().st_size}
    write_json(args.out / "checkpoint.json", record)
    print(json.dumps(record, indent=2), flush=True)
    subprocess.run([sys.executable, "-u", "scripts/evaluate_loss.py", "--checkpoint", str(checkpoint),
                    "--data-dir", "baselines/validation", "--batch-size", "20", "--device", "cuda",
                    "--dtype", "bf16", "--out", str((args.out / "frozen-validation.json").resolve())],
                   cwd=src, check=True)
    subprocess.run([sys.executable, "-u", "scripts/evaluate.py", "--checkpoint", str(checkpoint),
                    "--data-dir", "baselines/validation", "--batch-size", "8",
                    "--out", str((args.out / "benchmarks.json").resolve())], cwd=src, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
