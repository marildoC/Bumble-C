"""Matched-schedule report: target status, timers, memory and benchmarks for every arm.

Each arm row comes from its raw events (``<prefix>_<arm>/run``, prefix ``train``) and its evaluation
(``eval_<arm>``). Fast16 is listed for comparison from its published Bumble-C record.
Fast16 ran on a different rented instance, so its row is not part of the matched set.

Gates per arm: the run finished, the frozen evaluator reproduces the trainer's CE at the
evaluated update within the course tolerance (1e-3), the zero-shot run is complete
(no limit, no truncated request, every question) and names the evaluated checkpoint.

Usage:

  python development/matched-schedule/scripts/report.py --suite-dir DIR --md-out REPORT.md --json-out SUMMARY.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from common import ROOT, format_seconds, load_arms, read_events, summarize_run, write_json

TASKS = (("hellaswag", "HellaSwag", "acc_norm", 10042), ("piqa", "PIQA", "acc", 1838),
         ("arc_easy", "ARC-Easy", "acc", 2376), ("arc_challenge", "ARC-Challenge", "acc_norm", 1172))
CE_TOLERANCE = 1e-3


def read_json(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def scores(benchmarks: dict | None) -> dict:
    if not benchmarks:
        return {}
    return {column: 100 * benchmarks["results"][task][f"{metric},none"]
            for task, column, metric, _ in TASKS if task in benchmarks.get("results", {})}


def arm_row(arm: str, spec: dict, suite_dir: Path, target: float, run_prefix: str = "train") -> dict:
    run_dir = suite_dir / f"{run_prefix}_{arm}" / "run"
    summary = summarize_run(run_dir, target)
    eval_dir = suite_dir / f"eval_{arm}"
    checkpoint = read_json(eval_dir / "checkpoint.json")
    frozen = read_json(eval_dir / "frozen-validation.json")
    benchmarks = read_json(eval_dir / "benchmarks.json")
    failures = []
    if summary["status"] in ("missing", "incomplete"):
        failures.append(f"run {summary['status']}")
    elif run_prefix == "train" and summary["status"] not in ("reached", "not reached"):
        failures.append(f"run {summary['status']}")
    if checkpoint is None or frozen is None or benchmarks is None:
        failures.append("evaluation missing")
    else:
        trainer = [e for e in read_events(run_dir) if e["event"] == "validation" and e["step"] == frozen["step"]]
        if not trainer:
            failures.append(f"no trainer validation at update {frozen['step']}")
        elif abs(frozen["loss"] - trainer[-1]["loss"]) > CE_TOLERANCE:
            failures.append(f"frozen CE {frozen['loss']:.6f} differs from trainer {trainer[-1]['loss']:.6f}")
        if frozen.get("checkpoint_sha256") not in (None, checkpoint["checkpoint_sha256"]):
            failures.append("frozen evaluation names another checkpoint")
        if benchmarks.get("checkpoint_sha256") != checkpoint["checkpoint_sha256"]:
            failures.append("benchmarks name another checkpoint")
        if benchmarks.get("limit") is not None or benchmarks.get("truncated_requests") != 0:
            failures.append("benchmarks incomplete (limit or truncation)")
        for task, _, _, questions in TASKS:
            if benchmarks.get("results", {}).get(task, {}).get("sample_len") != questions:
                failures.append(f"{task} not scored on all {questions} questions")
    return {"arm": arm, "model": spec["label"], "summary": summary, "evaluated_checkpoint": checkpoint,
            "frozen_validation": frozen, "scores": scores(benchmarks), "failures": failures,
            "passed": not failures}


def fast16_row() -> dict:
    folder = ROOT / "04-Fast16" / "results"
    summary = json.loads((folder / "summary.json").read_text())
    target = json.loads((folder / "target.json").read_text())
    return {"model": "Fast16 (separate instance, 350 W)", "status": "reached",
            "qualifying": {"step": target["qualifying_eval"]["step"], "tokens": target["qualifying_eval"]["tokens"],
                           "ce": target["qualifying_eval"]["loss"]},
            "preceding_ce": target["preceding_eval"]["loss"],
            "primary_seconds_to_target": target["primary_wall_s"],
            "secondary_seconds_to_target": target["secondary_wall_s"],
            "peak_allocated_gib": target["memory"]["peak_allocated_gib"],
            "peak_reserved_gib": target["memory"]["peak_reserved_gib"],
            "scores": {k: summary[k] for k in ("HellaSwag", "PIQA", "ARC-Easy", "ARC-Challenge")}}


COLUMNS = ("HellaSwag", "PIQA", "ARC-Easy", "ARC-Challenge")


def number(value, digits: int) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def table_row(model, status, update, ce, preceding, primary, secondary, alloc, reserved, scores, gates):
    cells = [model, status, "–" if update is None else f"{update:,}", number(ce, 6), number(preceding, 6),
             format_seconds(primary), format_seconds(secondary),
             f"{number(alloc, 2)} / {number(reserved, 2)}", *(number(scores.get(c), 2) for c in COLUMNS), gates]
    return "| " + " | ".join(cells) + " |"


def markdown(rows: list[dict], reference: dict) -> str:
    lines = ["# Matched-schedule report", "",
             "Every arm uses the Fast16 schedule and stops at the first scheduled validation with "
             "CE <= 3.0082439556717873. Times are the primary Track C clock, from process launch to "
             "the saved target checkpoint. Runs that miss the target report their endpoint.", "",
             "| Model | Target | Qualifying update | CE | Preceding CE | Time to target | Secondary | "
             "Peak alloc / reserved GiB | HellaSwag | PIQA | ARC-E | ARC-C | Gates |",
             "|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--|"]
    for row in rows:
        s = row["summary"]
        qualifying = s.get("qualifying")
        shown = qualifying or s.get("last_scheduled") or {}
        preceding = s.get("preceding") or {}
        lines.append(table_row(
            row["model"], s["status"], qualifying["step"] if qualifying else None, shown.get("ce"),
            preceding.get("ce"), s.get("primary_seconds_to_target"), s.get("secondary_seconds_to_target"),
            s.get("peak_allocated_gib"), s.get("peak_reserved_gib"), row["scores"],
            "PASS" if row["passed"] else "FAIL"))
    r = reference
    lines.append(table_row(
        r["model"], r["status"], r["qualifying"]["step"], r["qualifying"]["ce"], r["preceding_ce"],
        r["primary_seconds_to_target"], r["secondary_seconds_to_target"], r["peak_allocated_gib"],
        r["peak_reserved_gib"], r["scores"], "reference"))
    for row in rows:
        if row["failures"]:
            lines += ["", f"## {row['model']}: failed gates", ""] + [f"- {f}" for f in row["failures"]]
    lines += ["", "For a run that misses the target, CE is its last scheduled validation and the scores "
              "belong to its endpoint checkpoint."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite-dir", type=Path, required=True)
    parser.add_argument("--md-out", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--run-prefix", default="train", help="Step prefix of the runs: train, or pilot for the smoke suite")
    args = parser.parse_args(argv)
    config = load_arms()
    rows = [arm_row(arm, spec, args.suite_dir, config["target_ce"], args.run_prefix)
            for arm, spec in config["arms"].items() if (args.suite_dir / f"{args.run_prefix}_{arm}").is_dir()]
    reference = fast16_row()
    report = markdown(rows, reference)
    args.md_out.write_text(report)
    write_json(args.json_out, {"target_ce": config["target_ce"], "arms": rows, "fast16_reference": reference})
    print(report)
    return 0 if rows and all(row["passed"] for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
