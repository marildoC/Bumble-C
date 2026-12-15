"""Report for rtx3090_a11_pilot03 (ledger row 81).

Three checks of the A11 candidate (d4: --liger-fp16-mode bf16) against the BF16
reference, with thresholds pre-registered in the ledger:

1. FP16 validation offset: the reference checkpoint scored by
   scripts/evaluate_loss.py in BF16 and FP16.
2. Smoke phases: 120 updates on smoke_ref (P = 10,240 -> 14,336 -> full vocabulary).
3. Real-data pilot: 1,500 updates on ultrafineweb_3b, validations every 250.

The candidate validates in BF16 (--eval-dtype bf16), like the reference.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_a11_pilot

OFFICIAL_BF16_CE = 3.0082439556717873
PAIRS = {
    "smoke": ("s0_ref_bf16", "s4_a11_liger_bf16"),
    "real": ("r0_ref_bf16", "r4_a11_liger_bf16"),
}
SMOKE_PHASES = (10_240, 14_336, 32_768)
REPRODUCE_TOL = 2e-4  # |BF16 re-score - official| for the offset check to count


def validation_offset(bf16_json: Path, fp16_json: Path) -> dict:
    """FP16 minus BF16 CE of the same checkpoint, and BF16 vs the official score."""
    bf16 = check_a11_pilot.load_json(bf16_json)
    fp16 = check_a11_pilot.load_json(fp16_json)
    if not bf16 or not fp16:
        return {"present": False}
    bf16_ce, fp16_ce = float(bf16["loss"]), float(fp16["loss"])
    return {
        "present": True,
        "bf16": bf16_ce,
        "fp16": fp16_ce,
        "fp16_minus_bf16": fp16_ce - bf16_ce,
        "bf16_minus_official": bf16_ce - OFFICIAL_BF16_CE,
        "reproduces_official": abs(bf16_ce - OFFICIAL_BF16_CE) <= REPRODUCE_TOL,
    }


def event_values(metrics_path: Path, event: str, key: str) -> dict[int, float]:
    """``{step: value}`` for finite values of one event type."""
    values = {}
    for row in check_a11_pilot.load_jsonl(metrics_path):
        value = row.get(key)
        if (
            row.get("event") == event
            and isinstance(row.get("step"), int)
            and isinstance(value, (int, float))
            and math.isfinite(value)
        ):
            values[row["step"]] = float(value)
    return values


def median_s_per_update(metrics_path: Path, min_step: int = 10) -> float | None:
    """Median seconds per update over train windows after warm-up."""
    rows = check_a11_pilot.load_jsonl(metrics_path)
    tokens_per_step = next(
        (
            r["schedule"]["tokens_per_step"]
            for r in rows
            if r.get("event") == "start" and "schedule" in r
        ),
        None,
    )
    tok_s = event_values(metrics_path, "train", "tokens_per_second")
    values = [tokens_per_step / v for s, v in tok_s.items() if s > min_step and v > 0]
    return statistics.median(values) if values and tokens_per_step else None


def softmax_widths(metrics_path: Path) -> list[int]:
    """Sampled-softmax widths seen in the logged train windows."""
    widths = event_values(metrics_path, "train", "candidate_min")
    return sorted({int(v) for v in widths.values()})


def validation_dtype(train_log: Path) -> str | None:
    """The validation dtype train.py printed when it differs from --dtype."""
    if not train_log.is_file():
        return None
    for line in train_log.read_text(errors="replace").splitlines():
        if line.startswith("validation autocast dtype:"):
            return line.split(":", 1)[1].strip()
    return None


def compare_pair(suite_dir: Path, control: str, candidate: str) -> dict:
    """Validation and train-loss deltas (candidate - control) and run health."""
    c_metrics = suite_dir / control / "metrics.jsonl"
    t_metrics = suite_dir / candidate / "metrics.jsonl"
    c_val = event_values(c_metrics, "validation", "loss")
    t_val = event_values(t_metrics, "validation", "loss")
    c_train = event_values(c_metrics, "train", "loss")
    t_train = event_values(t_metrics, "train", "loss")
    val_delta = {s: t_val[s] - c_val[s] for s in sorted(c_val) if s in t_val}
    train_delta = {s: t_train[s] - c_train[s] for s in sorted(c_train) if s in t_train}
    c_health = check_a11_pilot.extract_step_metrics(c_metrics)
    t_health = check_a11_pilot.extract_step_metrics(t_metrics)
    c_speed = median_s_per_update(c_metrics)
    t_speed = median_s_per_update(t_metrics)
    return {
        "control": control,
        "candidate": candidate,
        "present": c_health["present"] and t_health["present"],
        "control_validation": c_val,
        "candidate_validation": t_val,
        "validation_delta": val_delta,
        "train_delta": train_delta,
        "candidate_nonfinite": t_health["nonfinite_losses"],
        "candidate_skipped_windows": t_health["skipped_steps"],
        "candidate_skip_eligible": t_health["skip_eligible"],
        "control_s_per_update": c_speed,
        "candidate_s_per_update": t_speed,
        "speedup": c_speed / t_speed if c_speed and t_speed else None,
        "candidate_widths": softmax_widths(t_metrics),
        "candidate_validation_dtype": validation_dtype(
            suite_dir / candidate / "train.log"
        ),
    }


def pair_gate(
    pair: dict,
    *,
    expected_evals: int,
    max_abs_delta: float,
    max_final_delta: float,
    required_widths: tuple[int, ...] = (),
) -> tuple[bool, list[str]]:
    """Pre-registered pilot gate (ledger row 81). Returns (passed, reasons)."""
    reasons = []
    deltas = pair["validation_delta"]
    if not pair["present"]:
        reasons.append("missing control or candidate metrics")
    if len(deltas) < expected_evals:
        reasons.append(f"{len(deltas)}/{expected_evals} paired validations")
    if pair["candidate_validation_dtype"] != "torch.bfloat16":
        reasons.append("candidate did not report BF16 validation")
    if pair["candidate_nonfinite"]:
        reasons.append(f"{pair['candidate_nonfinite']} non-finite train windows")
    if pair["candidate_skipped_windows"]:
        reasons.append(
            f"{pair['candidate_skipped_windows']} GradScaler-skipped windows"
        )
    worst = max((abs(d) for d in deltas.values()), default=None)
    if worst is not None and worst > max_abs_delta:
        reasons.append(f"max |delta val CE| {worst:.2e} > {max_abs_delta:.0e}")
    if deltas:
        final = deltas[max(deltas)]
        if final > max_final_delta:
            reasons.append(f"final delta val CE {final:+.2e} > +{max_final_delta:.0e}")
    missing = [w for w in required_widths if w not in pair["candidate_widths"]]
    if missing:
        reasons.append(f"softmax widths not exercised: {missing}")
    return not reasons, reasons


def _fmt(value: float | None, spec: str = "+.5f") -> str:
    if value is None or not math.isfinite(value):
        return "\u2014"
    return format(value, spec)


def build_report(
    suite_dir: Path, *, max_abs_delta: float, max_final_delta: float
) -> tuple[str, dict]:
    offset = validation_offset(
        suite_dir / "e_eval_bf16" / "validation.json",
        suite_dir / "e_eval_fp16" / "validation.json",
    )
    smoke = compare_pair(suite_dir, *PAIRS["smoke"])
    real = compare_pair(suite_dir, *PAIRS["real"])
    smoke_ok, smoke_reasons = pair_gate(
        smoke,
        expected_evals=3,
        max_abs_delta=max_abs_delta,
        max_final_delta=max_final_delta,
        required_widths=SMOKE_PHASES,
    )
    real_ok, real_reasons = pair_gate(
        real,
        expected_evals=6,
        max_abs_delta=max_abs_delta,
        max_final_delta=max_final_delta,
    )
    lines = [
        f"# A11 d4 pilot \u2014 `{suite_dir.name}`",
        "",
        "## 1. FP16 validation offset",
        "",
    ]
    if offset["present"]:
        reproduced = (
            f"- BF16 re-score of `final_l3_mix.pt`: {offset['bf16']:.6f} "
            f"(official {OFFICIAL_BF16_CE:.6f}, diff {offset['bf16_minus_official']:+.2e}, "
            f"reproduces: {offset['reproduces_official']})"
        )
        measured = (
            f"- **FP16 \u2212 BF16 = {offset['fp16_minus_bf16']:+.2e}** "
            "(CPU estimate, ledger row 80: \u22124.2e-4 \u00b1 0.5e-4)"
        )
        lines += [reproduced, f"- FP16 score: {offset['fp16']:.6f}", measured]
    else:
        lines.append("- missing evaluation outputs")
    for title, pair, ok, reasons in (
        ("2. Smoke phases (120 updates)", smoke, smoke_ok, smoke_reasons),
        ("3. Real-data pilot (1,500 updates)", real, real_ok, real_reasons),
    ):
        lines += [
            "",
            f"## {title}: **{'PASS' if ok else 'FAIL'}**",
            "",
            "| step | control val CE | candidate val CE | \u0394 |",
            "|---:|---:|---:|---:|",
        ]
        for step, delta in pair["validation_delta"].items():
            lines.append(
                f"| {step} | {pair['control_validation'][step]:.5f} | "
                f"{pair['candidate_validation'][step]:.5f} | {delta:+.5f} |"
            )
        health = (
            f"- skipped windows {pair['candidate_skipped_windows']}/"
            f"{pair['candidate_skip_eligible']}, non-finite {pair['candidate_nonfinite']}"
        )
        speed = (
            f"- median s/update: control {_fmt(pair['control_s_per_update'], '.4f')}, "
            f"candidate {_fmt(pair['candidate_s_per_update'], '.4f')}, "
            f"speed-up {_fmt(pair['speedup'], '.3f')}\u00d7"
        )
        lines += [
            "",
            f"- softmax widths (candidate): {pair['candidate_widths']}",
            f"- candidate validation dtype: {pair['candidate_validation_dtype']}",
            health,
            speed,
        ]
        lines += [f"- gate: {r}" for r in reasons]
    summary = {
        "suite": suite_dir.name,
        "validation_offset": offset,
        "smoke": {**smoke, "passed": smoke_ok, "reasons": smoke_reasons},
        "real": {**real, "passed": real_ok, "reasons": real_reasons},
        "thresholds": {
            "max_abs_delta": max_abs_delta,
            "max_final_delta": max_final_delta,
        },
    }
    return "\n".join(lines) + "\n", summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-dir", type=Path, required=True)
    parser.add_argument("--max-abs-delta", type=float, default=2e-3)
    parser.add_argument("--max-final-delta", type=float, default=5e-4)
    parser.add_argument("--md-out", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    md_text, summary = build_report(
        args.suite_dir,
        max_abs_delta=args.max_abs_delta,
        max_final_delta=args.max_final_delta,
    )
    for path, text in (
        (args.md_out, md_text),
        (args.json_out, json.dumps(summary, indent=2, default=str) + "\n"),
    ):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    print(md_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
