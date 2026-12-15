"""Summarize the A11 diagnostic suite (rtx3090_a11_diag01): the FP16 Liger
head underflow check (d1) and the --liger-fp16-mode fixes (d2-d4) vs d0."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_a11_pilot

DIAG_ARMS = (
    "d0_ref_bf16",
    "d1_fp16_fp32acc",
    "d2_a11_liger_sum",
    "d3_a11_liger_sum_fp32w",
    "d4_a11_liger_bf16",
)


def _train_points(metrics_path: Path) -> dict[int, dict]:
    points: dict[int, dict] = {}
    for row in check_a11_pilot.load_jsonl(metrics_path):
        if row.get("event") == "train" and isinstance(row.get("step"), int):
            points[row["step"]] = row
    return points


def _fmt(val: float | None, spec: str = ".4f", suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"{val:{spec}}{suffix}"


def build_diag_report(suite_dir: Path) -> tuple[str, dict]:
    """Build Markdown table and JSON summary comparing all diagnostic arms vs d0."""
    rows: list[dict] = []
    d0_loss60: float | None = None
    d0_steady_s: float | None = None

    for arm in DIAG_ARMS:
        m_path = suite_dir / arm / "metrics.jsonl"
        summary = check_a11_pilot.extract_step_metrics(m_path)
        pts = _train_points(m_path)
        loss10 = pts.get(10, {}).get("loss")
        loss30 = pts.get(30, {}).get("loss")
        loss60 = pts.get(60, {}).get("loss")
        gn60 = pts.get(60, {}).get("grad_norm")
        steady_s = summary.get("steady_s_per_update")
        if arm == "d0_ref_bf16":
            d0_loss60 = float(loss60) if isinstance(loss60, (int, float)) else None
            d0_steady_s = steady_s
        rows.append(
            {
                "arm": arm,
                "present": summary["present"],
                "loss_10": loss10,
                "loss_30": loss30,
                "loss_60": loss60,
                "grad_norm_60": gn60,
                "skipped_steps": summary["skipped_steps"],
                "skip_eligible": summary["skip_eligible"],
                "nonfinite_losses": summary["nonfinite_losses"],
                "steady_s_per_update": steady_s,
            }
        )

    for r in rows:
        l60 = r["loss_60"]
        gn60 = r["grad_norm_60"]
        delta60 = (
            float(l60) - d0_loss60
            if (isinstance(l60, (int, float)) and d0_loss60 is not None)
            else None
        )
        speedup = (
            d0_steady_s / r["steady_s_per_update"]
            if (d0_steady_s and r["steady_s_per_update"])
            else None
        )
        converged = bool(
            r["present"]
            and r["nonfinite_losses"] == 0
            and delta60 is not None
            and delta60 <= 0.15
            and isinstance(gn60, (int, float))
            and gn60 <= 0.50
        )
        r["delta_loss_60"] = delta60
        r["speedup_vs_d0"] = speedup
        r["converged"] = converged

    lines = [
        f"# RTX 3090 A11 Diagnostic Bisection — `{suite_dir.name}`",
        "",
        "| Arm | loss(10) | loss(30) | loss(60) | Δloss(60) vs d0 | grad(60) | Skipped | Steady s/upd | Speedup | Converged |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in rows:
        delta_s = "—" if r["delta_loss_60"] is None else f"{r['delta_loss_60']:+.4f}"
        lines.append(
            f"| `{r['arm']}` | {_fmt(r['loss_10'])} | {_fmt(r['loss_30'])} | "
            f"{_fmt(r['loss_60'])} | {delta_s} | {_fmt(r['grad_norm_60'], '.3f')} | "
            f"{r['skipped_steps']}/{r['skip_eligible']} | "
            f"{_fmt(r['steady_s_per_update'])} | "
            f"{_fmt(r['speedup_vs_d0'], '.3f', '×')} | "
            f"{'PASS' if r['converged'] else 'FAIL'} |"
        )

    summary = {"suite": suite_dir.name, "arms": rows}
    return "\n".join(lines) + "\n", summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-dir", type=Path, required=True)
    parser.add_argument("--md-out", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    md_text, summary = build_diag_report(args.suite_dir)
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_text)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n")
    print(md_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
