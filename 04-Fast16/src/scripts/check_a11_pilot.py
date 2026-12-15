"""Gate-1 check and Markdown/JSON report generator for the RTX 3090 A11 pilot."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

BASELINE_3B_WALL_S = 38_089.0
FP16_TRACE_MARKERS = ("h16816", "f16f16", "xmma_gemm_f16", "ampere_fp16")


def load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows: list[dict] = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def extract_step_metrics(
    metrics_path: Path,
    *,
    tokens_per_step_default: int = 163_840,
    steady_min_step: int = 10,
) -> dict:
    """Summarize train throughput, GradScaler skips, non-finite losses, and val CE."""
    rows = load_jsonl(metrics_path)
    if not rows:
        return {
            "present": False,
            "train_rows": 0,
            "nonfinite_losses": 0,
            "skip_eligible": 0,
            "skipped_steps": 0,
            "skip_rate": 0.0,
            "steady_s_per_update": None,
            "steady_tok_s": None,
            "validations": {},
            "finite_val_count": 0,
        }

    tokens_per_step = tokens_per_step_default
    for row in rows:
        if row.get("event") == "start":
            tps = row.get("schedule", {}).get("tokens_per_step")
            if isinstance(tps, int) and tps > 0:
                tokens_per_step = tps
            break

    train_rows = 0
    nonfinite_losses = 0
    skip_eligible = 0
    skipped_steps = 0
    steady_tok_s_vals: list[float] = []
    steady_s_vals: list[float] = []
    validations: dict[int, dict] = {}
    finite_val_count = 0

    for row in rows:
        event = row.get("event")
        if event == "train":
            train_rows += 1
            step = row.get("step", 0)
            loss = row.get("loss")
            if not isinstance(loss, (int, float)) or not math.isfinite(loss):
                nonfinite_losses += 1
            if isinstance(step, int) and step > 1:
                skip_eligible += 1
                if row.get("grad_norm") is None:
                    skipped_steps += 1
            tok_s = row.get("tokens_per_second")
            if (
                isinstance(step, int)
                and step > steady_min_step
                and isinstance(tok_s, (int, float))
                and tok_s > 0
                and math.isfinite(tok_s)
            ):
                steady_tok_s_vals.append(float(tok_s))
                steady_s_vals.append(tokens_per_step / float(tok_s))
        elif event == "validation":
            step = row.get("step")
            loss = row.get("loss")
            if isinstance(step, int):
                is_finite = isinstance(loss, (int, float)) and math.isfinite(loss)
                if is_finite:
                    finite_val_count += 1
                validations[step] = {
                    "step": step,
                    "tokens": row.get("tokens"),
                    "loss": float(loss) if is_finite else None,
                    "perplexity": row.get("perplexity"),
                }

    return {
        "present": True,
        "tokens_per_step": tokens_per_step,
        "train_rows": train_rows,
        "nonfinite_losses": nonfinite_losses,
        "skip_eligible": skip_eligible,
        "skipped_steps": skipped_steps,
        "skip_rate": (skipped_steps / skip_eligible) if skip_eligible > 0 else 0.0,
        "steady_s_per_update": (
            statistics.median(steady_s_vals) if steady_s_vals else None
        ),
        "steady_tok_s": (
            statistics.median(steady_tok_s_vals) if steady_tok_s_vals else None
        ),
        "validations": validations,
        "finite_val_count": finite_val_count,
    }


def extract_sync_profile(step_dir: Path) -> dict:
    """Extract region medians, compile wall time, eval/ckpt timings, and peak VRAM."""
    summary = load_json(step_dir / "profile_summary.json")
    records = load_jsonl(step_dir / "profile.jsonl")
    if not summary and not records:
        return {"present": False}

    compile_s = summary.get("skipped_wall_s") if summary else None
    eval_s: list[float] = []
    ckpt_s: list[float] = []
    alloc_vals: list[float] = []
    res_vals: list[float] = []

    for rec in records:
        if rec.get("event") != "step":
            continue
        regions = rec.get("regions", {})
        if compile_s is None and rec.get("step") == 1:
            compile_s = rec.get("wall_s") or rec.get("step_wall_s")
        if isinstance(regions.get("P3/eval"), (int, float)):
            eval_s.append(float(regions["P3/eval"]))
        for ckpt_key in ("P4/ckpt_periodic", "P4/ckpt_branch", "P3/checkpoint"):
            if isinstance(regions.get(ckpt_key), (int, float)):
                ckpt_s.append(float(regions[ckpt_key]))
        if isinstance(rec.get("peak_allocated_gib"), (int, float)):
            alloc_vals.append(float(rec["peak_allocated_gib"]))
        if isinstance(rec.get("peak_reserved_gib"), (int, float)):
            res_vals.append(float(rec["peak_reserved_gib"]))

    region_medians: dict[str, float] = {}
    if summary:
        for name in (
            "P1/forward",
            "P1/backward",
            "P1/opt_muon",
            "P1/opt_adamw",
            "P1/grad_clip",
            "P1/data_fetch",
        ):
            r = summary.get("regions", {}).get(name)
            if isinstance(r, dict):
                med = r.get("steady_median_s")
                if med is None:
                    med = r.get("median_s")
                if isinstance(med, (int, float)):
                    region_medians[name] = float(med)

    return {
        "present": True,
        "compile_s": float(compile_s) if isinstance(compile_s, (int, float)) else None,
        "regions_s": region_medians,
        "eval_s": eval_s,
        "eval_median_s": statistics.median(eval_s) if eval_s else None,
        "checkpoint_s": ckpt_s,
        "checkpoint_median_s": statistics.median(ckpt_s) if ckpt_s else None,
        "peak_allocated_gib": max(alloc_vals) if alloc_vals else None,
        "peak_reserved_gib": max(res_vals) if res_vals else None,
    }


def scan_trace_summary(trace_path: Path) -> dict:
    """Inspect ``trace_summary.txt`` for FP16-accum kernels and top entries."""
    if not trace_path.is_file():
        return {"present": False, "fp16_markers": [], "excerpt": []}
    text = trace_path.read_text(errors="replace")
    lower = text.lower()
    markers = [m for m in FP16_TRACE_MARKERS if m in lower]
    excerpt = [line for line in text.splitlines() if line.strip()][:15]
    return {
        "present": True,
        "fp16_markers": markers,
        "excerpt": excerpt,
    }


def project_3b_wall_clock(
    p10240_s: float | None,
    full_s: float | None,
    eval_s: float | None,
    compile_s: float | None,
    ckpt_s: float | None,
) -> dict | None:
    """Project 3B Track C wall-clock from measured P=10,240 and V=32,768 update times."""
    if p10240_s is None or full_s is None:
        return None
    p14336_est = p10240_s + 0.35 * max(0.0, full_s - p10240_s)
    train_s = 9_155 * p10240_s + 3_662 * p14336_est + 5_493 * full_s
    eval_total_s = 74.0 * (eval_s if eval_s is not None else 2.3)
    ckpt_total_s = 18.0 * (ckpt_s if ckpt_s is not None else 0.7)
    compile_total_s = compile_s if compile_s is not None else 170.0
    total_s = train_s + eval_total_s + ckpt_total_s + compile_total_s
    return {
        "p10240_s": p10240_s,
        "p14336_est_s": p14336_est,
        "full_s": full_s,
        "train_s": train_s,
        "eval_total_s": eval_total_s,
        "ckpt_total_s": ckpt_total_s,
        "compile_s": compile_total_s,
        "total_s": total_s,
        "total_hours": total_s / 3600.0,
        "speedup_vs_baseline": BASELINE_3B_WALL_S / total_s,
        "reduction_pct": (1.0 - total_s / BASELINE_3B_WALL_S) * 100.0,
    }


def evaluate_gate1(
    suite_dir: Path,
    *,
    min_speedup: float = 1.15,
    max_skip_rate: float = 0.05,
) -> dict:
    """Evaluate Gate 1 (mirrored ABBA speedup + FP16-accum numerical health)."""
    a11_steps = ("a11_sync_eval", "a11_sync_full", "k_a11_1", "k_a11_2")
    ref_steps = ("k_ref_1", "k_ref_2")

    arms: dict[str, dict] = {}
    for name in (*ref_steps, *a11_steps):
        arms[name] = extract_step_metrics(suite_dir / name / "metrics.jsonl")

    reasons: list[str] = []
    for name in ("k_ref_1", "k_ref_2", "k_a11_1", "k_a11_2"):
        if not arms[name]["present"] or arms[name]["steady_s_per_update"] is None:
            reasons.append(f"missing steady throughput for {name}")

    nonfinite_total = sum(arms[name]["nonfinite_losses"] for name in a11_steps)
    if nonfinite_total > 0:
        reasons.append(
            f"non-finite train losses observed in A11 steps: {nonfinite_total}"
        )

    if arms["a11_sync_eval"]["finite_val_count"] < 1:
        reasons.append("a11_sync_eval has no finite validation loss")

    eligible = sum(arms[name]["skip_eligible"] for name in a11_steps)
    skipped = sum(arms[name]["skipped_steps"] for name in a11_steps)
    skip_rate = (skipped / eligible) if eligible > 0 else 0.0
    if skip_rate > max_skip_rate:
        reasons.append(
            f"A11 GradScaler skip rate {skip_rate:.4f} exceeds max {max_skip_rate:.4f}"
        )

    ref_mean_s = None
    a11_mean_s = None
    speedup = None
    if not any(
        arms[n]["steady_s_per_update"] is None
        for n in ("k_ref_1", "k_ref_2", "k_a11_1", "k_a11_2")
    ):
        ref_mean_s = 0.5 * (
            arms["k_ref_1"]["steady_s_per_update"]
            + arms["k_ref_2"]["steady_s_per_update"]
        )
        a11_mean_s = 0.5 * (
            arms["k_a11_1"]["steady_s_per_update"]
            + arms["k_a11_2"]["steady_s_per_update"]
        )
        speedup = ref_mean_s / a11_mean_s
        if speedup < min_speedup:
            reasons.append(
                f"mirrored speedup {speedup:.3f}x below min_speedup {min_speedup:.3f}x"
            )

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "min_speedup": min_speedup,
        "max_skip_rate": max_skip_rate,
        "ref_mean_s": ref_mean_s,
        "a11_mean_s": a11_mean_s,
        "speedup": speedup,
        "nonfinite_losses": nonfinite_total,
        "skip_eligible": eligible,
        "skipped_steps": skipped,
        "skip_rate": skip_rate,
        "arms": arms,
    }


def _fmt(val: float | None, spec: str = ".4f", suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val:{spec}}{suffix}"


def build_pilot_report(
    suite_dir: Path,
    *,
    baseline_metrics: Path,
    max_ce_delta: float = 0.02,
    max_skip_rate: float = 0.02,
) -> tuple[str, dict]:
    """Generate the Markdown report and JSON summary for ``rtx3090_a11_pilot``."""
    suite_json = load_json(suite_dir / "suite.json") or {}
    gate1 = load_json(suite_dir / "gate1_check" / "gate1.json")
    if gate1 is None:
        gate1 = evaluate_gate1(suite_dir)

    sync_eval = extract_sync_profile(suite_dir / "a11_sync_eval")
    sync_full = extract_sync_profile(suite_dir / "a11_sync_full")
    sync_eval_metrics = extract_step_metrics(
        suite_dir / "a11_sync_eval" / "metrics.jsonl"
    )
    sync_full_metrics = extract_step_metrics(
        suite_dir / "a11_sync_full" / "metrics.jsonl"
    )
    trace_info = scan_trace_summary(
        suite_dir / "a11_trace_p10240" / "trace_summary.txt"
    )
    data_verify = load_json(suite_dir / "prepare_ultrafineweb_3b" / "data_verify.json")
    real_metrics = extract_step_metrics(suite_dir / "a11_real_1500" / "metrics.jsonl")
    ref_metrics = extract_step_metrics(baseline_metrics)

    ce_rows: list[dict] = []
    ref_vals = ref_metrics["validations"]
    real_vals = real_metrics["validations"]
    for step in sorted(set(real_vals) & set(ref_vals)):
        r_loss = ref_vals[step]["loss"]
        a_loss = real_vals[step]["loss"]
        delta = (
            (a_loss - r_loss) if (a_loss is not None and r_loss is not None) else None
        )
        ce_rows.append(
            {
                "step": step,
                "ref_loss": r_loss,
                "a11_loss": a_loss,
                "delta_ce": delta,
            }
        )

    p10240_s = (
        real_metrics["steady_s_per_update"]
        if real_metrics["steady_s_per_update"] is not None
        else gate1.get("a11_mean_s")
    )
    full_s = sync_full_metrics["steady_s_per_update"]
    projection = project_3b_wall_clock(
        p10240_s,
        full_s,
        sync_eval.get("eval_median_s"),
        sync_eval.get("compile_s"),
        sync_eval.get("checkpoint_median_s"),
    )

    go_reasons: list[str] = []
    if not gate1.get("passed"):
        go_reasons.append("Gate 1 failed: " + "; ".join(gate1.get("reasons", [])))
    if not real_metrics["present"]:
        go_reasons.append("a11_real_1500 did not run")
    else:
        if real_metrics["nonfinite_losses"] > 0:
            go_reasons.append(
                f"a11_real_1500 had {real_metrics['nonfinite_losses']} non-finite losses"
            )
        if real_metrics["skip_rate"] > max_skip_rate:
            go_reasons.append(
                f"a11_real_1500 skip rate {real_metrics['skip_rate']:.4f} > {max_skip_rate:.4f}"
            )
        if not ce_rows:
            go_reasons.append("no overlapping validation checkpoints with baseline")
        else:
            last_row = ce_rows[-1]
            if last_row["step"] < 1000:
                go_reasons.append(
                    f"a11_real_1500 stopped early at validation step {last_row['step']}"
                )
            if last_row["delta_ce"] is None or last_row["delta_ce"] > max_ce_delta:
                go_reasons.append(
                    f"final delta CE ({_fmt(last_row['delta_ce'])}) > +{max_ce_delta:.4f}"
                )

    verdict = "GO" if not go_reasons else "NO-GO"

    gpu_info = suite_json.get("gpu", {})
    lines = [
        f"# RTX 3090 A11 Pilot Report — `{suite_dir.name}`",
        "",
        f"- **Verdict:** **{verdict}**",
        (
            f"- **GPU:** `{gpu_info.get('name', 'unknown')}` "
            f"(power limit `{gpu_info.get('power_limit_w', '—')} W`)"
        ),
        f"- **Suite status:** `{suite_json.get('status', 'unknown')}`",
    ]
    if go_reasons:
        lines.append("- **Blocking reasons:** " + "; ".join(go_reasons))

    lines.extend(
        [
            "",
            "## 1. Gate 1 — Mirrored ABBA (`smoke_ref`, 110 updates)",
            (
                f"- **Gate 1 passed:** `{gate1.get('passed')}` | "
                f"**Speedup (`k_ref` / `k_a11`):** `{_fmt(gate1.get('speedup'), '.3f', '×')}` | "
                f"**Skip rate:** `{gate1.get('skipped_steps', 0)}/{gate1.get('skip_eligible', 0)}` "
                f"(`{gate1.get('skip_rate', 0.0):.4f}`)"
            ),
            "",
            "| Arm | Steady s/upd | Steady tok/s | Skipped | Non-finite |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for arm_name in ("k_ref_1", "k_a11_1", "k_a11_2", "k_ref_2"):
        arm = gate1.get("arms", {}).get(arm_name, {})
        lines.append(
            f"| `{arm_name}` | {_fmt(arm.get('steady_s_per_update'), '.4f')} | "
            f"{_fmt(arm.get('steady_tok_s'), ',.0f')} | "
            f"{arm.get('skipped_steps', 0)}/{arm.get('skip_eligible', 0)} | "
            f"{arm.get('nonfinite_losses', 0)} |"
        )

    lines.extend(
        [
            "",
            "## 2. Sync Profiles & Memory (`a11_sync_eval`, `a11_sync_full`)",
            (
                f"- **`a11_sync_eval`:** steady `{_fmt(sync_eval_metrics['steady_s_per_update'])} s/upd`, "
                f"compile `{_fmt(sync_eval.get('compile_s'), '.1f')} s`, "
                f"`P3/eval` (`COMPILED_EVAL=1`) `{_fmt(sync_eval.get('eval_median_s'), '.3f')} s`, "
                f"`P3/checkpoint` `{_fmt(sync_eval.get('checkpoint_median_s'), '.3f')} s`, "
                f"peak VRAM `{_fmt(sync_eval.get('peak_allocated_gib'), '.2f')}` / "
                f"`{_fmt(sync_eval.get('peak_reserved_gib'), '.2f')} GiB`"
            ),
            (
                f"- **`a11_sync_full` (`V=32,768`):** steady `{_fmt(sync_full_metrics['steady_s_per_update'])} s/upd`, "
                f"compile `{_fmt(sync_full.get('compile_s'), '.1f')} s`, "
                f"peak VRAM `{_fmt(sync_full.get('peak_allocated_gib'), '.2f')}` / "
                f"`{_fmt(sync_full.get('peak_reserved_gib'), '.2f')} GiB`"
            ),
            "",
            "## 3. Trace & Data Verification",
            (
                f"- **Trace (`a11_trace_p10240`):** present=`{trace_info['present']}`, "
                f"FP16-accum markers=`{trace_info['fp16_markers']}`"
            ),
            "- **3B Data SHA256 verification:** "
            + (
                f"`{len(data_verify.get('files', {}))}` files verified (`prepared_fresh={data_verify.get('prepared_fresh')}`)"
                if data_verify
                else "not run"
            ),
            "",
            "## 4. Real-Corpus Convergence (`a11_real_1500` vs `baselines/3b/metrics.jsonl`)",
            (
                f"- **Steady `s/upd`:** `{_fmt(real_metrics['steady_s_per_update'])}` "
                f"(`{_fmt(real_metrics['steady_tok_s'], ',.0f')} tok/s`) | "
                f"**Skips:** `{real_metrics['skipped_steps']}/{real_metrics['skip_eligible']}` | "
                f"**Non-finite:** `{real_metrics['nonfinite_losses']}`"
            ),
            "",
            "| Step | Reference Val CE | A11 Val CE | Delta (A11 - Ref) |",
            "|---:|---:|---:|---:|",
        ]
    )
    for row in ce_rows:
        delta_s = "—" if row["delta_ce"] is None else f"{row['delta_ce']:+.4f}"
        lines.append(
            f"| {row['step']} | {_fmt(row['ref_loss'])} | {_fmt(row['a11_loss'])} | {delta_s} |"
        )

    lines.extend(["", "## 5. 3B Wall-Clock Projection (RTX 3090)"])
    if projection is not None:
        lines.append(
            f"- **Projected 3B total:** `{projection['total_s']:.0f} s` "
            f"(`{projection['total_hours']:.2f} h`) vs `{BASELINE_3B_WALL_S:.0f} s` baseline "
            f"(**{projection['speedup_vs_baseline']:.2f}×**, **-{projection['reduction_pct']:.1f}%**)"
        )
    else:
        lines.append("- Unavailable (missing `P=10,240` or `V=32,768` steady timings).")

    summary = {
        "suite": suite_dir.name,
        "verdict": verdict,
        "go_reasons": go_reasons,
        "gate1": gate1,
        "sync_eval": sync_eval,
        "sync_full": sync_full,
        "trace": trace_info,
        "data_verify": data_verify,
        "real_1500": real_metrics,
        "ce_comparison": ce_rows,
        "projection_3b": projection,
    }
    return "\n".join(lines) + "\n", summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    g1 = sub.add_parser("gate1", help="Check Gate 1 (ABBA speedup + FP16-accum health)")
    g1.add_argument("--suite-dir", type=Path, required=True)
    g1.add_argument("--min-speedup", type=float, default=1.15)
    g1.add_argument("--max-skip-rate", type=float, default=0.05)
    g1.add_argument("--out", type=Path, default=None)

    rep = sub.add_parser("report", help="Generate pilot Markdown report & JSON summary")
    rep.add_argument("--suite-dir", type=Path, required=True)
    rep.add_argument(
        "--baseline-metrics", type=Path, default=Path("baselines/3b/metrics.jsonl")
    )
    rep.add_argument("--max-ce-delta", type=float, default=0.02)
    rep.add_argument("--max-skip-rate", type=float, default=0.02)
    rep.add_argument("--md-out", type=Path, default=None)
    rep.add_argument("--json-out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "gate1":
        result = evaluate_gate1(
            args.suite_dir,
            min_speedup=args.min_speedup,
            max_skip_rate=args.max_skip_rate,
        )
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=2) + "\n")
        status = "PASS" if result["passed"] else "FAIL"
        print(
            f"Gate 1 {status}: speedup={_fmt(result['speedup'], '.3f', 'x')}, "
            f"skip_rate={result['skip_rate']:.4f}, "
            f"nonfinite={result['nonfinite_losses']}"
        )
        if result["reasons"]:
            print("Reasons:", "; ".join(result["reasons"]))
        return 0 if result["passed"] else 1

    if args.command == "report":
        md_text, summary = build_pilot_report(
            args.suite_dir,
            baseline_metrics=args.baseline_metrics,
            max_ce_delta=args.max_ce_delta,
            max_skip_rate=args.max_skip_rate,
        )
        if args.md_out is not None:
            args.md_out.parent.mkdir(parents=True, exist_ok=True)
            args.md_out.write_text(md_text)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(summary, indent=2) + "\n")
        print(md_text)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
