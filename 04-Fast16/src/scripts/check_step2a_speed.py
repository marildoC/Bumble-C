"""Report for the Step 2a speed suite (rtx3090_step2a_speed), on top of A11 d4.

Reads the suite directory and writes a Markdown report and a JSON summary with
one decision per candidate flag. Every number is copied from the suite's own
outputs; nothing is extrapolated except the labelled 3B projection.

Sections:

1. Gate 0: the unit-test log of the suite GPU.
2. Steady-state microbenchmarks (``microbench_step2a.py``): candidate vs the
   A11 d4 path per call, and that saving times the calls per update.
3. Traces (control vs combined candidate): kernel time per update by category,
   and whether the target kernels (separate ReLU² passes, N1's extra adds) are
   gone.
4. Compiled validation: eager vs compiled CE on the release checkpoint and on
   a smoke checkpoint, and the eval time of both paths.
5. Mirrored ABBA end-to-end arms on smoke_ref: s/update per softmax phase,
   speed-up vs the mean of the two controls, pair spreads, train-loss deltas
   against the control-vs-control noise, GradScaler skips and non-finite
   losses.

Decision rule per flag (pre-registered with the suite, ledger row 82):
KEEP only if (a) Gate 0 passed, (b) the arm is faster than the control in the
P=10,240 and full-vocabulary phases by more than both arms' pair spreads, (c)
no skipped update or non-finite loss, (d) every train-loss delta after warm-up
is within max(LOSS_FLOOR, LOSS_NOISE_FACTOR x control spread), and for M1 (e)
the trace has no separate ReLU² kernel left.

Usage:
  python scripts/check_step2a_speed.py --suite-dir runs/rtx3090_step2a_speed \\
      --md-out runs/rtx3090_step2a_speed/STEP2A_REPORT.md \\
      --json-out runs/rtx3090_step2a_speed/step2a_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_a11_pilot

CONTROL = "ctl"
ARMS = {  # arm prefix: (label, flag change on top of A11 d4)
    "m1": ("M1 fused ReLU² FP16-acc MLP", "MLP_BACKEND=fused_fp16acc"),
    "n2a": ("N2a one-pass N1 forward", "NORM_BACKEND=fused_fwd"),
    "comb": ("M1 + N2a", "MLP_BACKEND=fused_fp16acc NORM_BACKEND=fused_fwd"),
}
PHASES = {10_240: "P=10,240", 14_336: "P=14,336", 32_768: "full"}
GATED_PHASES = (10_240, 32_768)  # 14,336 has one or two windows on smoke_ref
# Updates per phase in the 3B schedule (README section 2) and calls per update.
PHASE_UPDATES_3B = {10_240: 10_437, 14_336: 2_380, 32_768: 5_493}
CALLS_PER_UPDATE = 18 * 4  # layers x microbatches
LOSS_FLOOR = 2e-3
LOSS_NOISE_FACTOR = 4.0
WARMUP_STEP = 20
TRACE_CATEGORIES = (
    ("m1_triton_gemm", ("_relu2_gemm_kernel",)),
    ("relu2_elementwise", ("pow_relu", "threshold_backward")),
    ("n2a_norm_forward", ("_add_rms_norm_forward_kernel",)),
    ("flash_attention", ("flash",)),
    ("gemm_cublas", ("gemm", "cutlass")),
    ("norm", ("rsqrt", "rms_norm", "mul_sum", "div_mul_pow_sum")),
)
RESIDUAL_ADD = re.compile(r"^triton_poi_fused_add_\d+$")


def unit_tests(log_path: Path) -> dict:
    if not log_path.is_file():
        return {"present": False, "passed": False}
    text = log_path.read_text(errors="replace")
    ran = re.search(r"^Ran (\d+) tests?", text, re.MULTILINE)
    ok = re.search(r"^OK(?: \(skipped=(\d+)\))?\s*$", text, re.MULTILINE)
    return {
        "present": True,
        "ran": int(ran.group(1)) if ran else None,
        "skipped": int(ok.group(1)) if ok and ok.group(1) else 0,
        "passed": bool(ran and ok),
    }


def microbench_arms(path: Path) -> dict:
    record = check_a11_pilot.load_json(path)
    if not record:
        return {}
    return {name: arm["median_ms"] for name, arm in record.get("arms", {}).items()}


def microbench_summary(suite_dir: Path) -> dict:
    mlp = microbench_arms(suite_dir / "b_mlp" / "microbench.json")
    norm = microbench_arms(suite_dir / "b_norm" / "microbench.json")
    head = microbench_arms(suite_dir / "b_head" / "microbench.json")
    pairs = {
        "mlp_fwdbwd": (mlp, "fwdbwd_reference", "fwdbwd_fused_fp16acc"),
        "mlp_fwd": (mlp, "fwd_reference", "fwd_fused_fp16acc"),
        "fc1_relu2": (mlp, "fc1_cublas_plus_relu2", "fc1_relu2_kernel"),
        "da_relu2_grad": (mlp, "da_cublas_plus_relu2_grad", "da_relu2_grad_kernel"),
        "norm_fwdbwd": (norm, "fwdbwd_n1", "fwdbwd_n2a"),
    }
    result = {}
    for name, (arms, control, candidate) in pairs.items():
        if control in arms and candidate in arms:
            delta = arms[candidate] - arms[control]
            result[name] = {
                "control_ms": arms[control],
                "candidate_ms": arms[candidate],
                "delta_ms_per_call": delta,
                "delta_ms_per_update": delta * CALLS_PER_UPDATE,
            }
    for width in PHASES:
        base = head.get(f"P{width}_d4_bf16")
        for mode in ("d2_sum", "d3_sum_fp32w"):
            other = head.get(f"P{width}_{mode}")
            if base is not None and other is not None:
                result[f"head_P{width}_{mode}"] = {
                    "control_ms": base,
                    "candidate_ms": other,
                    "delta_ms_per_call": other - base,
                    "delta_ms_per_update": (other - base) * 4,
                }
    return result


def trace_categories(step_dir: Path) -> dict:
    """Kernel ms/update by category from the step's Chrome trace."""
    traces = sorted(step_dir.glob("trace_steps_*.json"))
    if not traces:
        return {"present": False}
    match = re.search(r"trace_steps_(\d+)-(\d+)\.json$", traces[0].name)
    updates = int(match.group(2)) - int(match.group(1)) + 1 if match else 1
    events = json.loads(traces[0].read_text()).get("traceEvents", [])
    totals = {name: 0.0 for name, _ in TRACE_CATEGORIES}
    totals.update(residual_add=0.0, other=0.0)
    all_kernels = 0.0
    for event in events:
        if event.get("cat") != "kernel":
            continue
        name, dur = event.get("name", ""), float(event.get("dur", 0.0))
        all_kernels += dur
        if RESIDUAL_ADD.match(name):
            totals["residual_add"] += dur
            continue
        for category, markers in TRACE_CATEGORIES:
            if any(marker in name for marker in markers):
                totals[category] += dur
                break
        else:
            totals["other"] += dur
    per_update = {k: v / updates / 1000.0 for k, v in totals.items()}
    return {
        "present": True,
        "updates": updates,
        "total_ms_per_update": all_kernels / updates / 1000.0,
        "ms_per_update": per_update,
    }


def phase_seconds(metrics_path: Path, min_step: int = 10) -> dict:
    """Median s/update per softmax width over windows of a single width."""
    rows = check_a11_pilot.load_jsonl(metrics_path)
    tokens = next(
        (r["schedule"]["tokens_per_step"] for r in rows if r.get("event") == "start"),
        None,
    )
    values: dict[int, list[float]] = {}
    if not tokens:
        return {}
    for row in rows:
        tok_s = row.get("tokens_per_second")
        if (
            row.get("event") != "train"
            or not isinstance(row.get("step"), int)
            or row["step"] <= min_step
            or row.get("candidate_min") != row.get("candidate_max")
            or not isinstance(tok_s, (int, float))
            or tok_s <= 0
        ):
            continue
        values.setdefault(int(row["candidate_min"]), []).append(tokens / tok_s)
    return {width: statistics.median(v) for width, v in values.items()}


def train_wall_seconds(metrics_path: Path) -> dict | None:
    rows = check_a11_pilot.load_jsonl(metrics_path)
    start = next((r["time_unix"] for r in rows if r.get("event") == "start"), None)
    trains = [r["time_unix"] for r in rows if r.get("event") == "train"]
    first = next((r["time_unix"] for r in rows if r.get("event") == "train"), None)
    if start is None or not trains:
        return None
    return {"total_s": trains[-1] - start, "first_update_s": first - start}


def train_losses(metrics_path: Path) -> dict[int, float]:
    losses = {}
    for row in check_a11_pilot.load_jsonl(metrics_path):
        loss = row.get("loss")
        if (
            row.get("event") == "train"
            and isinstance(row.get("step"), int)
            and isinstance(loss, (int, float))
            and math.isfinite(loss)
        ):
            losses[row["step"]] = float(loss)
    return losses


def arm_record(step_dir: Path) -> dict:
    metrics = step_dir / "metrics.jsonl"
    health = check_a11_pilot.extract_step_metrics(metrics)
    return {
        "present": health["present"],
        "phase_s": phase_seconds(metrics),
        "wall": train_wall_seconds(metrics),
        "losses": train_losses(metrics),
        "skipped": health["skipped_steps"],
        "nonfinite": health["nonfinite_losses"],
        "validations": {
            s: v["loss"] for s, v in health["validations"].items() if v["loss"]
        },
    }


def spread(a: float, b: float) -> float:
    return abs(a - b) / ((a + b) / 2)


def max_loss_delta(losses_a: dict, losses_b: dict) -> float | None:
    common = [s for s in losses_a if s in losses_b and s >= WARMUP_STEP]
    if not common:
        return None
    return max(abs(losses_a[s] - losses_b[s]) for s in common)


def compare_arms(suite_dir: Path) -> dict:
    ctl = [arm_record(suite_dir / f"k_{CONTROL}_{i}") for i in (1, 2)]
    result = {"control": {}, "arms": {}}
    if not all(r["present"] for r in ctl):
        return {"present": False}
    ctl_phase = {}
    for width in PHASES:
        values = [r["phase_s"].get(width) for r in ctl]
        if all(v is not None for v in values):
            ctl_phase[width] = {
                "mean_s": statistics.mean(values),
                "spread": spread(*values),
            }
    ctl_mean_losses = {
        s: (ctl[0]["losses"][s] + ctl[1]["losses"][s]) / 2
        for s in ctl[0]["losses"]
        if s in ctl[1]["losses"]
    }
    noise = max_loss_delta(ctl[0]["losses"], ctl[1]["losses"]) or 0.0
    loss_limit = max(LOSS_FLOOR, LOSS_NOISE_FACTOR * noise)
    result["control"] = {
        "phases": {PHASES[w]: v for w, v in ctl_phase.items()},
        "loss_noise": noise,
        "loss_limit": loss_limit,
        "walls": [r["wall"] for r in ctl],
    }
    for prefix, (label, flags) in ARMS.items():
        if not any((suite_dir / f"k_{prefix}_{i}").exists() for i in (1, 2)):
            continue  # arm not in this suite's plan
        runs = [arm_record(suite_dir / f"k_{prefix}_{i}") for i in (1, 2)]
        if not all(r["present"] for r in runs):
            result["arms"][prefix] = {"present": False, "label": label}
            continue
        phases, faster = {}, True
        for width, control in ctl_phase.items():
            values = [r["phase_s"].get(width) for r in runs]
            if any(v is None for v in values):
                continue
            mean = statistics.mean(values)
            arm_spread = spread(*values)
            gain = 1.0 - mean / control["mean_s"]
            phases[PHASES[width]] = {
                "mean_s": mean,
                "spread": arm_spread,
                "speedup": control["mean_s"] / mean,
                "gain": gain,
            }
            if width in GATED_PHASES and gain <= max(arm_spread, control["spread"]):
                faster = False
        loss_delta = max(
            (max_loss_delta(r["losses"], ctl_mean_losses) or 0.0) for r in runs
        )
        projection = None
        if all(PHASES[w] in phases for w in PHASE_UPDATES_3B) and len(ctl_phase) == 3:
            projection = {
                "control_steady_s": sum(
                    ctl_phase[w]["mean_s"] * n for w, n in PHASE_UPDATES_3B.items()
                ),
                "candidate_steady_s": sum(
                    phases[PHASES[w]]["mean_s"] * n for w, n in PHASE_UPDATES_3B.items()
                ),
            }
        result["arms"][prefix] = {
            "present": True,
            "label": label,
            "flags": flags,
            "phases": phases,
            "faster_beyond_spread": faster,
            "max_train_loss_delta": loss_delta,
            "loss_neutral": loss_delta <= loss_limit,
            "skipped": sum(r["skipped"] for r in runs),
            "nonfinite": sum(r["nonfinite"] for r in runs),
            "walls": [r["wall"] for r in runs],
            "steady_3b_projection_s": projection,
        }
    result["present"] = True
    return result


def compiled_eval(suite_dir: Path) -> dict:
    out = {}
    for name in ("e_compiled_eval_ref", "e_compiled_eval_smoke"):
        record = check_a11_pilot.load_json(suite_dir / name / "compiled_eval.json")
        if record:
            out[name] = {
                key: record.get(key)
                for key in (
                    "eager_loss",
                    "compiled_loss",
                    "compiled_minus_eager",
                    "within_tolerance",
                    "tolerance",
                    "eager_minus_official_bf16",
                    "eager_seconds",
                    "compiled_first_pass_seconds",
                    "compiled_second_pass_seconds",
                )
            }
    for name in ("v_eval_eager", "v_eval_compiled"):
        profile = check_a11_pilot.extract_sync_profile(suite_dir / name)
        if profile.get("present"):
            out[name] = {"eval_s": profile["eval_s"]}
    return out


def decisions(summary: dict) -> dict:
    gate0 = summary["unit_tests"]["passed"]
    trace = summary["traces"].get("t_cand_trace", {})
    relu2_gone = (
        trace.get("present") and trace["ms_per_update"]["relu2_elementwise"] == 0.0
    )
    result = {}
    for prefix, arm in summary["abba"].get("arms", {}).items():
        if not arm.get("present"):
            result[prefix] = "NOT RESOLVED (missing arm)"
            continue
        checks = {
            "gate0": gate0,
            "faster_beyond_spread": arm["faster_beyond_spread"],
            "healthy": arm["skipped"] == 0 and arm["nonfinite"] == 0,
            "loss_neutral": arm["loss_neutral"],
        }
        if prefix in ("m1", "comb"):
            checks["relu2_kernels_gone"] = bool(relu2_gone)
        failed = [name for name, ok in checks.items() if not ok]
        result[prefix] = "KEEP" if not failed else "REJECT: " + ", ".join(failed)
    evals = summary["compiled_eval"]
    ref = evals.get("e_compiled_eval_ref", {})
    smoke = evals.get("e_compiled_eval_smoke", {})
    if ref and smoke:
        checks = {
            "gate0": gate0,
            "same_ce": bool(
                ref.get("within_tolerance") and smoke.get("within_tolerance")
            ),
        }
        failed = [name for name, ok in checks.items() if not ok]
        result["compiled_eval"] = (
            "KEEP" if not failed else "REJECT: " + ", ".join(failed)
        )
    else:
        result["compiled_eval"] = "NOT RESOLVED (missing check)"
    return result


def _fmt(value, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def build_report(suite_dir: Path) -> tuple[str, dict]:
    summary = {
        "suite_dir": str(suite_dir),
        "unit_tests": unit_tests(suite_dir / "gpu_unit_tests" / "unittest.log"),
        "microbench": microbench_summary(suite_dir),
        "traces": {
            name: trace_categories(suite_dir / name)
            for name in ("t_ctl_trace", "t_cand_trace")
        },
        "compiled_eval": compiled_eval(suite_dir),
        "abba": compare_arms(suite_dir),
    }
    summary["decisions"] = decisions(summary)
    lines = [f"# Step 2a speed report: `{suite_dir.name}`", ""]
    tests = summary["unit_tests"]
    lines += [
        "## Gate 0",
        (
            f"- unit tests: ran {tests.get('ran')}, skipped {tests.get('skipped')}, "
            f"passed: **{tests['passed']}**"
        ),
        "",
        "## Microbenchmarks (steady state, not end to end)",
        "| pair | control ms | candidate ms | Δ ms/call | Δ ms/update |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in summary["microbench"].items():
        lines.append(
            f"| {name} | {row['control_ms']:.3f} | {row['candidate_ms']:.3f} | "
            f"{row['delta_ms_per_call']:+.3f} | {row['delta_ms_per_update']:+.1f} |"
        )
    lines += ["", "## Traces (kernel ms/update)", "| category | control | candidate |"]
    lines.append("|---|---:|---:|")
    ctl_trace = summary["traces"]["t_ctl_trace"]
    cand_trace = summary["traces"]["t_cand_trace"]
    if ctl_trace.get("present") and cand_trace.get("present"):
        for key in ctl_trace["ms_per_update"]:
            lines.append(
                f"| {key} | {ctl_trace['ms_per_update'][key]:.1f} | "
                f"{cand_trace['ms_per_update'][key]:.1f} |"
            )
        lines.append(
            f"| **total** | {ctl_trace['total_ms_per_update']:.1f} | "
            f"{cand_trace['total_ms_per_update']:.1f} |"
        )
    lines += ["", "## Compiled validation"]
    for name, record in summary["compiled_eval"].items():
        lines.append(f"- `{name}`: {json.dumps(record)}")
    lines += ["", "## Mirrored ABBA arms (smoke_ref, 120 updates)"]
    abba = summary["abba"]
    if abba.get("present"):
        control = abba["control"]
        lines.append(
            f"- control A11 d4: {json.dumps(control['phases'])}; train-loss noise "
            f"{control['loss_noise']:.2e} (limit {control['loss_limit']:.2e})"
        )
        lines += [
            "",
            "| arm | phase | mean s/upd | spread | speed-up |",
            "|---|---|---:|---:|---:|",
        ]
        for prefix, arm in abba["arms"].items():
            for phase, row in arm.get("phases", {}).items():
                lines.append(
                    f"| {prefix} | {phase} | {row['mean_s']:.4f} | "
                    f"{row['spread']:.2%} | {row['speedup']:.4f}× |"
                )
        lines.append("")
        for prefix, arm in abba["arms"].items():
            if arm.get("present"):
                lines.append(
                    f"- {prefix} ({arm['flags']}): max train-loss Δ "
                    f"{_fmt(arm['max_train_loss_delta'], '.2e')}, skipped "
                    f"{arm['skipped']}, non-finite {arm['nonfinite']}, steady 3B "
                    f"projection {json.dumps(arm['steady_3b_projection_s'])}"
                )
    else:
        lines.append("- missing arms")
    lines += ["", "## Decisions"]
    for name, decision in summary["decisions"].items():
        lines.append(f"- **{name}**: {decision}")
    return "\n".join(lines) + "\n", summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite-dir", type=Path, required=True)
    parser.add_argument("--md-out", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args(argv)
    markdown, summary = build_report(args.suite_dir)
    args.md_out.write_text(markdown)
    args.json_out.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(markdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
