"""Report for suite rtx3090_m1_tiles (ledger row 85): M1-E vs M1 on the Step 2a stack.

Reads the suite directory and writes a Markdown report and a JSON summary.
Every number is copied from the suite's outputs; the only derived numbers are
differences between arms of one microbenchmark and per-update multiples of a
per-call difference (labelled as estimates).

Sections: Gate 0; static inspection (``inspect_m1_tiles.py --offline``);
Nsight Compute (if it could run); steady-state microbenchmark
(``microbench_m1_tiles.py``) with the decomposition of each GEMM's cost;
M1 kernels in the control and candidate traces; mirrored ABBA arms.

Decision rule (pre-registered with the suite, ledger row 85). M1-E
(``MLP_BACKEND=fused_fp16acc_even``) is KEEP only if all hold:
(a) Gate 0 passed;
(b) the candidate is faster than the control (M1) in the P=10,240 and
    full-vocabulary phases by more than both arms' pair spreads;
(c) 0 skipped updates and 0 non-finite losses in the candidate arms;
(d) every train-loss delta after update 20 is within
    max(2e-3, 4 x the control-vs-control delta);
(e) the candidate's peak allocated memory is not above the control's
    (tolerance 0.01 GiB, the resolution of train.log);
(f) the candidate trace runs ``_relu2_gemm_even_kernel`` and neither M1's
    kernel nor a separate ReLU² kernel.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_a11_pilot
import check_step2a_speed

CONTROL, CANDIDATE = "ctl", "even"
FLAGS = "MLP_BACKEND=fused_fp16acc_even (control: MLP_BACKEND=fused_fp16acc)"
PHASES = check_step2a_speed.PHASES
GATED_PHASES = check_step2a_speed.GATED_PHASES
CALLS_PER_UPDATE = 18 * 4  # each GEMM runs once per layer and microbatch
LOSS_FLOOR = 2e-3
LOSS_NOISE_FACTOR = 4.0
MEMORY_TOLERANCE_GIB = 0.01
M1_KERNELS = ("_relu2_gemm_even_kernel", "_relu2_gemm_kernel")
RELU2_ELEMENTWISE = ("pow_relu", "threshold_backward")
PEAK = re.compile(r"\bpeak (\d+(?:\.\d+)?) GiB")
INSPECTED = (
    "m1_{d}_BM128_BN128_BK32_s4_w4_G8",
    "m1_{d}_BM128_BN128_BK32_s3_w4_G8",
    "even_{d}_BM128_BN128_BK32_s4_w4_G8",
    "even_{d}_BM128_BN128_BK32_s3_w4_G8",
    "plain_{d}_BM128_BN128_BK32_s4_w4_G8",
)
# Microbenchmark decomposition: name -> (minuend arm, subtrahend arm).
DECOMPOSITION = {
    "m1_op_minus_cublas": ("m1_op", "cublas"),
    "candidate_op_minus_m1_op": ("even_op", "m1_op"),
    "masks (m1_s4w4 - even_s4w4)": ("m1_s4w4", "even_s4w4"),
    "3 stages (even_s3w4 - even_s4w4)": ("even_s3w4", "even_s4w4"),
    "3 stages without EVEN (m1_s3w4 - m1_s4w4)": ("m1_s3w4", "m1_s4w4"),
    "epilogue (even_s4w4 - plain_s4w4)": ("even_s4w4", "plain_s4w4"),
    "Triton main loop (plain_s4w4 - cublas)": ("plain_s4w4", "cublas"),
    "launch latency (single_m1_op - m1_op)": ("single_m1_op", "m1_op"),
    "single-launch op gap (single_m1_op - single_m1_s4w4)": (
        "single_m1_op",
        "single_m1_s4w4",
    ),
}


def inspection(path: Path) -> dict:
    record = check_a11_pilot.load_json(path)
    if not record:
        return {"present": False}
    rows = {}
    for direction in ("fwd", "bwd"):
        for pattern in INSPECTED:
            name = pattern.format(d=direction)
            variant = record.get("variants", {}).get(name, {})
            rows[name] = {
                "registers": variant.get("reg"),
                "local_bytes": variant.get("local"),
                "shared_bytes": variant.get("shared_bytes"),
                "ctas_per_sm": variant.get("occupancy", {}).get("ctas_per_sm"),
                "sass_instructions": variant.get("sass", {}).get("instructions"),
                "error": variant.get("error"),
            }
    return {"present": True, "triton": record.get("triton"), "variants": rows}


def microbench(path: Path) -> dict:
    record = check_a11_pilot.load_json(path)
    if not record:
        return {"present": False}
    medians = {n: a["median_ms"] for n, a in record.get("arms", {}).items()}
    iqr = {n: a["iqr_ms"] for n, a in record.get("arms", {}).items()}
    derived = {}
    for direction in ("fwd", "bwd"):
        for label, (left, right) in DECOMPOSITION.items():
            a, b = (
                medians.get(f"{left}_{direction}"),
                medians.get(f"{right}_{direction}"),
            )
            if a is not None and b is not None:
                derived[f"{direction}: {label}"] = {
                    "ms_per_call": a - b,
                    "ms_per_update_estimate": (a - b) * CALLS_PER_UPDATE,
                }
        base = medians.get(f"even_s4w4_{direction}")
        for group in ("1", "4", "16", "32", "col"):
            other = medians.get(f"even_s4w4_G{group}_{direction}")
            if base is not None and other is not None:
                derived[f"{direction}: GROUP_M {group} - GROUP_M 8"] = {
                    "ms_per_call": other - base,
                    "ms_per_update_estimate": (other - base) * CALLS_PER_UPDATE,
                }
    return {
        "present": True,
        "medians_ms": medians,
        "iqr_ms": iqr,
        "derived": derived,
        "facts": record.get("facts", {}),
    }


def trace_m1_kernels(step_dir: Path) -> dict:
    """The M1 kernels of a trace: launch shape, resources and ms/update."""
    traces = sorted(step_dir.glob("trace_steps_*.json"))
    if not traces:
        return {"present": False}
    match = re.search(r"trace_steps_(\d+)-(\d+)\.json$", traces[0].name)
    updates = int(match.group(2)) - int(match.group(1)) + 1 if match else 1
    events = json.loads(traces[0].read_text()).get("traceEvents", [])
    groups: dict[str, list[float]] = {}
    shapes: dict[str, dict] = {}
    relu2 = 0.0
    for event in events:
        if event.get("cat") != "kernel":
            continue
        name = event.get("name", "")
        dur = float(event.get("dur", 0.0))
        if any(marker in name for marker in RELU2_ELEMENTWISE):
            relu2 += dur
        kernel = next((k for k in M1_KERNELS if name.startswith(k)), None)
        if kernel is None:
            continue
        args = event.get("args", {})
        key = (
            f"{kernel} grid={args.get('grid')} block={args.get('block')} "
            f"shared={args.get('shared memory')} regs={args.get('registers per thread')}"
        )
        groups.setdefault(key, []).append(dur)
        shapes[key] = {"kernel": kernel}
    kernels = {
        key: {
            **shapes[key],
            "calls": len(durs),
            "median_ms": statistics.median(durs) / 1000.0,
            "ms_per_update": sum(durs) / updates / 1000.0,
        }
        for key, durs in groups.items()
    }
    totals = check_step2a_speed.trace_categories(step_dir)
    return {
        "present": True,
        "updates": updates,
        "kernels": kernels,
        "m1_ms_per_update": sum(k["ms_per_update"] for k in kernels.values()),
        "relu2_elementwise_ms_per_update": relu2 / updates / 1000.0,
        "total_kernel_ms_per_update": totals.get("total_ms_per_update"),
    }


def peak_gib(train_log: Path) -> float | None:
    if not train_log.is_file():
        return None
    values = [float(v) for v in PEAK.findall(train_log.read_text(errors="replace"))]
    return max(values) if values else None


def arm(step_dir: Path) -> dict:
    record = check_step2a_speed.arm_record(step_dir)
    record["peak_gib"] = peak_gib(step_dir / "train.log")
    return record


def phase_stats(runs: list[dict]) -> dict:
    stats = {}
    for width in PHASES:
        values = [r["phase_s"].get(width) for r in runs]
        if all(v is not None for v in values):
            stats[width] = {
                "mean_s": statistics.mean(values),
                "spread": check_step2a_speed.spread(*values),
            }
    return stats


def compare(suite_dir: Path) -> dict:
    ctl = [arm(suite_dir / f"k_{CONTROL}_{i}") for i in (1, 2)]
    cand = [arm(suite_dir / f"k_{CANDIDATE}_{i}") for i in (1, 2)]
    if not all(r["present"] for r in ctl + cand):
        return {"present": False}
    ctl_phase, cand_phase = phase_stats(ctl), phase_stats(cand)
    phases, faster = {}, True
    for width, control in ctl_phase.items():
        candidate = cand_phase.get(width)
        if candidate is None:
            if width in GATED_PHASES:
                faster = False
            continue
        gain = 1.0 - candidate["mean_s"] / control["mean_s"]
        phases[PHASES[width]] = {
            "control_mean_s": control["mean_s"],
            "control_spread": control["spread"],
            "candidate_mean_s": candidate["mean_s"],
            "candidate_spread": candidate["spread"],
            "speedup": control["mean_s"] / candidate["mean_s"],
            "gain": gain,
        }
        if width in GATED_PHASES and gain <= max(
            candidate["spread"], control["spread"]
        ):
            faster = False
    if any(w not in ctl_phase for w in GATED_PHASES):
        faster = False
    ctl_mean_losses = {
        s: (ctl[0]["losses"][s] + ctl[1]["losses"][s]) / 2
        for s in ctl[0]["losses"]
        if s in ctl[1]["losses"]
    }
    noise = check_step2a_speed.max_loss_delta(ctl[0]["losses"], ctl[1]["losses"]) or 0.0
    loss_limit = max(LOSS_FLOOR, LOSS_NOISE_FACTOR * noise)
    deltas = [
        check_step2a_speed.max_loss_delta(r["losses"], ctl_mean_losses) for r in cand
    ]
    loss_delta = None if None in deltas else max(deltas)
    ctl_peaks = [r["peak_gib"] for r in ctl]
    cand_peaks = [r["peak_gib"] for r in cand]
    memory_ok = (
        None not in ctl_peaks + cand_peaks
        and max(cand_peaks) <= max(ctl_peaks) + MEMORY_TOLERANCE_GIB
    )
    return {
        "present": True,
        "phases": phases,
        "faster_beyond_spread": faster,
        "loss_noise": noise,
        "loss_limit": loss_limit,
        "max_train_loss_delta": loss_delta,
        "loss_neutral": loss_delta is not None and loss_delta <= loss_limit,
        "skipped": sum(r["skipped"] for r in cand),
        "nonfinite": sum(r["nonfinite"] for r in cand),
        "peak_gib": {"control": ctl_peaks, "candidate": cand_peaks},
        "memory_not_worse": memory_ok,
        "first_update_s": {
            "control": [(r["wall"] or {}).get("first_update_s") for r in ctl],
            "candidate": [(r["wall"] or {}).get("first_update_s") for r in cand],
        },
        "validations": {
            "control": [r["validations"] for r in ctl],
            "candidate": [r["validations"] for r in cand],
        },
    }


def decision(summary: dict) -> str:
    abba = summary["abba"]
    if not abba.get("present"):
        return "NOT RESOLVED (missing ABBA arm)"
    trace = summary["traces"].get("t_cand_trace", {})
    names = {k["kernel"] for k in trace.get("kernels", {}).values()}
    checks = {
        "gate0": summary["unit_tests"]["passed"],
        "faster_beyond_spread": abba["faster_beyond_spread"],
        "healthy": abba["skipped"] == 0 and abba["nonfinite"] == 0,
        "loss_neutral": abba["loss_neutral"],
        "memory_not_worse": abba["memory_not_worse"],
        "trace_even_kernel": bool(
            trace.get("present")
            and names == {"_relu2_gemm_even_kernel"}
            and trace["relu2_elementwise_ms_per_update"] == 0.0
        ),
    }
    failed = [name for name, ok in checks.items() if not ok]
    return "KEEP" if not failed else "REJECT: " + ", ".join(failed)


def _fmt(value, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def markdown(summary: dict) -> str:
    lines = [f"# M1 tile report: `{Path(summary['suite_dir']).name}`", ""]
    tests = summary["unit_tests"]
    lines += [
        "## Gate 0",
        (
            f"- unit tests: ran {tests.get('ran')}, skipped {tests.get('skipped')}, "
            f"passed: **{tests['passed']}**"
        ),
        "",
        "## Static inspection (offline sm_86 compile, not a timing)",
        "| variant | regs | local B | shared B | CTAs/SM | SASS instr. |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in summary["inspection"].get("variants", {}).items():
        lines.append(
            f"| {name} | {row['registers']} | {row['local_bytes']} | "
            f"{row['shared_bytes']} | {row['ctas_per_sm']} | "
            f"{row['sass_instructions']} |"
        )
    ncu = summary["ncu"]
    lines += ["", "## Nsight Compute", f"- {json.dumps(ncu)[:3000]}"]
    bench = summary["microbench"]
    lines += [
        "",
        "## Microbenchmark (steady state, ms per launch; not end to end)",
        "| arm | fwd | bwd |",
        "|---|---:|---:|",
    ]
    medians = bench.get("medians_ms", {})
    names = sorted({n.rsplit("_", 1)[0] for n in medians})
    for name in names:
        lines.append(
            f"| {name} | {_fmt(medians.get(name + '_fwd'), '.4f')} | "
            f"{_fmt(medians.get(name + '_bwd'), '.4f')} |"
        )
    lines += [
        "",
        "| difference | ms/call | ms/update (estimate, ×72) |",
        "|---|---:|---:|",
    ]
    for name, row in bench.get("derived", {}).items():
        lines.append(
            f"| {name} | {row['ms_per_call']:+.4f} | "
            f"{row['ms_per_update_estimate']:+.1f} |"
        )
    lines += ["", f"- facts: {json.dumps(bench.get('facts', {}))[:4000]}", ""]
    lines += ["## M1 kernels in the traces (P=10,240)"]
    for name, trace in summary["traces"].items():
        if not trace.get("present"):
            lines.append(f"- `{name}`: missing")
            continue
        lines.append(
            f"- `{name}`: M1 kernels {trace['m1_ms_per_update']:.1f} ms/update, "
            f"separate ReLU² {trace['relu2_elementwise_ms_per_update']:.1f}, "
            f"all kernels {_fmt(trace['total_kernel_ms_per_update'], '.1f')}"
        )
        for key, row in trace["kernels"].items():
            lines.append(
                f"  - {key}: {row['calls']} calls, median {row['median_ms']:.3f} ms, "
                f"{row['ms_per_update']:.1f} ms/update"
            )
    abba = summary["abba"]
    lines += ["", "## Mirrored ABBA (smoke_ref, 120 updates; ctl = M1, cand = M1-E)"]
    if abba.get("present"):
        lines += [
            "| phase | ctl s/upd | ctl spread | cand s/upd | cand spread | speed-up |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for phase, row in abba["phases"].items():
            lines.append(
                f"| {phase} | {row['control_mean_s']:.4f} | "
                f"{row['control_spread']:.2%} | {row['candidate_mean_s']:.4f} | "
                f"{row['candidate_spread']:.2%} | {row['speedup']:.4f}× |"
            )
        lines += [
            "",
            (
                f"- max train-loss Δ {_fmt(abba['max_train_loss_delta'], '.2e')} "
                f"(limit {abba['loss_limit']:.2e}, "
                f"control noise {abba['loss_noise']:.2e})"
            ),
            f"- skipped {abba['skipped']}, non-finite {abba['nonfinite']}",
            f"- peak GiB {json.dumps(abba['peak_gib'])}",
            f"- first update s {json.dumps(abba['first_update_s'])}",
        ]
    else:
        lines.append("- missing arms")
    lines += ["", "## Decision", f"- **M1-E** ({FLAGS}): {summary['decision']}"]
    return "\n".join(lines) + "\n"


def build_summary(suite_dir: Path) -> dict:
    summary = {
        "suite_dir": str(suite_dir),
        "unit_tests": check_step2a_speed.unit_tests(
            suite_dir / "gpu_unit_tests" / "unittest.log"
        ),
        "inspection": inspection(suite_dir / "i_inspect" / "inspect.json"),
        "ncu": check_a11_pilot.load_json(suite_dir / "i_ncu" / "ncu.json") or {},
        "microbench": microbench(suite_dir / "b_m1_tiles" / "microbench.json"),
        "traces": {
            name: trace_m1_kernels(suite_dir / name)
            for name in ("t_ctl_trace", "t_cand_trace")
        },
        "abba": compare(suite_dir),
    }
    summary["decision"] = decision(summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite-dir", type=Path, required=True)
    parser.add_argument("--md-out", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = build_summary(args.suite_dir)
    text = markdown(summary)
    args.md_out.write_text(text)
    args.json_out.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
