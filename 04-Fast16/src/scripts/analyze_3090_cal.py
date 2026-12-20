"""Analyze an RTX 3090 calibration suite and compare 1:1 against A10G suites.

Reads ``runs/<suite>/`` outputs (``suite.json``, ``microbench.json``,
``profile_summary.json``, ``profile.jsonl``, ``metrics.jsonl``,
``trace_summary.txt``, ``train.log``, ``nvidia_smi_*.txt``) and produces a
Markdown summary (plus optional JSON) distinguishing direct measurements,
same-settings spreads/IQRs, and missing/incomplete steps.

Usage:
  python scripts/analyze_3090_cal.py runs/rtx3090_cal01
  python scripts/analyze_3090_cal.py runs/rtx3090_cal01 --md-out report.md --json-out report.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path

DEFAULT_A10G_SUITE_NAMES = (
    "a10g_suite01",
    "a10g_suite03_a567",
    "a10g_suite07_a7flat",
    "a10g_suite08_gemmprec",
    "a10g_suite09_systems",
)

MICROBENCH_A10G_ALIASES = {
    "b_loss_head": ("b_loss_head", "a2_bench_loss_head"),
    "b_mlp_3d": ("b_mlp_3d", "a7_bench_mlp_3d"),
    "b_sink": ("b_sink", "a5_bench_sink"),
    "b_qkv": ("b_qkv",),
    "b_norm": ("b_norm",),
    "b_muon": ("b_muon",),
    "s0_mlp_inductor": ("s0_mlp_inductor",),
    "s0_mlp_inductor_triton": ("s0_mlp_inductor_triton",),
    "c0_mlp_codegen": ("c0_mlp_codegen",),
}

SYNC_STEPS = (
    "ref_sync_p10240",
    "ref_sync_full",
    "a2_full_c8",
    "ref_sync_evalckpt",
    "compile_t4",
    "compile_t8",
    "compile_t16",
    "fp16_smoke",
)

MIRRORED_ARMS = (
    ("k_ref", "Reference"),
    ("k_a7b", "A7b-lite (fused_prologue)"),
    ("k_qkv", "#4 QKV (fused)"),
    ("k_norm", "N1 Norm (fused)"),
    ("k_muon", "#5 Muon (merged)"),
    ("k_core", "Core BF16 (A1+A2+A5+A7b)"),
    ("k_comb", "Full BF16 (Core+#4+N1+#5)"),
)

TRACE_TARGET_MARKERS = (
    "threshold_backward",
    "pow_relu",
    "cat",
    "mul_sum_2",
    "mul_sum_21",
)

SMI_PATTERNS = {
    "product_name": re.compile(r"^\s*Product Name\s*:\s*(.+?)\s*$"),
    "temp_c": re.compile(r"^\s*GPU Current Temp\s*:\s*([0-9.]+)\s*C\b"),
    "power_limit_w": re.compile(r"^\s*Current Power Limit\s*:\s*([0-9.]+)\s*W\b"),
    "graphics_mhz": re.compile(r"^\s*Graphics\s*:\s*([0-9.]+)\s*MHz\b"),
    "memory_mhz": re.compile(r"^\s*Memory\s*:\s*([0-9.]+)\s*MHz\b"),
}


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
    records = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def parse_nvidia_smi_summary(path: Path) -> dict:
    """Extract GPU name, power limit, temp and clocks from nvidia-smi -q output."""
    if not path.is_file():
        return {}
    info: dict[str, object] = {}
    for line in path.read_text(errors="replace").splitlines():
        for key, pattern in SMI_PATTERNS.items():
            if key in info:
                continue
            match = pattern.match(line)
            if match:
                val = match.group(1).strip()
                info[key] = val if key == "product_name" else float(val)
    return info


def discover_a10g_dirs(
    suite_dir: Path, explicit: list[Path] | None = None
) -> list[Path]:
    if explicit:
        return [Path(p) for p in explicit if Path(p).is_dir()]
    parent = suite_dir.parent
    return [
        parent / name for name in DEFAULT_A10G_SUITE_NAMES if (parent / name).is_dir()
    ]


def _find_step_file(
    dirs: list[Path], aliases: tuple[str, ...], filename: str
) -> Path | None:
    for d in reversed(dirs):
        for alias in aliases:
            candidate = d / alias / filename
            if candidate.is_file():
                return candidate
    return None


def analyze_suite_header(suite_dir: Path) -> dict:
    data = load_json(suite_dir / "suite.json")
    if not data:
        return {"present": False, "suite": suite_dir.name}
    steps = data.get("steps", [])
    counts = {"ok": 0, "failed": 0, "skipped": 0}
    total_wall_s = 0.0
    step_rows = []
    for s in steps:
        status = s.get("status")
        exit_code = s.get("exit_code")
        if status == "skipped":
            counts["skipped"] += 1
        elif exit_code == 0:
            counts["ok"] += 1
        else:
            counts["failed"] += 1
        dur = s.get("duration_s")
        if not isinstance(dur, (int, float)):
            started = s.get("started_unix")
            ended = s.get("ended_unix")
            if isinstance(started, (int, float)) and isinstance(ended, (int, float)):
                dur = float(ended) - float(started)
        if isinstance(dur, (int, float)):
            total_wall_s += float(dur)
        step_rows.append(
            {
                "name": s.get("name"),
                "kind": s.get("kind"),
                "exit_code": exit_code,
                "status": status,
                "duration_s": dur,
                "start_temperature_c": s.get("start_temperature_c"),
                "cooldown_waited_s": s.get("cooldown_waited_s"),
            }
        )
    return {
        "present": True,
        "suite": data.get("suite", suite_dir.name),
        "status": data.get("status", "unknown"),
        "gpu": data.get("gpu", {}),
        "baseline_temperature_c": data.get("baseline_temperature_c"),
        "counts": counts,
        "total_steps_recorded": len(steps),
        "planned_steps": len(data.get("plan", {}).get("steps", [])),
        "total_step_wall_s": total_wall_s,
        "steps": step_rows,
    }


def _parse_gemm_arm_key(arm_key: str, shape_names: list[str]) -> tuple[str, str] | None:
    for shape in sorted(shape_names, key=len, reverse=True):
        prefix = f"{shape}_"
        if arm_key.startswith(prefix):
            return shape, arm_key[len(prefix) :]
    return None


def analyze_gemm_precision(suite_dir: Path, a10g_dirs: list[Path]) -> dict:
    data = load_json(suite_dir / "g0_gemm_precision" / "microbench.json")
    if not data:
        return {"present": False}
    a10g_path = _find_step_file(a10g_dirs, ("g0_gemm_precision",), "microbench.json")
    a10g_data = load_json(a10g_path) if a10g_path else None
    a10g_arms = a10g_data.get("arms", {}) if a10g_data else {}

    shapes = list(data.get("shapes", {}).keys())
    arms = data.get("arms", {})
    errors = data.get("errors", {})
    rows = []
    for arm_key, arm in arms.items():
        parsed = _parse_gemm_arm_key(arm_key, shapes)
        if not parsed:
            continue
        shape, mode = parsed
        cublas_bf16 = arms.get(f"{shape}_bf16_fp32acc_cublas")
        triton_bf16 = arms.get(f"{shape}_bf16_fp32acc_triton")
        med = arm.get("median_ms")
        a10g_med = a10g_arms.get(arm_key, {}).get("median_ms")
        err = errors.get(arm_key, {})
        rows.append(
            {
                "shape": shape,
                "mode": mode,
                "median_ms": med,
                "iqr_ms": arm.get("iqr_ms"),
                "tflops": arm.get("tflops"),
                "speedup_vs_bf16_cublas": (
                    cublas_bf16["median_ms"] / med if cublas_bf16 and med else None
                ),
                "speedup_vs_bf16_triton": (
                    triton_bf16["median_ms"] / med if triton_bf16 and med else None
                ),
                "a10g_median_ms": a10g_med,
                "a10g_over_3090": (a10g_med / med if a10g_med and med else None),
                "rel_fro": err.get("rel_fro"),
                "max_abs": err.get("max_abs"),
                "nonfinite": err.get("nonfinite"),
            }
        )
    return {
        "present": True,
        "cublas_fp16_accumulation_available": data.get(
            "cublas_fp16_accumulation_available"
        ),
        "shapes": data.get("shapes", {}),
        "rows": rows,
        "a10g_source": str(a10g_path) if a10g_path else None,
    }


def analyze_microbenchmarks(suite_dir: Path, a10g_dirs: list[Path]) -> dict:
    results = {}
    for step_name, aliases in MICROBENCH_A10G_ALIASES.items():
        data = load_json(suite_dir / step_name / "microbench.json")
        if not data:
            results[step_name] = {"present": False}
            continue
        a10g_path = _find_step_file(a10g_dirs, aliases, "microbench.json")
        a10g_data = load_json(a10g_path) if a10g_path else None
        entry: dict[str, object] = {
            "present": True,
            "case": data.get("case"),
            "a10g_source": str(a10g_path) if a10g_path else None,
        }
        if "arms" in data:
            a10g_arms = a10g_data.get("arms", {}) if a10g_data else {}
            arm_rows = []
            for arm_name, arm in data["arms"].items():
                med = arm.get("median_ms")
                a10g_med = a10g_arms.get(arm_name, {}).get("median_ms")
                arm_rows.append(
                    {
                        "arm": arm_name,
                        "median_ms": med,
                        "iqr_ms": arm.get("iqr_ms"),
                        "transient_gib": arm.get("transient_gib"),
                        "a10g_median_ms": a10g_med,
                        "a10g_over_3090": (
                            a10g_med / med if a10g_med and med else None
                        ),
                    }
                )
            entry["arms"] = arm_rows
        elif "compiles" in data:
            entry["compiles"] = data["compiles"]
        elif "variants" in data:
            entry["variants"] = data["variants"]
        results[step_name] = entry
    return results


def _extract_peak_vram_from_profile(
    records: list[dict],
) -> tuple[float | None, float | None]:
    alloc = [
        r["peak_allocated_gib"]
        for r in records
        if r.get("event") == "step"
        and isinstance(r.get("peak_allocated_gib"), (int, float))
    ]
    res = [
        r["peak_reserved_gib"]
        for r in records
        if r.get("event") == "step"
        and isinstance(r.get("peak_reserved_gib"), (int, float))
    ]
    return (max(alloc) if alloc else None, max(res) if res else None)


def _extract_eval_ckpt_events(records: list[dict]) -> dict[str, list[float]]:
    evals: list[float] = []
    ckpts: list[float] = []
    for rec in records:
        if rec.get("event") != "step":
            continue
        regions = rec.get("regions", {})
        if isinstance(regions.get("P3/eval"), (int, float)):
            evals.append(float(regions["P3/eval"]))
        if isinstance(regions.get("P3/checkpoint"), (int, float)):
            ckpts.append(float(regions["P3/checkpoint"]))
    return {"eval_s": evals, "checkpoint_s": ckpts}


def analyze_sync_profiles(suite_dir: Path, a10g_dirs: list[Path]) -> dict:
    out = {}
    for step_name in SYNC_STEPS:
        step_dir = suite_dir / step_name
        summary = load_json(step_dir / "profile_summary.json")
        if not summary:
            out[step_name] = {"present": False}
            continue
        prof_records = load_jsonl(step_dir / "profile.jsonl")
        metrics_records = load_jsonl(step_dir / "metrics.jsonl")
        step1 = next(
            (
                r
                for r in prof_records
                if r.get("event") == "step" and r.get("step") == 1
            ),
            None,
        )
        peak_alloc, peak_res = _extract_peak_vram_from_profile(prof_records)
        eval_ckpt = _extract_eval_ckpt_events(prof_records)

        a10g_path = _find_step_file(a10g_dirs, (step_name,), "profile_summary.json")
        a10g_summary = load_json(a10g_path) if a10g_path else None
        regions = {}
        a10g_regions = a10g_summary.get("regions", {}) if a10g_summary else {}
        for rname in (
            "P1/forward",
            "P1/backward",
            "P1/opt_muon",
            "P1/opt_adamw",
            "P1/grad_clip",
            "P1/data_fetch",
        ):
            r = summary.get("regions", {}).get(rname)
            if not r:
                continue
            mean_s = r.get("steady_mean_s")
            a10g_mean = a10g_regions.get(rname, {}).get("steady_mean_s")
            regions[rname] = {
                "steady_mean_s": mean_s,
                "steady_share": r.get("steady_share"),
                "a10g_steady_mean_s": a10g_mean,
                "a10g_over_3090": (
                    a10g_mean / mean_s if a10g_mean and mean_s else None
                ),
            }

        steady_step = summary.get("steady_mean_step_s")
        a10g_steady_step = (
            a10g_summary.get("steady_mean_step_s") if a10g_summary else None
        )
        entry: dict[str, object] = {
            "present": True,
            "steps": summary.get("steps"),
            "steady_steps": summary.get("steady_steps"),
            "skipped_wall_s": summary.get("steady_wall_s")
            and summary.get("skipped_wall_s"),
            "steady_mean_step_s": steady_step,
            "a10g_steady_mean_step_s": a10g_steady_step,
            "a10g_over_3090_step": (
                a10g_steady_step / steady_step
                if a10g_steady_step and steady_step
                else None
            ),
            "peak_allocated_gib": peak_alloc,
            "peak_reserved_gib": peak_res,
            "step1": (
                {
                    "wall_s": step1.get("wall_s"),
                    "forward_s": step1.get("regions", {}).get("P1/forward"),
                    "backward_s": step1.get("regions", {}).get("P1/backward"),
                    "opt_muon_s": step1.get("regions", {}).get("P1/opt_muon"),
                }
                if step1
                else None
            ),
            "regions": regions,
            "eval_s": eval_ckpt["eval_s"],
            "checkpoint_s": eval_ckpt["checkpoint_s"],
            "a10g_source": str(a10g_path) if a10g_path else None,
        }
        if step_name == "fp16_smoke":
            train_events = [r for r in metrics_records if r.get("event") == "train"]
            null_grad_windows = sum(
                1 for r in train_events if r.get("grad_norm") is None
            )
            losses = [
                r["loss"]
                for r in train_events
                if isinstance(r.get("loss"), (int, float))
            ]
            nonfinite_losses = sum(1 for x in losses if not math.isfinite(x))
            entry["fp16_stats"] = {
                "train_windows": len(train_events),
                "null_grad_norm_windows": null_grad_windows,
                "nonfinite_losses": nonfinite_losses,
                "last_loss": losses[-1] if losses else None,
            }
        out[step_name] = entry
    return out


def _summarize_arm_metrics(arm_dir: Path) -> dict | None:
    records = load_jsonl(arm_dir / "metrics.jsonl")
    if not records:
        return None
    start = next((r for r in records if r.get("event") == "start"), None)
    train_rows = [r for r in records if r.get("event") == "train"]
    if not start or not train_rows:
        return None
    tokens_per_step = int(start.get("schedule", {}).get("tokens_per_step", 163840))
    by_step = {int(r["step"]): r for r in train_rows if "step" in r}

    def window_stats(step_ids: tuple[int, ...]) -> tuple[float | None, float | None]:
        tps = [
            float(by_step[s]["tokens_per_second"])
            for s in step_ids
            if s in by_step and by_step[s].get("tokens_per_second")
        ]
        if not tps:
            return None, None
        mean_tps = statistics.mean(tps)
        return mean_tps, tokens_per_step / mean_tps

    p10240_tps, p10240_s = window_stats((20, 30, 40, 50, 60))
    p14336_tps, p14336_s = window_stats((80,))
    full_tps, full_s = window_stats((100, 110))

    step1 = by_step.get(1)
    step1_s = None
    if step1 and step1.get("tokens_per_second"):
        step1_s = tokens_per_step / float(step1["tokens_per_second"])

    stall_14336_s = None
    if 70 in by_step and by_step[70].get("tokens_per_second") and p14336_s is not None:
        win70_s = 10.0 * tokens_per_step / float(by_step[70]["tokens_per_second"])
        stall_14336_s = win70_s - 10.0 * p14336_s

    stall_full_s = None
    if 90 in by_step and by_step[90].get("tokens_per_second") and full_s is not None:
        win90_s = 10.0 * tokens_per_step / float(by_step[90]["tokens_per_second"])
        stall_full_s = win90_s - 10.0 * full_s

    smi_before = parse_nvidia_smi_summary(arm_dir / "nvidia_smi_before.txt")
    smi_after = parse_nvidia_smi_summary(arm_dir / "nvidia_smi_after.txt")
    return {
        "max_step": max(by_step),
        "step1_s": step1_s,
        "p10240_tps": p10240_tps,
        "p10240_s": p10240_s,
        "p14336_tps": p14336_tps,
        "p14336_s": p14336_s,
        "full_tps": full_tps,
        "full_s": full_s,
        "stall_14336_s": stall_14336_s,
        "stall_full_s": stall_full_s,
        "temp_before_c": smi_before.get("temp_c"),
        "temp_after_c": smi_after.get("temp_c"),
    }


def _pair_aggregate(
    arm1: dict | None, arm2: dict | None, key: str
) -> tuple[float | None, float | None]:
    vals = [a[key] for a in (arm1, arm2) if a is not None and a.get(key) is not None]
    if not vals:
        return None, None
    mean_v = statistics.mean(vals)
    if len(vals) < 2 or mean_v == 0:
        return mean_v, None
    spread_pct = abs(vals[0] - vals[1]) / mean_v * 100.0
    return mean_v, spread_pct


def analyze_mirrored_arms(suite_dir: Path) -> dict:
    pairs = {}
    for prefix, label in MIRRORED_ARMS:
        a1 = _summarize_arm_metrics(suite_dir / f"{prefix}_1")
        a2 = _summarize_arm_metrics(suite_dir / f"{prefix}_2")
        if a1 is None and a2 is None:
            pairs[prefix] = {"present": False, "label": label}
            continue
        p10240_s, p10240_spread = _pair_aggregate(a1, a2, "p10240_s")
        p14336_s, p14336_spread = _pair_aggregate(a1, a2, "p14336_s")
        full_s, full_spread = _pair_aggregate(a1, a2, "full_s")
        step1_s, step1_spread = _pair_aggregate(a1, a2, "step1_s")
        stall14_s, _ = _pair_aggregate(a1, a2, "stall_14336_s")
        stallfull_s, _ = _pair_aggregate(a1, a2, "stall_full_s")
        pairs[prefix] = {
            "present": True,
            "label": label,
            "arm1": a1,
            "arm2": a2,
            "p10240_s": p10240_s,
            "p10240_spread_pct": p10240_spread,
            "p14336_s": p14336_s,
            "p14336_spread_pct": p14336_spread,
            "full_s": full_s,
            "full_spread_pct": full_spread,
            "step1_s": step1_s,
            "step1_spread_pct": step1_spread,
            "stall_14336_s": stall14_s,
            "stall_full_s": stallfull_s,
        }

    ref = pairs.get("k_ref", {})
    ref_p10240 = ref.get("p10240_s")
    ref_spread = ref.get("p10240_spread_pct") or 0.0
    for prefix, entry in pairs.items():
        if (
            not entry.get("present")
            or ref_p10240 is None
            or entry.get("p10240_s") is None
        ):
            continue
        delta_s = entry["p10240_s"] - ref_p10240
        delta_pct = (delta_s / ref_p10240) * 100.0
        arm_spread = entry.get("p10240_spread_pct") or 0.0
        noise_floor = max(ref_spread, arm_spread)
        entry["delta_p10240_ms"] = delta_s * 1000.0
        entry["delta_p10240_pct"] = delta_pct
        entry["above_noise_p10240"] = (
            abs(delta_pct) > noise_floor if prefix != "k_ref" else False
        )
    return pairs


def parse_trace_summary(path: Path, *, top_n: int = 12) -> dict:
    if not path.is_file():
        return {"present": False}
    rows = []
    seen_consecutive: tuple[str, str] | None = None
    for line in path.read_text(errors="replace").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(
            ("-", "Name ", "trace_steps_", "Self CPU time total")
        ):
            continue
        parts = stripped.rsplit(None, 10)
        if len(parts) < 11:
            continue
        name = parts[0]
        self_cuda = parts[6]
        self_cuda_pct = parts[7]
        calls = parts[10]
        key = (name, self_cuda)
        if key == seen_consecutive:
            continue
        seen_consecutive = key
        if name.startswith("P1/") or name == "Command Buffer Full":
            continue
        rows.append(
            {
                "name": name,
                "self_cuda": self_cuda,
                "self_cuda_pct": self_cuda_pct,
                "calls": int(calls) if calls.isdigit() else calls,
            }
        )
    raw_text = path.read_text(errors="replace")
    markers = {m: (m in raw_text) for m in TRACE_TARGET_MARKERS}
    return {"present": True, "top_kernels": rows[:top_n], "markers": markers}


def analyze_traces(suite_dir: Path, a10g_dirs: list[Path]) -> dict:
    traces = {}
    for step_name in ("ref_trace_p10240", "ref_trace_full", "comb_trace_p10240"):
        parsed = parse_trace_summary(suite_dir / step_name / "trace_summary.txt")
        if step_name == "ref_trace_p10240":
            a10g_path = _find_step_file(
                a10g_dirs, ("ref_trace_p10240",), "trace_summary.txt"
            )
            if a10g_path:
                parsed["a10g_source"] = str(a10g_path)
        traces[step_name] = parsed
    return traces


def build_report(suite_dir: Path, a10g_dirs: list[Path]) -> dict:
    return {
        "suite_dir": str(suite_dir),
        "a10g_dirs": [str(d) for d in a10g_dirs],
        "header": analyze_suite_header(suite_dir),
        "gemm_precision": analyze_gemm_precision(suite_dir, a10g_dirs),
        "microbenchmarks": analyze_microbenchmarks(suite_dir, a10g_dirs),
        "sync_profiles": analyze_sync_profiles(suite_dir, a10g_dirs),
        "mirrored_arms": analyze_mirrored_arms(suite_dir),
        "traces": analyze_traces(suite_dir, a10g_dirs),
    }


def _fmt(val: float | None, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val:{fmt}}{suffix}"


def render_markdown(report: dict) -> str:
    lines: list[str] = []
    hdr = report["header"]
    lines.append(f"# Calibration & Decision Report — `{hdr.get('suite', '?')}`")
    lines.append("")
    if hdr.get("present"):
        gpu = hdr.get("gpu", {})
        c = hdr["counts"]
        lines.append(
            f"- **Status:** `{hdr['status']}` | **GPU:** `{gpu.get('name', '?')}` "
            f"(power limit `{gpu.get('power_limit_w', '?')} W`, baseline temp `{hdr.get('baseline_temperature_c', '?')} °C`)"
        )
        lines.append(
            f"- **Steps:** {c['ok']} ok / {c['failed']} failed / {c['skipped']} skipped "
            f"(recorded {hdr['total_steps_recorded']}/{hdr['planned_steps']}, step sum `{hdr['total_step_wall_s'] / 60:.1f} min`)"
        )
    else:
        lines.append("- `suite.json` not found.")

    gemm = report["gemm_precision"]
    lines.extend(["", "## 1. GEMM Precision & A11 Roofline (`g0_gemm_precision`)"])
    if gemm.get("present"):
        lines.append(
            f"- `cublas_fp16_accumulation_available`: `{gemm.get('cublas_fp16_accumulation_available')}`"
        )
        lines.append("")
        lines.append(
            "| Shape | Mode | 3090 (ms) | TFLOP/s | vs bf16_cublas | vs bf16_triton | A10G/3090 | rel_fro | nonfinite |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in gemm["rows"]:
            lines.append(
                f"| `{r['shape']}` | `{r['mode']}` | {_fmt(r['median_ms'], '.3f')} | "
                f"{_fmt(r['tflops'], '.1f')} | {_fmt(r['speedup_vs_bf16_cublas'], '.2f', '×')} | "
                f"{_fmt(r['speedup_vs_bf16_triton'], '.2f', '×')} | {_fmt(r['a10g_over_3090'], '.2f', '×')} | "
                f"{_fmt(r['rel_fro'], '.2e')} | {r['nonfinite'] if r['nonfinite'] is not None else '—'} |"
            )
    else:
        lines.append("- Not present.")

    lines.extend(["", "## 2. Component Microbenchmarks (3090 vs A10G)"])
    lines.append(
        "| Step | Arm | 3090 median (ms) | IQR (ms) | Transient (GiB) | A10G (ms) | A10G/3090 |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    any_mb = False
    for step_name, mb in report["microbenchmarks"].items():
        if not mb.get("present") or "arms" not in mb:
            continue
        any_mb = True
        for r in mb["arms"]:
            lines.append(
                f"| `{step_name}` | `{r['arm']}` | {_fmt(r['median_ms'], '.3f')} | "
                f"{_fmt(r['iqr_ms'], '.3f')} | {_fmt(r['transient_gib'], '.3f')} | "
                f"{_fmt(r['a10g_median_ms'], '.3f')} | {_fmt(r['a10g_over_3090'], '.2f', '×')} |"
            )
    if not any_mb:
        lines.append("| — | — | — | — | — | — | — |")

    lines.extend(["", "## 3. Sync Profiles, Eval/Ckpt & Compile Scaling"])
    lines.append(
        "| Step | Steady s/upd | A10G/3090 | Step-1 cold (s) | Peak alloc/res (GiB) | Notes |"
    )
    lines.append("|---|---:|---:|---:|---|---|")
    for step_name, sp in report["sync_profiles"].items():
        if not sp.get("present"):
            continue
        notes = []
        if sp.get("eval_s"):
            notes.append(f"eval={[round(x, 2) for x in sp['eval_s']]}")
        if sp.get("checkpoint_s"):
            notes.append(f"ckpt={[round(x, 2) for x in sp['checkpoint_s']]}")
        if "fp16_stats" in sp:
            fs = sp["fp16_stats"]
            notes.append(
                f"null_grad_windows={fs['null_grad_norm_windows']}/{fs['train_windows']}, "
                f"nonfinite_loss={fs['nonfinite_losses']}"
            )
        step1_wall = sp["step1"]["wall_s"] if sp.get("step1") else None
        vram = f"{_fmt(sp.get('peak_allocated_gib'), '.2f')} / {_fmt(sp.get('peak_reserved_gib'), '.2f')}"
        lines.append(
            f"| `{step_name}` | {_fmt(sp.get('steady_mean_step_s'), '.3f')} | "
            f"{_fmt(sp.get('a10g_over_3090_step'), '.2f', '×')} | {_fmt(step1_wall, '.1f')} | "
            f"{vram} | {', '.join(notes) if notes else '—'} |"
        )

    lines.extend(
        ["", "## 4. Mirrored End-to-End Arms (Pair Means & Same-Settings Spread)"]
    )
    lines.append(
        "| Arm | P=10,240 s/upd | Spread | Δ vs ref | Above noise? | P=14,336 s/upd | Full s/upd | Cold step-1 (s) |"
    )
    lines.append("|---|---:|---:|---:|---|---:|---:|---:|")
    for prefix, entry in report["mirrored_arms"].items():
        if not entry.get("present"):
            continue
        lines.append(
            f"| `{prefix}` ({entry['label']}) | {_fmt(entry.get('p10240_s'), '.3f')} | "
            f"{_fmt(entry.get('p10240_spread_pct'), '.2f', '%')} | "
            f"{_fmt(entry.get('delta_p10240_pct'), '+.2f', '%')} ({_fmt(entry.get('delta_p10240_ms'), '+.1f', ' ms')}) | "
            f"{'YES' if entry.get('above_noise_p10240') else 'no'} | "
            f"{_fmt(entry.get('p14336_s'), '.3f')} | {_fmt(entry.get('full_s'), '.3f')} | "
            f"{_fmt(entry.get('step1_s'), '.1f')} |"
        )

    lines.extend(["", "## 5. Trace Mechanism Checks"])
    for step_name, tr in report["traces"].items():
        if not tr.get("present"):
            continue
        markers = ", ".join(f"{k}={v}" for k, v in tr["markers"].items())
        lines.append(f"- **`{step_name}`** markers: {markers}")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("suite_dir", type=Path, help="Path to runs/<suite>")
    parser.add_argument(
        "--a10g-dir",
        type=Path,
        nargs="*",
        default=None,
        help="Optional A10G suite directories for 1:1 comparison",
    )
    parser.add_argument("--md-out", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    a10g_dirs = discover_a10g_dirs(args.suite_dir, args.a10g_dir)
    report = build_report(args.suite_dir, a10g_dirs)
    md = render_markdown(report)
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
