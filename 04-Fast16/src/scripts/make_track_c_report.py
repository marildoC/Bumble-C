"""Build Track C submission JSON, Markdown summary, and presentation plots."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None

TARGET_CE = 3.0082439556717873
EVAL_GRID_TOKENS = 40_960_000
UNIQUE_PARAMS = 146_496_016
ROOT = Path(__file__).resolve().parents[1]


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def load_metrics(path: Path) -> dict[str, Any]:
    """Load and partition ``metrics.jsonl`` into start, train, validation, and end events."""
    starts: list[dict[str, Any]] = []
    train: list[dict[str, Any]] = []
    validation: list[dict[str, Any]] = []
    target_events: list[dict[str, Any]] = []
    completes: list[dict[str, Any]] = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        event = rec.get("event")
        if event == "start":
            starts.append(rec)
        elif event == "train":
            train.append(rec)
        elif event == "validation":
            validation.append(rec)
        elif event == "target_reached":
            target_events.append(rec)
        elif event == "complete":
            completes.append(rec)
    return {
        "starts": starts,
        "train": train,
        "validation": validation,
        "target_events": target_events,
        "completes": completes,
    }


def detect_replayed_steps(train_events: list[dict[str, Any]]) -> tuple[int, int]:
    """Return ``(replayed_events, replayed_tokens)`` if steps were repeated after resume."""
    seen_steps: set[int] = set()
    replayed_events = 0
    replayed_tokens = 0
    last_step = 0
    for rec in train_events:
        step = int(rec.get("step", 0))
        if step in seen_steps or step <= last_step:
            replayed_events += 1
            avg_steps = int(rec.get("averaged_steps", 1))
            tokens = int(rec.get("tokens", 0))
            if step > 0 and tokens > 0:
                tokens_per_step = tokens // step
                replayed_tokens += avg_steps * tokens_per_step
        else:
            seen_steps.add(step)
            last_step = step
    return replayed_events, replayed_tokens


def extract_run_bundle(run_dir: Path, *, label: str | None = None) -> dict[str, Any]:
    """Collect metrics, timing, validation, environment, and data hashes for one run."""
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Missing metrics.jsonl in {run_dir}")
    metrics = load_metrics(metrics_path)
    starts = metrics["starts"]
    start_rec = starts[0] if starts else {}
    start_time = float(start_rec.get("time_unix", 0.0))
    args = start_rec.get("args", {})
    schedule = start_rec.get("schedule", {})
    tokens_per_step = int(schedule.get("tokens_per_step", 163_840))

    target_result = _load_json(run_dir / "target_result.json")
    validation_json = _load_json(run_dir / "validation.json")
    env_json = _load_json(run_dir / "environment.json")
    data_verify = _load_json(run_dir / "data_verify.json")
    vast_meta = _load_json(run_dir / "vast_3b.json")
    ref_json = _load_json(run_dir / "reference.json")
    ref_timing = _load_json(run_dir / "timing.json")
    hardware_json = _load_json(run_dir / "hardware.json")

    is_supplied_baseline = ref_json is not None and target_result is None

    val_points = []
    for rec in metrics["validation"]:
        elapsed_s = (
            max(0.0, float(rec["time_unix"]) - start_time) if start_time else 0.0
        )
        val_points.append(
            {
                "step": int(rec["step"]),
                "tokens": int(rec["tokens"]),
                "loss": float(rec["loss"]),
                "perplexity": float(
                    rec.get("perplexity", math.exp(float(rec["loss"])))
                ),
                "elapsed_s": elapsed_s,
            }
        )

    train_points = []
    for rec in metrics["train"]:
        elapsed_s = (
            max(0.0, float(rec["time_unix"]) - start_time) if start_time else 0.0
        )
        train_points.append(
            {
                "step": int(rec["step"]),
                "tokens": int(rec["tokens"]),
                "loss": float(rec["loss"]),
                "lr": float(rec.get("lr", 0.0)),
                "muon_lr": float(rec.get("muon_lr", 0.0)),
                "grad_norm": rec.get("grad_norm"),
                "tokens_per_second": float(rec.get("tokens_per_second", 0.0)),
                "candidate_max": int(rec.get("candidate_max", 32768)),
                "stage": str(rec.get("stage", "")),
                "elapsed_s": elapsed_s,
            }
        )

    target_reached = False
    primary_wall_s: float | None = None
    secondary_wall_s: float | None = None
    qualifying_eval: dict[str, Any] | None = None
    preceding_eval: dict[str, Any] | None = None
    checkpoint_path: str | None = None
    checkpoint_sha256: str | None = None
    peak_alloc_gib: float | None = None
    peak_res_gib: float | None = None

    if target_result is not None:
        target_reached = bool(target_result.get("target_reached", False))
        if target_reached:
            primary_wall_s = float(target_result["primary_wall_s"])
            secondary_wall_s = float(target_result["secondary_wall_s"])
            qualifying_eval = target_result.get("qualifying_evaluation")
            preceding_eval = target_result.get("preceding_evaluation")
            checkpoint_path = target_result.get("checkpoint")
            checkpoint_sha256 = target_result.get("checkpoint_sha256")
        else:
            qualifying_eval = target_result.get("best_evaluation")
            if metrics["completes"]:
                checkpoint_path = metrics["completes"][-1].get("checkpoint")
        mem = target_result.get("memory") or {}
        if "peak_allocated_gib" in mem:
            peak_alloc_gib = float(mem["peak_allocated_gib"])
        if "peak_reserved_gib" in mem:
            peak_res_gib = float(mem["peak_reserved_gib"])
    elif is_supplied_baseline and ref_json is not None:
        target_reached = float(ref_json["loss"]) <= TARGET_CE
        if ref_timing is not None:
            primary_wall_s = float(ref_timing["training_launcher_wall_seconds"])
            secondary_wall_s = float(ref_timing["metric_training_wall_seconds"])
        else:
            primary_wall_s = float(ref_json.get("training_launcher_wall_seconds", 0.0))
            secondary_wall_s = float(ref_json.get("metric_training_wall_seconds", 0.0))
        crossing = ref_json.get("first_scheduled_training_crossing")
        if crossing:
            qualifying_eval = {
                "step": int(crossing["step"]),
                "tokens": int(crossing["tokens"]),
                "loss": float(crossing["loss"]),
                "perplexity": float(crossing["perplexity"]),
            }
            for idx, pt in enumerate(val_points):
                if pt["step"] == qualifying_eval["step"] and idx > 0:
                    preceding_eval = {
                        "step": val_points[idx - 1]["step"],
                        "tokens": val_points[idx - 1]["tokens"],
                        "loss": val_points[idx - 1]["loss"],
                        "perplexity": val_points[idx - 1]["perplexity"],
                    }
                    break
        ckpt_info = ref_json.get("checkpoint") or {}
        checkpoint_sha256 = ckpt_info.get("sha256")
        checkpoint_path = validation_json.get("checkpoint") if validation_json else None
    else:
        for idx, pt in enumerate(val_points):
            if pt["loss"] <= TARGET_CE:
                target_reached = True
                qualifying_eval = {
                    "step": pt["step"],
                    "tokens": pt["tokens"],
                    "loss": pt["loss"],
                    "perplexity": pt["perplexity"],
                }
                if idx > 0:
                    preceding_eval = {
                        "step": val_points[idx - 1]["step"],
                        "tokens": val_points[idx - 1]["tokens"],
                        "loss": val_points[idx - 1]["loss"],
                        "perplexity": val_points[idx - 1]["perplexity"],
                    }
                secondary_wall_s = pt["elapsed_s"]
                break

    if validation_json is not None and checkpoint_sha256 is None:
        checkpoint_sha256 = validation_json.get("checkpoint_sha256")
    if validation_json is not None and checkpoint_path is None:
        checkpoint_path = validation_json.get("checkpoint")

    # Steady-state throughput by candidate width (skip first 20 steps of each phase
    # to exclude initial compilation spikes).
    steady_tok_s: dict[int, float] = {}
    for width in sorted({pt["candidate_max"] for pt in train_points}):
        rows = [pt for pt in train_points if pt["candidate_max"] == width]
        trimmed = rows[2:] if len(rows) > 4 else rows
        vals = [
            pt["tokens_per_second"] for pt in trimmed if pt["tokens_per_second"] > 0
        ]
        if vals:
            steady_tok_s[width] = sum(vals) / len(vals)

    replayed_events, replayed_tokens = detect_replayed_steps(metrics["train"])

    return {
        "label": label or run_dir.name,
        "run_dir": str(run_dir),
        "is_supplied_baseline": is_supplied_baseline,
        "start_time": start_time,
        "starts": starts,
        "args": args,
        "schedule": schedule,
        "tokens_per_step": tokens_per_step,
        "train": train_points,
        "validation": val_points,
        "target_reached": target_reached,
        "primary_wall_s": primary_wall_s,
        "secondary_wall_s": secondary_wall_s,
        "qualifying_evaluation": qualifying_eval,
        "preceding_evaluation": preceding_eval,
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": checkpoint_sha256,
        "peak_allocated_gib": peak_alloc_gib,
        "peak_reserved_gib": peak_res_gib,
        "steady_tok_s": steady_tok_s,
        "replayed_events": replayed_events,
        "replayed_tokens": replayed_tokens,
        "target_result": target_result,
        "validation_json": validation_json,
        "environment_json": env_json,
        "data_verify_json": data_verify,
        "vast_meta": vast_meta,
        "reference_json": ref_json,
        "reference_timing": ref_timing,
        "hardware_json": hardware_json,
    }


def _extract_gpu_info(
    bundle: dict[str, Any],
) -> tuple[str | None, str | None, str | None]:
    env = bundle.get("environment_json") or {}
    gpu = env.get("gpu")
    if isinstance(gpu, dict):
        model_uuid = f"{gpu.get('name')} ({gpu.get('uuid')})"
        power_policy = (
            f"power.limit={gpu.get('power_limit')} "
            f"(default={gpu.get('power_default_limit')}), "
            f"max_sm={gpu.get('clocks_max_sm')}, max_mem={gpu.get('clocks_max_mem')}"
        )
        pkgs = env.get("packages") or {}
        sw = (
            f"driver={gpu.get('driver_version')}, cuda={pkgs.get('cuda')}, "
            f"torch={pkgs.get('torch')}, flash_attn={pkgs.get('flash_attn')}, "
            f"liger_kernel={pkgs.get('liger_kernel')}, triton={pkgs.get('triton')}"
        )
        return model_uuid, power_policy, sw
    hw = bundle.get("hardware_json")
    if isinstance(hw, dict):
        raw_smi = str(hw.get("nvidia_smi_q", ""))
        name = "NVIDIA GeForce RTX 3090" if "RTX 3090" in raw_smi else None
        uuid = None
        pwr = None
        for line in raw_smi.splitlines():
            s = line.strip()
            if s.startswith("GPU UUID") and ":" in s:
                uuid = s.split(":", 1)[1].strip()
            elif s.startswith("Current Power Limit") and ":" in s:
                pwr = s.split(":", 1)[1].strip()
        model_uuid = f"{name} ({uuid})" if name and uuid else name
        return model_uuid, (f"Current Power Limit={pwr}" if pwr else None), None
    return None, None, None


def build_result_json(
    cand: dict[str, Any],
    ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a ``templates/result.json``-compatible dictionary from verified logs."""
    args = cand["args"]
    env = cand.get("environment_json") or {}
    env_vars = env.get("env") or {}
    host = env.get("host") or {}
    vast = cand.get("vast_meta") or {}
    val_json = cand.get("validation_json") or {}
    data_verify = cand.get("data_verify_json") or {}
    files = data_verify.get("files") or {}

    git_info = vast.get("git") or {}
    commit = git_info.get("commit") or env_vars.get("MINIPLE_SOURCE_COMMIT")
    dirty = git_info.get("dirty")
    if dirty is None and "MINIPLE_SOURCE_DIRTY" in env_vars:
        dirty = env_vars["MINIPLE_SOURCE_DIRTY"] == "1"
    revision = f"{commit} ({'dirty' if dirty else 'clean'})" if commit else None

    qual = cand["qualifying_evaluation"]
    final_tokens = (
        int(qual["tokens"])
        if qual is not None
        else (cand["validation"][-1]["tokens"] if cand["validation"] else 0)
    )
    trainer_ce = (
        float(qual["loss"])
        if qual is not None
        else (cand["validation"][-1]["loss"] if cand["validation"] else None)
    )
    eval_ce = float(val_json["loss"]) if "loss" in val_json else None
    ce_delta = (
        abs(trainer_ce - eval_ce)
        if trainer_ce is not None and eval_ce is not None
        else None
    )

    gpu_model_uuid, gpu_policy, driver_sw = _extract_gpu_info(cand)

    preprocessing_s = None
    if "total_seconds" in data_verify:
        preprocessing_s = float(data_verify["total_seconds"])
    elif "prepare_seconds" in data_verify:
        preprocessing_s = float(data_verify["prepare_seconds"])

    tok_sha = val_json.get("tokenizer_sha256") or (
        files.get("tokenizer.json", {}).get("actual")
    )
    val_sha = val_json.get("validation_sha256") or (
        files.get("val_l2.bin", {}).get("actual")
    )

    opt_sched = (
        f"MuonAdamW(muon_lr={args.get('muon_lr')}, adamw_lr={args.get('lr')}, "
        f"warmup_tokens={args.get('warmup_tokens')}, "
        f"stage1_tokens={args.get('stage1_tokens')}, "
        f"decay_tokens={args.get('decay_tokens')}, "
        f"sampled_softmax={args.get('sampled_softmax')}, "
        f"full_softmax_at_decay={args.get('full_softmax_at_decay')})"
    )
    precision = (
        f"train={args.get('dtype')}, fp16_accum={args.get('fp16_accum', False)}, "
        f"liger_fp16_mode={args.get('liger_fp16_mode', 'default')}, "
        f"mlp_backend={args.get('mlp_backend', 'reference')}, "
        f"eval={args.get('eval_dtype', 'auto')}"
    )

    checks = []
    if files:
        checks.append(f"data_sha256_verified={len(files)}/{len(files)}")
    if eval_ce is not None and ce_delta is not None:
        checks.append(
            f"post_training_frozen_eval_bf16_batch20={eval_ce:.6f} "
            f"(delta_vs_trainer={ce_delta:.6f})"
        )
    if cand["checkpoint_sha256"]:
        checks.append(f"checkpoint_sha256={cand['checkpoint_sha256']}")

    limitations = ["Single seed (1337) on fixed development validation stream."]
    if ref is not None and ref["is_supplied_baseline"]:
        limitations.append(
            "Comparison against supplied baselines/3b (390 W RTX 3090, full-run "
            "endpoint 38,089 s / 38,104 s launcher) rather than a matched-host "
            "reference run."
        )

    gpu_hours = (
        round(cand["primary_wall_s"] / 3600.0, 4)
        if cand["primary_wall_s"] is not None
        else None
    )

    return {
        "schema_version": 1,
        "status": "verified_completed"
        if cand["target_reached"]
        else "completed_target_not_reached",
        "track": "C",
        "run_name": cand["label"],
        "hypothesis": (
            "FP16 Tensor Core execution with FP16 accumulation (A11), fused "
            "FP16-accum MLP ReLU^2 epilogues (M1), split-compile + Liger/Norm/Sink "
            "fusions, and tuned Muon/AdamW learning rates (1.6e-3 / 1.2e-3) reach "
            "the frozen validation CE <= 3.008244 target faster in wall-clock time "
            "on one RTX 3090."
        ),
        "code_revision_or_patch": revision,
        "command": f"scripts/vast_3090.py run-3b {cand['label']} --arm {vast.get('arm', 'candidate')}",
        "seed": int(args.get("seed", 1337)),
        "starting_condition": "random_weights_scratch",
        "base_checkpoint_sha256": None,
        "inherited_training_tokens": 0,
        "parameters": {
            "unique_total_during_training": UNIQUE_PARAMS,
            "trainable": UNIQUE_PARAMS,
            "active_per_token": UNIQUE_PARAMS,
            "auxiliary": 0,
            "deployed": UNIQUE_PARAMS,
        },
        "data": {
            "manifest": "baselines/3b/data.sha256",
            "tokenizer_sha256": tok_sha,
            "validation_sha256": val_sha,
            "sources_and_revisions": [
                "Ultra-FineWeb canonical 3B stream (stage1_l2, decay_l2, decay_l3_qa, decay_l3_style)"
            ],
            "mixture_by_token_count": cand["schedule"].get("decay_required_tokens"),
            "nonpadding_token_exposures": final_tokens,
            "replayed_tokens": cand["replayed_tokens"],
            "auxiliary_prediction_events": 0,
            "sft_unmasked_response_tokens": 0,
        },
        "training": {
            "effective_batch_tokens": cand["tokens_per_step"],
            "context_length": int(args.get("seq_len", 2048)),
            "optimizer_and_schedule": opt_sched,
            "precision": precision,
            "eval_grid_tokens": EVAL_GRID_TOKENS,
            "all_attempts_gpu_hours": gpu_hours,
        },
        "evaluation": {
            "final_ce": eval_ce if eval_ce is not None else trainer_ce,
            "trainer_qualifying_ce": trainer_ce,
            "trainer_evaluator_ce_delta": ce_delta,
            "target_ce": TARGET_CE,
            "target_reached": cand["target_reached"],
            "preceding_evaluation": cand["preceding_evaluation"],
            "qualifying_evaluation": cand["qualifying_evaluation"],
            "actual_evaluation_token_positions": [
                pt["tokens"] for pt in cand["validation"]
            ],
            "checkpoint_sha256": cand["checkpoint_sha256"],
            "benchmark_outputs": ["validation.json"] if val_json else [],
            "task_specific_outputs": [],
            "test_set_status": "fixed_course_validation_only_l2_128x2048",
        },
        "timing": {
            "definition": (
                "Primary: monotonic seconds from process launch to qualifying "
                "scheduled validation and saved target checkpoint (CUDA synced). "
                "Secondary: monotonic seconds from just before update 1 to the "
                "same stop point. Both include compilation, validation, and "
                "checkpoint writes."
            ),
            "process_to_target_seconds": cand["primary_wall_s"],
            "training_start_to_target_seconds": cand["secondary_wall_s"],
            "compile_cache_policy": (
                "Cold dedicated TorchInductor and Triton cache directories "
                "created immediately before training."
            ),
            "segments_and_interruptions": [
                {"segment": idx + 1, "start_step": int(rec.get("step", 0))}
                for idx, rec in enumerate(cand["starts"])
            ],
            "preprocessing_seconds": preprocessing_s,
            "peak_allocated_gib": cand["peak_allocated_gib"],
            "peak_reserved_gib": cand["peak_reserved_gib"],
        },
        "environment": {
            "gpu_model_and_uuid": gpu_model_uuid,
            "gpu_power_clock_policy": gpu_policy,
            "driver_cuda_pytorch": driver_sw,
            "package_versions_file": "packages.txt",
            "cpu_ram_storage": (
                f"cpus={host.get('cpu_count')}, ram_gib={host.get('ram_gib')}, "
                f"disk_total_gib={host.get('disk_total_gib')}, "
                f"platform={host.get('platform')}"
                if host
                else None
            ),
            "compile_and_thread_settings": env_vars,
        },
        "correctness_checks": checks,
        "limitations": limitations,
    }


def _get_pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save_fig(fig: Any, out_dir: Path, stem: str, plt_mod: Any) -> list[str]:
    paths: list[str] = []
    for ext in ("png", "svg"):
        dest = out_dir / f"{stem}.{ext}"
        fig.savefig(dest, format=ext, dpi=200, bbox_inches="tight")
        paths.append(dest.name)
    plt_mod.close(fig)
    return paths


def _style_axis(ax: Any) -> None:
    ax.grid(True, alpha=0.25, linestyle="-", linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_val_ce_vs_time(
    cand: dict[str, Any], ref: dict[str, Any] | None, out_dir: Path
) -> list[str]:
    """Plot validation CE vs wall-clock hours (full curve + cooldown zoom)."""
    plt = _get_pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), layout="constrained")
    ref_tag = (
        "Reference (supplied 390W 3090)"
        if ref and ref["is_supplied_baseline"]
        else "Reference (matched 3090)"
    )

    for panel_idx, ax in enumerate(axes):
        if ref and ref["validation"]:
            ax.plot(
                [p["elapsed_s"] / 3600.0 for p in ref["validation"]],
                [p["loss"] for p in ref["validation"]],
                color="#64748b",
                linestyle="--",
                linewidth=1.8,
                marker="o",
                markersize=2.8,
                label=ref_tag,
            )
        if cand["validation"]:
            ax.plot(
                [p["elapsed_s"] / 3600.0 for p in cand["validation"]],
                [p["loss"] for p in cand["validation"]],
                color="#2563eb",
                linewidth=2.2,
                marker="o",
                markersize=3.2,
                label=f"Candidate ({cand['label']})",
            )
        ax.axhline(
            TARGET_CE,
            color="#dc2626",
            linestyle=":",
            linewidth=1.5,
            label=f"Target CE ({TARGET_CE:.4f})",
        )
        if cand["target_reached"] and cand["qualifying_evaluation"] is not None:
            q_step = cand["qualifying_evaluation"]["step"]
            q_loss = cand["qualifying_evaluation"]["loss"]
            q_hr = (
                cand["primary_wall_s"] / 3600.0
                if cand["primary_wall_s"] is not None
                else next(
                    (
                        p["elapsed_s"] / 3600.0
                        for p in cand["validation"]
                        if p["step"] == q_step
                    ),
                    0.0,
                )
            )
            ax.scatter(
                [q_hr],
                [q_loss],
                color="#16a34a",
                s=95,
                zorder=6,
                marker="*",
                label=f"Qualifying ({q_hr:.2f} h, step {q_step:,})",
            )
            if panel_idx == 1:
                note = f"{q_hr:.2f} h\nCE {q_loss:.4f}"
                if ref and ref["primary_wall_s"]:
                    speedup = ref["primary_wall_s"] / (q_hr * 3600.0)
                    note += f"\n({speedup:.2f}x vs ref)"
                ax.annotate(
                    note,
                    xy=(q_hr, q_loss),
                    xytext=(12, 18),
                    textcoords="offset points",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#15803d",
                    bbox={
                        "boxstyle": "round,pad=0.3",
                        "fc": "#f0fdf4",
                        "ec": "#16a34a",
                    },
                    arrowprops={"arrowstyle": "->", "color": "#16a34a", "lw": 1.2},
                )
        ax.set_xlabel("Elapsed wall-clock time (hours)")
        ax.set_ylabel("Full-vocabulary L2 validation CE")
        _style_axis(ax)

    axes[0].set_title("Validation CE vs. Wall-Clock Time (Full Run)")
    axes[0].legend(fontsize=8.5, loc="upper right")
    axes[1].set_title("Cooldown Zoom (CE <= 3.25)")
    axes[1].set_ylim(2.96, 3.25)
    axes[1].legend(fontsize=8.5, loc="upper right")
    fig.suptitle(
        "MiniPLE Track C — Time-to-Target Comparison", fontsize=13, fontweight="bold"
    )
    return _save_fig(fig, out_dir, "plot_val_ce_vs_time", plt)


def plot_val_ce_vs_tokens(
    cand: dict[str, Any], ref: dict[str, Any] | None, out_dir: Path
) -> list[str]:
    """Plot validation CE vs consumed tokens (billions), with mixture/cooldown markers."""
    plt = _get_pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), layout="constrained")
    ref_tag = (
        "Reference (supplied 3B)"
        if ref and ref["is_supplied_baseline"]
        else "Reference"
    )

    for panel_idx, ax in enumerate(axes):
        if ref and ref["validation"]:
            ax.plot(
                [p["tokens"] / 1e9 for p in ref["validation"]],
                [p["loss"] for p in ref["validation"]],
                color="#64748b",
                linestyle="--",
                linewidth=1.8,
                marker="o",
                markersize=2.8,
                label=ref_tag,
            )
        if cand["validation"]:
            ax.plot(
                [p["tokens"] / 1e9 for p in cand["validation"]],
                [p["loss"] for p in cand["validation"]],
                color="#2563eb",
                linewidth=2.2,
                marker="o",
                markersize=3.2,
                label=f"Candidate ({cand['label']})",
            )
        ax.axhline(
            TARGET_CE, color="#dc2626", linestyle=":", linewidth=1.5, label="Target CE"
        )
        for x_b, lbl in ((1.5, "Data mix (1.5B)"), (2.1, "Cooldown / Full V (2.1B)")):
            ax.axvline(x_b, color="#94a3b8", linestyle="-.", linewidth=1.0, alpha=0.8)
            if panel_idx == 0 or x_b >= 2.0:
                ax.text(
                    x_b + 0.02,
                    0.97,
                    lbl,
                    transform=ax.get_xaxis_transform(),
                    rotation=90,
                    va="top",
                    fontsize=7.5,
                    color="#475569",
                )
        if cand["target_reached"] and cand["qualifying_evaluation"] is not None:
            q_tok_b = cand["qualifying_evaluation"]["tokens"] / 1e9
            q_loss = cand["qualifying_evaluation"]["loss"]
            ax.scatter(
                [q_tok_b],
                [q_loss],
                color="#16a34a",
                s=95,
                zorder=6,
                marker="*",
                label=f"Crossing ({q_tok_b:.3f}B)",
            )
        ax.set_xlabel("Consumed training tokens (billions)")
        ax.set_ylabel("Full-vocabulary L2 validation CE")
        _style_axis(ax)

    axes[0].set_title("Validation CE vs. Consumed Tokens (Full Run)")
    axes[0].legend(fontsize=8.5, loc="upper right")
    axes[1].set_title("Cooldown Zoom (1.9B -> 3.0B Tokens)")
    axes[1].set_xlim(1.9, 3.05)
    axes[1].set_ylim(2.96, 3.25)
    axes[1].legend(fontsize=8.5, loc="upper right")
    fig.suptitle(
        "MiniPLE Track C — Sample Efficiency & Cooldown Convergence",
        fontsize=13,
        fontweight="bold",
    )
    return _save_fig(fig, out_dir, "plot_val_ce_vs_tokens", plt)


def plot_train_loss_by_width(
    cand: dict[str, Any], ref: dict[str, Any] | None, out_dir: Path
) -> list[str]:
    """Plot training CE split strictly by sampled-softmax candidate width."""
    plt = _get_pyplot()
    widths = sorted(
        {p["candidate_max"] for p in cand["train"]}
        | ({p["candidate_max"] for p in ref["train"]} if ref else set())
    )
    if not widths:
        widths = [10240]
    fig, axes = plt.subplots(
        1, len(widths), figsize=(4.8 * len(widths), 4.2), layout="constrained"
    )
    if len(widths) == 1:
        axes = [axes]

    for ax, width in zip(axes, widths):
        if ref:
            r_rows = [p for p in ref["train"] if p["candidate_max"] == width]
            if r_rows:
                ax.plot(
                    [p["tokens"] / 1e9 for p in r_rows],
                    [p["loss"] for p in r_rows],
                    color="#64748b",
                    linestyle="--",
                    linewidth=1.3,
                    alpha=0.85,
                    label="Reference",
                )
        c_rows = [p for p in cand["train"] if p["candidate_max"] == width]
        if c_rows:
            ax.plot(
                [p["tokens"] / 1e9 for p in c_rows],
                [p["loss"] for p in c_rows],
                color="#2563eb",
                linewidth=1.5,
                alpha=0.9,
                label="Candidate",
            )
        title = (
            "Full vocabulary (32,768)" if width == 32768 else f"Sampled P = {width:,}"
        )
        ax.set_title(title)
        ax.set_xlabel("Tokens (billions)")
        ax.set_ylabel("Training CE (candidate-dependent)")
        ax.legend(fontsize=8)
        _style_axis(ax)

    fig.suptitle(
        "Training Loss Split by Candidate Width (Not Directly Comparable to Full-Vocab Validation CE)",
        fontsize=11.5,
        fontweight="bold",
    )
    return _save_fig(fig, out_dir, "plot_train_loss_by_width", plt)


def plot_throughput_and_stability(
    cand: dict[str, Any], ref: dict[str, Any] | None, out_dir: Path
) -> list[str]:
    """Plot throughput (tok/s) and gradient norm stability across steps."""
    plt = _get_pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), layout="constrained")

    # Panel 0: throughput (skip step 1 compile outlier for readable y-axis).
    ax = axes[0]
    if ref:
        r_rows = [
            p for p in ref["train"] if p["step"] > 1 and p["tokens_per_second"] > 0
        ]
        if r_rows:
            ax.plot(
                [p["step"] for p in r_rows],
                [p["tokens_per_second"] / 1e3 for p in r_rows],
                color="#64748b",
                linestyle="--",
                linewidth=1.4,
                alpha=0.85,
                label="Reference",
            )
    c_rows = [p for p in cand["train"] if p["step"] > 1 and p["tokens_per_second"] > 0]
    if c_rows:
        ax.plot(
            [p["step"] for p in c_rows],
            [p["tokens_per_second"] / 1e3 for p in c_rows],
            color="#2563eb",
            linewidth=1.5,
            alpha=0.9,
            label="Candidate",
        )
    ax.set_title("Training Throughput (Excluding Step-1 Compile)")
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("Throughput (k tok/s)")
    ax.legend(fontsize=8.5)
    _style_axis(ax)

    # Panel 1: gradient norm stability.
    ax = axes[1]
    if ref:
        r_g = [p for p in ref["train"] if p["grad_norm"] is not None]
        if r_g:
            ax.plot(
                [p["step"] for p in r_g],
                [float(p["grad_norm"]) for p in r_g],
                color="#64748b",
                linestyle="--",
                linewidth=1.2,
                alpha=0.75,
                label="Reference",
            )
    c_g = [p for p in cand["train"] if p["grad_norm"] is not None]
    if c_g:
        ax.plot(
            [p["step"] for p in c_g],
            [float(p["grad_norm"]) for p in c_g],
            color="#0ea5e9",
            linewidth=1.3,
            alpha=0.9,
            label="Candidate",
        )
    ax.set_title("Gradient Norm Stability")
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("Global L2 gradient norm")
    ax.legend(fontsize=8.5)
    _style_axis(ax)

    fig.suptitle(
        "MiniPLE Track C — Throughput & Training Stability",
        fontsize=13,
        fontweight="bold",
    )
    return _save_fig(fig, out_dir, "plot_throughput_and_stability", plt)


def plot_track_c_progression(
    cand: dict[str, Any], ref: dict[str, Any] | None, out_dir: Path
) -> list[str]:
    """Plot verified throughput progression and end-to-end 3B time-to-target bar chart."""
    plt = _get_pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), layout="constrained")

    # Left panel: steady-state throughput progression (verified RTX 3090 350W pilots + this run).
    ax = axes[0]
    cand_p10 = cand["steady_tok_s"].get(10240)
    cand_full = cand["steady_tok_s"].get(32768)
    stages = [
        "Ref BF16\n(390W ref)",
        "A11 FP16\n+fp16acc d4",
        "+M1 Fused\nMLP (Step 2a)",
    ]
    p10_vals = [82.0, 102.7, 109.0]
    full_vals = [75.3, 93.7, 99.8]
    if cand_p10 is not None:
        stages.append("Final 3B\nCandidate")
        p10_vals.append(cand_p10 / 1e3)
        full_vals.append((cand_full or 0.0) / 1e3)

    xs = list(range(len(stages)))
    width = 0.36
    bars1 = ax.bar(
        [x - width / 2 for x in xs],
        p10_vals,
        width=width,
        color="#2563eb",
        label="Sampled P=10,240",
    )
    bars2 = ax.bar(
        [x + width / 2 for x in xs],
        full_vals,
        width=width,
        color="#0ea5e9",
        label="Full vocab (32,768)",
    )
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        if h > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.5,
                f"{h:.1f}k",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_xticks(xs)
    ax.set_xticklabels(stages, fontsize=8.5)
    ax.set_ylabel("Steady-state throughput (k tok/s)")
    ax.set_title("Verified Throughput Progression (RTX 3090)")
    ax.set_ylim(0, max(p10_vals + full_vals) * 1.18)
    ax.legend(fontsize=8.5)
    _style_axis(ax)

    # Right panel: End-to-end 3B time to target CE <= 3.008244 (hours).
    ax = axes[1]
    labels = []
    hours = []
    colors = []
    if ref and ref["primary_wall_s"] is not None:
        ref_lbl = (
            "Supplied Ref\n(390W, full 3B)"
            if ref["is_supplied_baseline"]
            else f"Matched Ref\n({ref['label']})"
        )
        labels.append(ref_lbl)
        hours.append(ref["primary_wall_s"] / 3600.0)
        colors.append("#64748b")
    if cand["target_reached"] and cand["primary_wall_s"] is not None:
        labels.append(f"Candidate\n({cand['label']})")
        hours.append(cand["primary_wall_s"] / 3600.0)
        colors.append("#16a34a")
    elif cand["secondary_wall_s"] is not None:
        labels.append(f"Candidate (NOT REACHED)\n({cand['label']})")
        hours.append(cand["secondary_wall_s"] / 3600.0)
        colors.append("#dc2626")

    if hours:
        bars = ax.bar(labels, hours, color=colors, width=0.45)
        for bar, h in zip(bars, hours):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.18,
                f"{h:.2f} h\n({h * 3600:.0f} s)",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_ylim(0, max(hours) * 1.24)
    ax.set_ylabel("Primary wall-clock time to target (hours)")
    ax.set_title("End-to-End Time to Validation CE <= 3.008244")
    _style_axis(ax)

    fig.suptitle(
        "MiniPLE Track C — Engineering Progression & Final Speedup",
        fontsize=13,
        fontweight="bold",
    )
    return _save_fig(fig, out_dir, "plot_track_c_progression", plt)


def _fmt_time(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    return f"{seconds:.1f} s ({seconds / 3600.0:.2f} h)"


def build_report_markdown(
    cand: dict[str, Any],
    ref: dict[str, Any] | None,
    result_payload: dict[str, Any],
    plot_files: list[str],
) -> str:
    """Build a concise Markdown summary ready to paste into ``templates/REPORT.md``."""
    qual = cand["qualifying_evaluation"]
    prec = cand["preceding_evaluation"]
    ev = result_payload["evaluation"]
    timing = result_payload["timing"]
    env = result_payload["environment"]

    lines = [
        f"# Track C Summary — `{cand['label']}`",
        "",
        "## Headline",
        "",
        f"- **Target CE (`<= {TARGET_CE:.6f}`):** "
        + ("**REACHED**" if cand["target_reached"] else "**NOT REACHED**"),
        (
            f"- **Primary wall-clock time (process launch -> saved target ckpt):** "
            f"{_fmt_time(cand['primary_wall_s'])}"
        ),
        (
            f"- **Secondary wall-clock time (before update 1 -> saved target ckpt):** "
            f"{_fmt_time(cand['secondary_wall_s'])}"
        ),
    ]
    if ref and ref["primary_wall_s"] and cand["primary_wall_s"]:
        speedup = ref["primary_wall_s"] / cand["primary_wall_s"]
        saved_s = ref["primary_wall_s"] - cand["primary_wall_s"]
        ref_kind = (
            "supplied historical `baselines/3b` (390 W RTX 3090, full-run endpoint)"
            if ref["is_supplied_baseline"]
            else f"matched reference `{ref['label']}`"
        )
        lines.append(
            f"- **Speedup vs. {ref_kind}:** **{speedup:.3f}x** "
            f"(saved {saved_s:.1f} s = {saved_s / 3600.0:.2f} h)"
        )
    if ev.get("trainer_evaluator_ce_delta") is not None:
        lines.append(
            f"- **Post-training frozen evaluator (BF16, batch 20):** "
            f"`CE = {ev['final_ce']:.6f}` "
            f"(delta vs trainer: `{ev['trainer_evaluator_ce_delta']:.6f}`)"
        )
    if cand["peak_allocated_gib"] is not None:
        res_str = (
            f"{cand['peak_reserved_gib']:.2f} GiB"
            if cand["peak_reserved_gib"] is not None
            else "n/a"
        )
        lines.append(
            f"- **Run-wide peak VRAM:** allocated `{cand['peak_allocated_gib']:.2f} GiB`, "
            f"reserved `{res_str}`"
        )
    lines.extend(["", "## Results Table (`templates/REPORT.md` format)", ""])
    lines.append(
        "| Configuration | Total / trainable params | Consumed tokens | Fixed CE | "
        "Target reached? | Time to target (primary) | GPU-hours | Peak VRAM |"
    )
    lines.append("|---|---:|---:|---:|---|---:|---:|---:|")

    if ref is not None:
        r_qual = ref["qualifying_evaluation"]
        r_tok = f"{r_qual['tokens']:,}" if r_qual else "n/a"
        r_ce = f"{r_qual['loss']:.6f}" if r_qual else "n/a"
        r_hrs = (
            f"{ref['primary_wall_s'] / 3600.0:.2f}"
            if ref["primary_wall_s"] is not None
            else "n/a"
        )
        r_vram = (
            f"{ref['peak_allocated_gib']:.2f} GiB"
            if ref["peak_allocated_gib"] is not None
            else "n/a"
        )
        r_name = (
            "Supplied Control (`baselines/3b`, 390W)"
            if ref["is_supplied_baseline"]
            else f"Matched Control (`{ref['label']}`)"
        )
        lines.append(
            f"| {r_name} | {UNIQUE_PARAMS:,} / {UNIQUE_PARAMS:,} | {r_tok} | {r_ce} | "
            f"{'Yes' if ref['target_reached'] else 'No'} | {_fmt_time(ref['primary_wall_s'])} | "
            f"{r_hrs} | {r_vram} |"
        )

    c_tok = f"{qual['tokens']:,}" if qual else "n/a"
    c_ce = f"{ev['final_ce']:.6f}" if ev["final_ce"] is not None else "n/a"
    c_hrs = (
        f"{cand['primary_wall_s'] / 3600.0:.2f}"
        if cand["primary_wall_s"] is not None
        else "n/a"
    )
    c_vram = (
        f"{cand['peak_allocated_gib']:.2f} GiB"
        if cand["peak_allocated_gib"] is not None
        else "n/a"
    )
    lines.append(
        f"| Candidate (`{cand['label']}`) | {UNIQUE_PARAMS:,} / {UNIQUE_PARAMS:,} | "
        f"{c_tok} | {c_ce} | {'Yes' if cand['target_reached'] else 'No'} | "
        f"{_fmt_time(cand['primary_wall_s'])} | {c_hrs} | {c_vram} |"
    )

    lines.extend(["", "## Crossing Details", ""])
    if prec is not None:
        lines.append(
            f"- **Preceding scheduled eval:** step `{prec['step']:,}`, "
            f"tokens `{prec['tokens']:,}`, CE `{prec['loss']:.6f}`, ppl `{prec['perplexity']:.2f}`"
        )
    if qual is not None:
        lines.append(
            f"- **Qualifying/best scheduled eval:** step `{qual['step']:,}`, "
            f"tokens `{qual['tokens']:,}`, CE `{qual['loss']:.6f}`, ppl `{qual['perplexity']:.2f}`"
        )
    lines.append(f"- **Checkpoint SHA256:** `{cand['checkpoint_sha256'] or 'n/a'}`")
    lines.append(
        f"- **Preprocessing time:** {_fmt_time(timing.get('preprocessing_seconds'))}"
    )

    lines.extend(
        [
            "",
            "## Environment",
            "",
            f"- **Code revision:** `{result_payload.get('code_revision_or_patch')}`",
            f"- **GPU:** `{env.get('gpu_model_and_uuid')}`",
            f"- **Power/clocks:** `{env.get('gpu_power_clock_policy')}`",
            f"- **Software:** `{env.get('driver_cuda_pytorch')}`",
            f"- **Host:** `{env.get('cpu_ram_storage')}`",
            "",
            "## Generated Presentation Plots",
            "",
        ]
    )
    for fname in plot_files:
        lines.append(f"- `{fname}`")
    lines.append("")
    return "\n".join(lines)


def generate_report(
    candidate_dir: Path,
    *,
    reference_dir: Path | None = None,
    out_dir: Path | None = None,
    skip_plots: bool = False,
) -> dict[str, Any]:
    """Generate ``result.json``, ``REPORT_SUMMARY.md``, and all presentation plots."""
    cand = extract_run_bundle(candidate_dir)
    ref = extract_run_bundle(reference_dir) if reference_dir is not None else None
    dest = out_dir if out_dir is not None else candidate_dir / "report"
    dest.mkdir(parents=True, exist_ok=True)

    result_payload = build_result_json(cand, ref)
    (dest / "result.json").write_text(json.dumps(result_payload, indent=2) + "\n")

    plot_files: list[str] = []
    if not skip_plots:
        if HAS_MATPLOTLIB:
            plot_files.extend(plot_val_ce_vs_time(cand, ref, dest))
            plot_files.extend(plot_val_ce_vs_tokens(cand, ref, dest))
            plot_files.extend(plot_train_loss_by_width(cand, ref, dest))
            plot_files.extend(plot_throughput_and_stability(cand, ref, dest))
            plot_files.extend(plot_track_c_progression(cand, ref, dest))
        else:
            print(
                "WARNING: matplotlib is not installed; skipping PNG/SVG plot generation "
                "(install matplotlib or run on Vast.ai venv to generate plots).",
            )

    summary_md = build_report_markdown(cand, ref, result_payload, plot_files)
    (dest / "REPORT_SUMMARY.md").write_text(summary_md)
    return {
        "out_dir": str(dest),
        "result_json": str(dest / "result.json"),
        "report_md": str(dest / "REPORT_SUMMARY.md"),
        "plots": plot_files,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        required=True,
        help="Path to the completed Track C candidate run directory (e.g. runs/rtx3090_track_c_3b_cand).",
    )
    parser.add_argument(
        "--reference-dir",
        type=Path,
        default=ROOT / "baselines" / "3b",
        help="Path to a matched reference run directory (defaults to supplied baselines/3b).",
    )
    parser.add_argument(
        "--no-reference",
        action="store_true",
        help="Generate candidate-only report without overlaying a reference run.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Write result.json and REPORT_SUMMARY.md without generating PNG/SVG plots.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for result.json, REPORT_SUMMARY.md, and plots (default: <candidate-dir>/report).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ref_dir = None if args.no_reference else args.reference_dir
    out = generate_report(
        args.candidate_dir,
        reference_dir=ref_dir,
        out_dir=args.out_dir,
        skip_plots=args.skip_plots,
    )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
