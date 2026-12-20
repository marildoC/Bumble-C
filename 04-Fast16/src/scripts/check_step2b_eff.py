"""Report for Step 2b/2c efficiency suites (multi-horizon, LR bracketing, stability).

Every arm trains on the real corpus (ultrafineweb_3b, reference data order) to a
given horizon (e.g. 1,500 updates with mini cooldown 1,000 -> 1,500, or a long
horizon such as 4,000 updates with cooldown 3,000 -> 4,000) and validates every
250 updates on the frozen protocol. Controls run first and last (or once at a
long horizon, falling back to ``TAU_FLOOR`` = 4e-3 from row 81).

Per arm:
- validation CE vs tokens: CE at ``final_step`` minus the control mean, and the
  same for the mean train loss of the last 100 updates;
- validation CE vs wall-clock: ``delta_val + K x 100 x (s_arm / s_control - 1)``,
  where ``K`` is an explicit **assumption** (default 1.5e-3 CE per 1% of updates:
  Chinchilla-type data exponent ~0.28 x ~0.5 nats reducible loss; ~0 effect when
  ``s_arm / s_control ~ 1`` as in pure LR arms);
- stability & health: GradScaler skips, non-finite train/val losses, post-warmup
  grad-norm spikes, and parameter count inside the Track C band;
- LR bracketing: flags whether the best healthy LR sits strictly inside the
  tested grid or at an upper/lower grid edge.

Pre-registered decision (ledger row 84), with ``tau = max(TAU_FLOOR,
2 x |control_1 - control_2|)`` (or ``TAU_FLOOR`` with one control):
- PROMOTE: healthy and wall-clock-adjusted delta <= -tau;
- PER-TOKEN ONLY: healthy, delta_val <= -tau only;
- NO GAIN: healthy, neither;
- REJECT: unhealthy or outside the parameter band.

A screening result is not a Track C result.

Usage:
  python scripts/check_step2b_eff.py --suite-dir runs/rtx3090_step2b_eff \\
      --md-out runs/rtx3090_step2b_eff/STEP2B_REPORT.md \\
      --json-out runs/rtx3090_step2b_eff/step2b_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_a11_pilot
import check_step2a_speed

from arch_options import PARAMETER_BAND

CONTROLS = ("k_ctl_1", "k_ctl_2")
FINAL_STEP = 1500
TAU_FLOOR = 4e-3
DEFAULT_CE_PER_PERCENT = 1.5e-3
CE_PER_PERCENT_ASSUMPTION = (
    "assumption (Chinchilla-type data exponent ~0.28 x ~0.5 nats reducible loss; "
    "negligible when time_ratio ~ 1)"
)
LAST_TRAIN_STEPS = 100
WARMUP_GRAD_STEP = 100
GRAD_NORM_SPIKE_LIMIT = 5.0
PARAMETERS = re.compile(r"^trainable parameters: ([\d,]+)", re.MULTILINE)


def parameter_count(train_log: Path) -> int | None:
    if not train_log.is_file():
        return None
    match = PARAMETERS.search(train_log.read_text(errors="replace"))
    return int(match.group(1).replace(",", "")) if match else None


def grad_norm_stats(
    metrics_path: Path,
    *,
    warmup_step: int = WARMUP_GRAD_STEP,
    spike_limit: float = GRAD_NORM_SPIKE_LIMIT,
) -> dict:
    """Summarize post-warmup gradient norms for stability monitoring."""
    rows = check_a11_pilot.load_jsonl(metrics_path)
    post: list[float] = []
    all_finite: list[float] = []
    for row in rows:
        if row.get("event") != "train":
            continue
        gn = row.get("grad_norm")
        if not isinstance(gn, (int, float)) or not math.isfinite(gn):
            continue
        val = float(gn)
        all_finite.append(val)
        step = row.get("step", 0)
        if isinstance(step, int) and step > warmup_step:
            post.append(val)
    return {
        "median": statistics.median(post) if post else None,
        "max_post_warmup": max(post) if post else None,
        "max_all": max(all_finite) if all_finite else None,
        "last": all_finite[-1] if all_finite else None,
        "spikes": sum(1 for v in post if v > spike_limit),
    }


def start_lrs(metrics_path: Path) -> dict[str, float | None]:
    """Read configured AdamW ``lr`` and ``muon_lr`` from the metrics start event."""
    for row in check_a11_pilot.load_jsonl(metrics_path):
        if row.get("event") == "start":
            args = row.get("args", {})
            lr = args.get("lr")
            muon_lr = args.get("muon_lr")
            return {
                "lr": float(lr) if isinstance(lr, (int, float)) else None,
                "muon_lr": (
                    float(muon_lr) if isinstance(muon_lr, (int, float)) else None
                ),
            }
    return {"lr": None, "muon_lr": None}


def arm_record(
    step_dir: Path,
    *,
    final_step: int | None = FINAL_STEP,
    spike_limit: float = GRAD_NORM_SPIKE_LIMIT,
) -> dict:
    metrics = step_dir / "metrics.jsonl"
    health = check_a11_pilot.extract_step_metrics(metrics)
    if not health["present"]:
        return {"present": False}
    all_validations = health["validations"]
    validations = {
        s: v["loss"] for s, v in all_validations.items() if v["loss"] is not None
    }
    nonfinite_val = sum(1 for v in all_validations.values() if v["loss"] is None)
    effective_final = (
        final_step
        if final_step is not None
        else (max(validations) if validations else None)
    )
    losses = check_step2a_speed.train_losses(metrics)
    last = (
        [
            v
            for s, v in losses.items()
            if effective_final - LAST_TRAIN_STEPS < s <= effective_final
        ]
        if effective_final is not None
        else []
    )
    phases = check_step2a_speed.phase_seconds(metrics)
    gn = grad_norm_stats(metrics, spike_limit=spike_limit)
    lrs = start_lrs(metrics)
    return {
        "present": True,
        "final_step": effective_final,
        "parameters": parameter_count(step_dir / "train.log"),
        "validation": validations,
        "final_validation": (
            validations.get(effective_final) if effective_final is not None else None
        ),
        "last_train_loss": statistics.mean(last) if last else None,
        "s_per_update": phases.get(10_240),
        "wall": check_step2a_speed.train_wall_seconds(metrics),
        "skipped": health["skipped_steps"],
        "nonfinite": health["nonfinite_losses"],
        "nonfinite_val": nonfinite_val,
        "grad_norm": gn,
        "lr": lrs["lr"],
        "muon_lr": lrs["muon_lr"],
    }


def arm_names(
    suite_dir: Path,
    *,
    prefix: str = "k_",
    controls: tuple[str, ...] = CONTROLS,
) -> list[str]:
    return sorted(
        p.name
        for p in suite_dir.glob(f"{prefix}*")
        if p.is_dir() and p.name not in controls
    )


def is_arm_healthy(
    arm: dict, *, grad_norm_limit: float = GRAD_NORM_SPIKE_LIMIT
) -> tuple[bool, list[str]]:
    """Check health criteria and return ``(healthy, reasons)``."""
    reasons: list[str] = []
    if not arm.get("present"):
        return False, ["missing"]
    if arm.get("final_validation") is None:
        reasons.append("missing_final_validation")
    if arm.get("skipped", 0) != 0:
        reasons.append(f"skipped={arm['skipped']}")
    if arm.get("nonfinite", 0) != 0:
        reasons.append(f"nonfinite_train={arm['nonfinite']}")
    if arm.get("nonfinite_val", 0) != 0:
        reasons.append(f"nonfinite_val={arm['nonfinite_val']}")
    params = arm.get("parameters")
    in_band = params is not None and PARAMETER_BAND[0] <= params <= PARAMETER_BAND[1]
    if not in_band:
        reasons.append(f"parameters_out_of_band={params}")
    gn_max = (arm.get("grad_norm") or {}).get("max_post_warmup")
    if gn_max is not None and gn_max > grad_norm_limit:
        reasons.append(f"grad_norm_spike={gn_max:.2f}>{grad_norm_limit:.2f}")
    return len(reasons) == 0, reasons


def decide(delta_time: float, delta_token: float, tau: float, healthy: bool) -> str:
    if not healthy:
        return "REJECT"
    if delta_time <= -tau:
        return "PROMOTE"
    if delta_token <= -tau:
        return "PER-TOKEN ONLY"
    return "NO GAIN"


def check_lr_bracketing(points: list[dict]) -> dict:
    """Check whether the best healthy LR sits inside the grid or at a boundary.

    Each item in ``points`` has keys ``name``, ``lr`` (float), ``val_ce``
    (float or None), and ``healthy`` (bool). An unhealthy (diverged) point above
    the best healthy LR still bounds the optimum from above.
    """
    ordered = sorted(points, key=lambda p: float(p["lr"]))
    distinct_lrs = sorted({float(p["lr"]) for p in ordered})
    healthy_pts = [
        p
        for p in ordered
        if p.get("healthy")
        and isinstance(p.get("val_ce"), (int, float))
        and math.isfinite(p["val_ce"])
    ]
    if len(distinct_lrs) < 2 or not healthy_pts:
        return {
            "status": "INSUFFICIENT",
            "at_edge": True,
            "best_name": healthy_pts[0]["name"] if healthy_pts else None,
            "best_lr": float(healthy_pts[0]["lr"]) if healthy_pts else None,
            "best_val_ce": float(healthy_pts[0]["val_ce"]) if healthy_pts else None,
            "min_tested_lr": distinct_lrs[0] if distinct_lrs else None,
            "max_tested_lr": distinct_lrs[-1] if distinct_lrs else None,
            "upper_bound_by_instability": False,
            "note": "fewer than 2 tested LRs or no healthy point",
            "points": ordered,
        }
    best = min(healthy_pts, key=lambda p: float(p["val_ce"]))
    best_lr = float(best["lr"])
    lower = [p for p in ordered if float(p["lr"]) < best_lr]
    higher = [p for p in ordered if float(p["lr"]) > best_lr]
    upper_by_instability = bool(higher) and all(not p.get("healthy") for p in higher)
    if lower and higher:
        status = "BRACKETED"
        at_edge = False
        note = (
            f"optimum at {best_lr:g} ({best['name']}) is bracketed from above by "
            "instability"
            if upper_by_instability
            else f"optimum at {best_lr:g} ({best['name']}) is strictly interior "
            f"within [{distinct_lrs[0]:g}, {distinct_lrs[-1]:g}]"
        )
    elif not higher:
        status = "AT_UPPER_EDGE"
        at_edge = True
        note = (
            f"WARNING: optimum at {best_lr:g} ({best['name']}) is at the UPPER edge "
            f"of the grid [{distinct_lrs[0]:g}, {distinct_lrs[-1]:g}]; higher LRs "
            "were not tested"
        )
    else:
        status = "AT_LOWER_EDGE"
        at_edge = True
        note = (
            f"optimum at {best_lr:g} ({best['name']}) is at the LOWER edge of the "
            f"grid [{distinct_lrs[0]:g}, {distinct_lrs[-1]:g}]; higher LRs did not help"
        )
    return {
        "status": status,
        "at_edge": at_edge,
        "best_name": best["name"],
        "best_lr": best_lr,
        "best_val_ce": float(best["val_ce"]),
        "min_tested_lr": distinct_lrs[0],
        "max_tested_lr": distinct_lrs[-1],
        "upper_bound_by_instability": upper_by_instability,
        "note": note,
        "points": ordered,
    }


def build_summary(
    suite_dir: Path,
    ce_per_percent: float = DEFAULT_CE_PER_PERCENT,
    *,
    final_step: int = FINAL_STEP,
    controls: tuple[str, ...] = CONTROLS,
    arm_prefix: str = "k_",
    lr_grids: dict[str, list[dict]] | None = None,
    grad_norm_limit: float = GRAD_NORM_SPIKE_LIMIT,
) -> dict:
    ctrl_records = [
        arm_record(suite_dir / name, final_step=final_step, spike_limit=grad_norm_limit)
        for name in controls
    ]
    summary: dict = {
        "suite_dir": str(suite_dir),
        "final_step": final_step,
        "ce_per_percent": ce_per_percent,
        "ce_per_percent_assumption": CE_PER_PERCENT_ASSUMPTION,
    }
    ready = bool(ctrl_records) and all(
        c["present"] and c["final_validation"] is not None and c["s_per_update"]
        for c in ctrl_records
    )
    if not ready:
        summary["present"] = False
        return summary
    final = [c["final_validation"] for c in ctrl_records]
    single_control = len(final) == 1
    noise = None if single_control else abs(final[0] - final[1])
    tau = TAU_FLOOR if noise is None else max(TAU_FLOOR, 2 * noise)
    ctl_final = statistics.mean(final)
    train_vals = [
        c["last_train_loss"] for c in ctrl_records if c["last_train_loss"] is not None
    ]
    ctl_train = statistics.mean(train_vals) if train_vals else None
    ctl_speed = statistics.mean(c["s_per_update"] for c in ctrl_records)
    summary.update(
        present=True,
        control={
            "names": list(controls),
            "single_control": single_control,
            "final_validation": final,
            "mean_validation": ctl_final,
            "last_train_loss": [c["last_train_loss"] for c in ctrl_records],
            "s_per_update": [c["s_per_update"] for c in ctrl_records],
            "noise": noise,
            "tau": tau,
            "tau_note": (
                f"single control: floor {TAU_FLOOR:.1e} (row 81 BF16 noise)"
                if single_control
                else f"max({TAU_FLOOR:.1e}, 2 x |ctl_1 - ctl_2|)"
            ),
        },
        arms={},
    )
    for name in arm_names(suite_dir, prefix=arm_prefix, controls=controls):
        arm = arm_record(
            suite_dir / name, final_step=final_step, spike_limit=grad_norm_limit
        )
        if not arm["present"] or arm["final_validation"] is None:
            healthy, reasons = is_arm_healthy(arm, grad_norm_limit=grad_norm_limit)
            summary["arms"][name] = {
                **arm,
                "present": arm["present"],
                "healthy": healthy,
                "health_reasons": reasons,
                "decision": (
                    "REJECT"
                    if arm["present"]
                    and (
                        arm["skipped"] > 0
                        or arm["nonfinite"] > 0
                        or arm["nonfinite_val"] > 0
                    )
                    else "NOT RESOLVED"
                ),
            }
            continue
        delta_token = arm["final_validation"] - ctl_final
        ratio = arm["s_per_update"] / ctl_speed if arm["s_per_update"] else None
        delta_time = delta_token + ce_per_percent * 100 * (ratio - 1) if ratio else None
        params = arm["parameters"]
        in_band = (
            params is not None and PARAMETER_BAND[0] <= params <= PARAMETER_BAND[1]
        )
        healthy, reasons = is_arm_healthy(arm, grad_norm_limit=grad_norm_limit)
        summary["arms"][name] = {
            **arm,
            "delta_validation": delta_token,
            "delta_train_loss": (
                arm["last_train_loss"] - ctl_train
                if arm["last_train_loss"] is not None and ctl_train is not None
                else None
            ),
            "time_ratio": ratio,
            "delta_wall_clock_adjusted": delta_time,
            "parameters_in_band": in_band,
            "healthy": healthy,
            "health_reasons": reasons,
            "decision": (
                decide(delta_time, delta_token, tau, healthy)
                if delta_time is not None
                else "NOT RESOLVED"
            ),
        }
    if lr_grids:
        summary["lr_bracketing"] = {
            axis: check_lr_bracketing(pts) for axis, pts in lr_grids.items()
        }
    return summary


def _fmt(value, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def render(summary: dict) -> str:
    step = summary.get("final_step", FINAL_STEP)
    lines = [f"# Step 2b screening report: `{Path(summary['suite_dir']).name}`", ""]
    if not summary.get("present"):
        return "\n".join(lines + ["Control arms missing: nothing to compare.", ""])
    control = summary["control"]
    noise_str = (
        "n/a (single control)"
        if control["noise"] is None
        else f"{control['noise']:.2e}"
    )
    lines += [
        (
            f"- control val CE @ {step}: {control['final_validation']} "
            f"(noise {noise_str}, tau {control['tau']:.2e})"
        ),
        f"- control s/update (P=10,240): {control['s_per_update']}",
        (
            f"- wall-clock adjustment K = {summary['ce_per_percent']:.1e} CE per 1% "
            f"of updates (◇ {summary.get('ce_per_percent_assumption', CE_PER_PERCENT_ASSUMPTION)})"
        ),
        "",
        (
            f"| arm | params | val CE @{step} | Δ val | Δ train (last 100) | time ratio "
            "| Δ wall-clock adj. | skips | max grad | decision |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    ranked = sorted(
        summary["arms"].items(),
        key=lambda item: (
            item[1].get("delta_wall_clock_adjusted")
            if item[1].get("delta_wall_clock_adjusted") is not None
            else 1e9
        ),
    )
    for name, arm in ranked:
        if not arm.get("present", True) or "delta_validation" not in arm:
            lines.append(f"| {name} | | | | | | | | | {arm['decision']} |")
            continue
        gn_max = (arm.get("grad_norm") or {}).get("max_post_warmup")
        lines.append(
            f"| {name} | {_fmt(arm['parameters'], ',')} | "
            f"{arm['final_validation']:.5f} | {arm['delta_validation']:+.2e} | "
            f"{_fmt(arm['delta_train_loss'], '+.2e')} | {_fmt(arm['time_ratio'], '.4f')} "
            f"| {_fmt(arm['delta_wall_clock_adjusted'], '+.2e')} "
            f"| {arm['skipped']} | {_fmt(gn_max, '.2f')} | {arm['decision']} |"
        )
    bracketing = summary.get("lr_bracketing")
    if bracketing:
        lines += ["", "## LR bracketing", ""]
        for axis, info in bracketing.items():
            lines.append(f"- **{axis}** (`{info['status']}`): {info['note']}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite-dir", type=Path, required=True)
    parser.add_argument("--md-out", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--ce-per-percent", type=float, default=DEFAULT_CE_PER_PERCENT)
    parser.add_argument("--final-step", type=int, default=FINAL_STEP)
    parser.add_argument("--controls", default=",".join(CONTROLS))
    parser.add_argument("--arm-prefix", default="k_")
    args = parser.parse_args(argv)
    controls = tuple(c.strip() for c in args.controls.split(",") if c.strip())
    summary = build_summary(
        args.suite_dir,
        args.ce_per_percent,
        final_step=args.final_step,
        controls=controls,
        arm_prefix=args.arm_prefix,
    )
    markdown = render(summary)
    args.md_out.write_text(markdown)
    args.json_out.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(markdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
