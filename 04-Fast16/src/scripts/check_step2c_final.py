"""Report and pre-registered 3B schedule decision for rtx3090_step2c_final.

This module implements both:
1. The pre-registered short-horizon LR selector (used by ``select_and_run_long_lr.py``
   before launching the 4,000-update confirmation arm ``l_cand``), and
2. The full final report and 3B schedule decision rule (run at the end of
   ``experiments/suites/rtx3090_step2c_final.json``).

Short horizon (1,500 updates, mini cooldown 1,000 -> 1,500, pure L2):
- Controls ``s_ctl_1`` and ``s_ctl_2`` (first and last, Step 2a stack with
  reference LRs 8e-4 / 6e-4) set ``tau_short = max(4e-3, 2 * |s_ctl_1 - s_ctl_2|)``.
- Bracketing arms: Muon x3 (2.4e-3), Muon x4 (3.2e-3), AdamW x1.5 (9e-4) and
  AdamW x2 (1.2e-3) on top of Muon x2 (1.6e-3).
- Row 84 verified Muon x2 (1.6e-3, AdamW 6e-4) at ``delta_val = -0.060542``
  (control mean ``3.640687``, 0 skips, 0 non-finite). A new short-bracket arm
  replaces it for the long-horizon confirmation only if it is healthy and beats
  ``-0.060542 - tau_short`` against this suite's control mean.

Long horizon (4,000 updates, cooldown 3,000 -> 4,000 = 25%, strictly before the
9,155 mixture boundary):
- ``l_ctl`` (reference LRs) vs ``l_cand`` (selected LR).
- Let ``gain_4k = val_ctl(4000) - val_cand(4000)`` (positive = candidate better).
- Confirmation gate: healthy and ``gain_4k >= min_confirm``, where
  ``min_confirm = max(8e-3, 2 * tau_short)``.
- Pre-registered 3B schedule rule (decay start fixed at 12,817; all shortened
  ends are multiples of 250 in [16,000, 17,500]):
  * If not confirmed: ``KEEP_REF_LR`` + reference schedule (18,310) + ``STOP_ON_TARGET``.
  * If confirmed (``ADOPT_LR``): compute a conservative spendable 3B CE budget
    (◇ estimate) ``budget = retention * gain_4k - noise_margin`` where:
    - ``retention = min(0.50, max(0.25, gain_4k / gain_1500))`` (0.50 if
      ``gain_1500`` is unavailable or gain held >= 50% from 1,500 to 4,000;
      tightened down to 0.25 if the lead shrank faster),
    - ``noise_margin = max(8e-3, 2 * tau_short)`` (2x row-81 BF16 noise floor).
    Compare ``budget`` against the verified reference uncooled gap above target
    ``G(E) = ref_val_ce(E) - 3.0082439556717873`` from ``baselines/3b/metrics.jsonl``
    (◇ conservative upper bound on the CE cost of ending cooldown at ``E``
    instead of 18,310, since reaching LR=0 at ``E`` recovers part of the drop).
    Pick the smallest ``E in [16000, 16250, ..., 17500]`` with ``G(E) <= budget``;
    if none qualifies, keep ``REFERENCE_SCHEDULE`` (18,310) + ``STOP_ON_TARGET``.

Usage:
  python scripts/check_step2c_final.py --suite-dir runs/rtx3090_step2c_final \\
      --md-out runs/rtx3090_step2c_final/STEP2C_FINAL_REPORT.md \\
      --json-out runs/rtx3090_step2c_final/step2c_final_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import check_a11_pilot
import check_step2a_speed
import check_step2b_eff

from timing import TRACK_C_TARGET_CE

SHORT_CONTROLS = ("s_ctl_1", "s_ctl_2")
SHORT_FINAL_STEP = 1500
LONG_CONTROL = "l_ctl"
LONG_CANDIDATE = "l_cand"
LONG_FINAL_STEP = 4000

REF_MUON_LR = 8e-4
REF_ADAMW_LR = 6e-4
DEFAULT_CANDIDATE_MUON_LR = 1.6e-3
DEFAULT_CANDIDATE_ADAMW_LR = 6e-4

# Verified row-84 anchors (runs/rtx3090_step2b_eff/step2b_summary.json, 420 W 3090).
ROW84_CONTROL_MEAN = 3.6406872533261776
ROW84_MU12_DELTA = -0.04331574961543083
ROW84_MU16_DELTA = -0.06054246053099632

# Pre-registered short-bracket candidate specs: arm name -> (muon_lr, adamw_lr, axis).
SHORT_ARM_SPECS: dict[str, dict] = {
    "s_mu24": {"muon_lr": 2.4e-3, "adamw_lr": 6e-4, "axis": "muon"},
    "s_mu32": {"muon_lr": 3.2e-3, "adamw_lr": 6e-4, "axis": "muon"},
    "s_mu16_aw9": {"muon_lr": 1.6e-3, "adamw_lr": 9e-4, "axis": "adamw_at_mu16"},
    "s_mu16_aw12": {"muon_lr": 1.6e-3, "adamw_lr": 1.2e-3, "axis": "adamw_at_mu16"},
}

# Pre-registered long-horizon & 3B schedule rule constants.
CONFIRM_GAIN_FLOOR = 8e-3
NOISE_MARGIN_FLOOR = 8e-3
BASE_RETENTION = 0.50
MIN_RETENTION = 0.25
CANDIDATE_DECAY_ENDS = (16_000, 16_250, 16_500, 16_750, 17_000, 17_250, 17_500)
REF_DECAY_START_STEP = 12_817
REF_TOTAL_STEPS = 18_310
REF_METRICS_PATH = ROOT / "baselines" / "3b" / "metrics.jsonl"

# Verified fallback table from baselines/3b/metrics.jsonl (CE(E) - TRACK_C_TARGET_CE).
VERIFIED_REF_COOLDOWN_GAPS: dict[int, float] = {
    16_000: 3.0711246579885483 - TRACK_C_TARGET_CE,
    16_250: 3.062726467847824 - TRACK_C_TARGET_CE,
    16_500: 3.0545435547828674 - TRACK_C_TARGET_CE,
    16_750: 3.047156512737274 - TRACK_C_TARGET_CE,
    17_000: 3.0381856560707092 - TRACK_C_TARGET_CE,
    17_250: 3.0316379070281982 - TRACK_C_TARGET_CE,
    17_500: 3.0247126817703247 - TRACK_C_TARGET_CE,
    17_750: 3.018436908721924 - TRACK_C_TARGET_CE,
    18_000: 3.012851655483246 - TRACK_C_TARGET_CE,
}


def reference_cooldown_gaps(
    metrics_path: Path = REF_METRICS_PATH,
    *,
    steps: tuple[int, ...] = CANDIDATE_DECAY_ENDS,
) -> dict[int, float]:
    """Read verified ``CE(step) - TRACK_C_TARGET_CE`` from the 3B reference log."""
    if not metrics_path.is_file():
        return {s: VERIFIED_REF_COOLDOWN_GAPS[s] for s in steps}
    vals: dict[int, float] = {}
    for row in check_a11_pilot.load_jsonl(metrics_path):
        if row.get("event") == "validation":
            step = row.get("step")
            loss = row.get("loss")
            if isinstance(step, int) and isinstance(loss, (int, float)):
                vals[step] = float(loss) - TRACK_C_TARGET_CE
    return {s: vals[s] if s in vals else VERIFIED_REF_COOLDOWN_GAPS[s] for s in steps}


def _resolve_arm_dir(suite_dir: Path, name: str) -> Path:
    """Support either ``suite_dir/<name>`` or ``suite_dir/<name>/run`` (script step)."""
    direct = suite_dir / name
    nested = direct / "run"
    if (nested / "metrics.jsonl").is_file():
        return nested
    return direct


def select_best_short_lr(
    short_summary: dict,
    *,
    arm_specs: dict[str, dict] = SHORT_ARM_SPECS,
    anchor_delta: float = ROW84_MU16_DELTA,
    default_muon_lr: float = DEFAULT_CANDIDATE_MUON_LR,
    default_adamw_lr: float = DEFAULT_CANDIDATE_ADAMW_LR,
) -> dict:
    """Pick the LR for the 4,000-update confirmation arm from the 1,500-update bracket.

    Default is the row-84 verified Muon x2 (1.6e-3, AdamW 6e-4, delta -0.06054).
    A short-bracket arm replaces it only if it is healthy and beats
    ``anchor_delta - tau_short`` against this suite's control mean.
    """
    if not short_summary.get("present"):
        return {
            "source": "fallback_controls_missing",
            "selected_arm": "row84_k_mu16",
            "muon_lr": default_muon_lr,
            "adamw_lr": default_adamw_lr,
            "short_delta": anchor_delta,
            "tau_short": check_step2b_eff.TAU_FLOOR,
            "threshold_to_beat_anchor": anchor_delta - check_step2b_eff.TAU_FLOOR,
            "reason": (
                "short-bracket controls missing; falling back to verified row-84 "
                "Muon x2 (1.6e-3, AdamW 6e-4)"
            ),
            "candidates": [],
        }
    tau = float(short_summary["control"]["tau"])
    threshold = anchor_delta - tau
    arms = short_summary.get("arms", {})
    candidates = []
    beating = []
    for name, spec in arm_specs.items():
        arm = arms.get(name)
        if not arm or not arm.get("present") or "delta_validation" not in arm:
            candidates.append(
                {
                    "name": name,
                    **spec,
                    "present": bool(arm and arm.get("present")),
                    "healthy": False,
                    "delta_validation": None,
                    "beats_anchor": False,
                }
            )
            continue
        delta = float(arm["delta_validation"])
        healthy = bool(arm.get("healthy"))
        beats = healthy and delta <= threshold
        entry = {
            "name": name,
            **spec,
            "present": True,
            "healthy": healthy,
            "health_reasons": arm.get("health_reasons", []),
            "delta_validation": delta,
            "beats_anchor": beats,
        }
        candidates.append(entry)
        if beats:
            beating.append(entry)

    if beating:
        winner = min(beating, key=lambda c: c["delta_validation"])
        return {
            "source": "short_bracket_winner",
            "selected_arm": winner["name"],
            "muon_lr": float(winner["muon_lr"]),
            "adamw_lr": float(winner["adamw_lr"]),
            "short_delta": float(winner["delta_validation"]),
            "tau_short": tau,
            "threshold_to_beat_anchor": threshold,
            "reason": (
                f"{winner['name']} (muon_lr={winner['muon_lr']:g}, "
                f"adamw_lr={winner['adamw_lr']:g}) is healthy and achieved "
                f"delta_val={winner['delta_validation']:+.4f} <= {threshold:+.4f} "
                f"(row-84 Muon x2 {anchor_delta:+.4f} - tau {tau:.4f})"
            ),
            "candidates": candidates,
        }
    return {
        "source": "row84_verified_default",
        "selected_arm": "row84_k_mu16",
        "muon_lr": default_muon_lr,
        "adamw_lr": default_adamw_lr,
        "short_delta": anchor_delta,
        "tau_short": tau,
        "threshold_to_beat_anchor": threshold,
        "reason": (
            f"no healthy short-bracket arm beat {threshold:+.4f} "
            f"(row-84 Muon x2 {anchor_delta:+.4f} - tau {tau:.4f}); "
            "using verified row-84 Muon x2 (1.6e-3, AdamW 6e-4)"
        ),
        "candidates": candidates,
    }


def _short_lr_bracketing(short_summary: dict) -> dict[str, dict]:
    """Build Muon-LR and AdamW-LR bracketing tables (in-suite + row-84 anchors)."""
    if not short_summary.get("present"):
        return {}
    ctl_mean = float(short_summary["control"]["mean_validation"])
    arms = short_summary.get("arms", {})

    def _arm_point(name: str, lr_val: float) -> dict:
        arm = arms.get(name, {})
        present = bool(arm.get("present"))
        val = arm.get("final_validation") if present else None
        healthy = bool(arm.get("healthy")) if present else False
        return {"name": name, "lr": lr_val, "val_ce": val, "healthy": healthy}

    # Anchor row-84 Muon x1.5 / x2 onto this suite's control mean so the grid
    # spans [8e-4, 1.2e-3, 1.6e-3, 2.4e-3, 3.2e-3] cleanly.
    muon_points = [
        {"name": "s_ctl_mean", "lr": REF_MUON_LR, "val_ce": ctl_mean, "healthy": True},
        {
            "name": "row84_k_mu12 (anchored)",
            "lr": 1.2e-3,
            "val_ce": ctl_mean + ROW84_MU12_DELTA,
            "healthy": True,
        },
        {
            "name": "row84_k_mu16 (anchored)",
            "lr": 1.6e-3,
            "val_ce": ctl_mean + ROW84_MU16_DELTA,
            "healthy": True,
        },
        _arm_point("s_mu24", 2.4e-3),
        _arm_point("s_mu32", 3.2e-3),
    ]
    muon_tested = [
        p
        for p in muon_points
        if p["name"].startswith(("s_ctl", "row84_"))
        or arms.get(p["name"], {}).get("present")
    ]

    adamw_points = [
        {
            "name": "row84_k_mu16 (anchored)",
            "lr": REF_ADAMW_LR,
            "val_ce": ctl_mean + ROW84_MU16_DELTA,
            "healthy": True,
        },
        _arm_point("s_mu16_aw9", 9e-4),
        _arm_point("s_mu16_aw12", 1.2e-3),
    ]
    adamw_tested = [
        p
        for p in adamw_points
        if p["name"].startswith("row84_") or arms.get(p["name"], {}).get("present")
    ]
    return {
        "muon_lr": check_step2b_eff.check_lr_bracketing(muon_tested),
        "adamw_lr_at_muon_1.6e-3": check_step2b_eff.check_lr_bracketing(adamw_tested),
    }


def choose_3b_schedule(
    long_gain: float | None,
    *,
    short_gain: float | None,
    tau_short: float,
    healthy: bool,
    muon_lr: float,
    adamw_lr: float,
    ref_gaps: dict[int, float] | None = None,
) -> dict:
    """Pre-registered rule choosing 3B LR and cooldown end from the 4,000-update gain.

    ``long_gain`` is ``val_ctl(4000) - val_cand(4000)`` (positive = candidate better).
    ``short_gain`` is ``-(delta_1500)`` of the same LR (positive = candidate better).
    """
    gaps = reference_cooldown_gaps() if ref_gaps is None else dict(ref_gaps)
    min_confirm = max(CONFIRM_GAIN_FLOOR, 2.0 * tau_short)
    noise_margin = max(NOISE_MARGIN_FLOOR, 2.0 * tau_short)

    if not healthy or long_gain is None or not math.isfinite(long_gain):
        return {
            "lr_decision": "KEEP_REF_LR",
            "schedule_decision": "REFERENCE_SCHEDULE",
            "confirmed": False,
            "long_gain": long_gain,
            "short_gain": short_gain,
            "min_confirm": min_confirm,
            "noise_margin": noise_margin,
            "shrink_ratio": None,
            "effective_retention": None,
            "spendable_budget": None,
            "chosen_lr_decay_end_step": None,
            "chosen_ref_gap": None,
            "recommended_3b_env": {"STOP_ON_TARGET": "1"},
            "reason": "long-horizon candidate is missing or unhealthy; keep reference LRs and schedule",
        }

    if long_gain < min_confirm:
        return {
            "lr_decision": "KEEP_REF_LR",
            "schedule_decision": "REFERENCE_SCHEDULE",
            "confirmed": False,
            "long_gain": long_gain,
            "short_gain": short_gain,
            "min_confirm": min_confirm,
            "noise_margin": noise_margin,
            "shrink_ratio": (
                long_gain / short_gain
                if short_gain is not None and short_gain > 0
                else None
            ),
            "effective_retention": None,
            "spendable_budget": None,
            "chosen_lr_decay_end_step": None,
            "chosen_ref_gap": None,
            "recommended_3b_env": {"STOP_ON_TARGET": "1"},
            "reason": (
                f"long-horizon gain {long_gain:+.4f} < pre-registered confirmation "
                f"threshold {min_confirm:.4f} (2x noise); keep reference LRs and schedule"
            ),
        }

    shrink_ratio: float | None = None
    if short_gain is not None and short_gain > 0:
        shrink_ratio = long_gain / short_gain
        retention = min(BASE_RETENTION, max(MIN_RETENTION, shrink_ratio))
    else:
        retention = BASE_RETENTION
    budget = retention * long_gain - noise_margin

    chosen_end: int | None = None
    chosen_gap: float | None = None
    for end_step in sorted(gaps):
        if end_step not in CANDIDATE_DECAY_ENDS:
            continue
        if gaps[end_step] <= budget:
            chosen_end = end_step
            chosen_gap = gaps[end_step]
            break

    env: dict[str, str] = {"STOP_ON_TARGET": "1"}
    if not math.isclose(muon_lr, REF_MUON_LR, rel_tol=1e-9):
        env["MUON_LR"] = f"{muon_lr:g}"
    if not math.isclose(adamw_lr, REF_ADAMW_LR, rel_tol=1e-9):
        env["ADAMW_LR"] = f"{adamw_lr:g}"

    if chosen_end is not None:
        env["LR_DECAY_END_STEP"] = str(chosen_end)
        saved_updates = REF_TOTAL_STEPS - chosen_end
        return {
            "lr_decision": "ADOPT_LR",
            "schedule_decision": "SHORTENED_COOLDOWN",
            "confirmed": True,
            "long_gain": long_gain,
            "short_gain": short_gain,
            "min_confirm": min_confirm,
            "noise_margin": noise_margin,
            "shrink_ratio": shrink_ratio,
            "effective_retention": retention,
            "spendable_budget": budget,
            "chosen_lr_decay_end_step": chosen_end,
            "chosen_ref_gap": chosen_gap,
            "saved_updates_estimate": saved_updates,
            "recommended_3b_env": env,
            "reason": (
                f"confirmed gain {long_gain:+.4f} >= {min_confirm:.4f}; "
                f"conservative 3B budget {budget:+.4f} (retention {retention:.2f} "
                f"- noise margin {noise_margin:.4f}, estimate) covers verified "
                f"reference gap {chosen_gap:.4f} at step {chosen_end:,} "
                f"(saves {saved_updates:,} updates vs 18,310; decay start fixed at "
                f"{REF_DECAY_START_STEP:,})"
            ),
        }

    return {
        "lr_decision": "ADOPT_LR",
        "schedule_decision": "REFERENCE_SCHEDULE",
        "confirmed": True,
        "long_gain": long_gain,
        "short_gain": short_gain,
        "min_confirm": min_confirm,
        "noise_margin": noise_margin,
        "shrink_ratio": shrink_ratio,
        "effective_retention": retention,
        "spendable_budget": budget,
        "chosen_lr_decay_end_step": None,
        "chosen_ref_gap": None,
        "saved_updates_estimate": 0,
        "recommended_3b_env": env,
        "reason": (
            f"confirmed gain {long_gain:+.4f} >= {min_confirm:.4f}, but conservative "
            f"3B budget {budget:+.4f} < {gaps[max(CANDIDATE_DECAY_ENDS)]:.4f} "
            f"(verified reference gap at step {max(CANDIDATE_DECAY_ENDS):,}); "
            "adopt LR with reference schedule (18,310) + STOP_ON_TARGET"
        ),
    }


def _trajectory(ctl_vals: dict[int, float], cand_vals: dict[int, float]) -> list[dict]:
    steps = sorted(set(ctl_vals) & set(cand_vals))
    return [
        {
            "step": step,
            "ctl": ctl_vals[step],
            "cand": cand_vals[step],
            "delta": cand_vals[step] - ctl_vals[step],
        }
        for step in steps
    ]


def build_final_summary(
    suite_dir: Path,
    *,
    ce_per_percent: float = check_step2b_eff.DEFAULT_CE_PER_PERCENT,
    ref_metrics_path: Path = REF_METRICS_PATH,
) -> dict:
    gate0 = check_step2a_speed.unit_tests(suite_dir / "gpu_unit_tests" / "unittest.log")
    data_verify = check_a11_pilot.load_json(
        suite_dir / "prepare_ultrafineweb_3b" / "data_verify.json"
    )

    short_summary = check_step2b_eff.build_summary(
        suite_dir,
        ce_per_percent,
        final_step=SHORT_FINAL_STEP,
        controls=SHORT_CONTROLS,
        arm_prefix="s_",
    )
    if short_summary.get("present"):
        short_summary["lr_bracketing"] = _short_lr_bracketing(short_summary)
        short_summary["row84_control_anchor_diff"] = (
            short_summary["control"]["mean_validation"] - ROW84_CONTROL_MEAN
        )

    selection_file = check_a11_pilot.load_json(
        suite_dir / LONG_CANDIDATE / "selected_lr.json"
    )
    computed_selection = select_best_short_lr(short_summary)
    selection = selection_file if selection_file is not None else computed_selection

    l_ctl = check_step2b_eff.arm_record(
        _resolve_arm_dir(suite_dir, LONG_CONTROL), final_step=LONG_FINAL_STEP
    )
    l_cand = check_step2b_eff.arm_record(
        _resolve_arm_dir(suite_dir, LONG_CANDIDATE), final_step=LONG_FINAL_STEP
    )
    l_ctl_healthy, l_ctl_reasons = check_step2b_eff.is_arm_healthy(l_ctl)
    l_cand_healthy, l_cand_reasons = check_step2b_eff.is_arm_healthy(l_cand)

    long_present = (
        l_ctl.get("present")
        and l_cand.get("present")
        and l_ctl.get("final_validation") is not None
        and l_cand.get("final_validation") is not None
    )
    long_delta = (
        l_cand["final_validation"] - l_ctl["final_validation"] if long_present else None
    )
    long_gain = -long_delta if long_delta is not None else None
    time_ratio = (
        l_cand["s_per_update"] / l_ctl["s_per_update"]
        if long_present and l_ctl.get("s_per_update") and l_cand.get("s_per_update")
        else None
    )
    trajectory = (
        _trajectory(l_ctl["validation"], l_cand["validation"])
        if l_ctl.get("present") and l_cand.get("present")
        else []
    )
    long_section = {
        "present": long_present,
        "final_step": LONG_FINAL_STEP,
        "control": {**l_ctl, "healthy": l_ctl_healthy, "health_reasons": l_ctl_reasons},
        "candidate": {
            **l_cand,
            "healthy": l_cand_healthy,
            "health_reasons": l_cand_reasons,
        },
        "delta_validation": long_delta,
        "gain": long_gain,
        "time_ratio": time_ratio,
        "trajectory": trajectory,
    }

    tau_short = (
        float(short_summary["control"]["tau"])
        if short_summary.get("present")
        else check_step2b_eff.TAU_FLOOR
    )
    short_delta = selection.get("short_delta")
    short_gain = -float(short_delta) if isinstance(short_delta, (int, float)) else None
    muon_lr = float(
        l_cand["muon_lr"] if l_cand.get("muon_lr") is not None else selection["muon_lr"]
    )
    adamw_lr = float(
        l_cand["lr"] if l_cand.get("lr") is not None else selection["adamw_lr"]
    )
    ref_gaps = reference_cooldown_gaps(ref_metrics_path)
    decision = choose_3b_schedule(
        long_gain,
        short_gain=short_gain,
        tau_short=tau_short,
        healthy=bool(long_present and l_ctl_healthy and l_cand_healthy),
        muon_lr=muon_lr,
        adamw_lr=adamw_lr,
        ref_gaps=ref_gaps,
    )

    return {
        "suite_dir": str(suite_dir),
        "gate0": gate0,
        "data_verify": data_verify,
        "short_horizon": short_summary,
        "long_lr_selection": selection,
        "long_horizon": long_section,
        "reference_cooldown_gaps": ref_gaps,
        "decision_3b": decision,
    }


def _fmt(val, spec: str) -> str:
    return "n/a" if val is None else format(val, spec)


def render(summary: dict) -> str:
    lines = [
        f"# Step 2c final pre-3B report: `{Path(summary['suite_dir']).name}`",
        "",
        "## 1. Gate 0 and data verification",
        "",
    ]
    g0 = summary["gate0"]
    if g0.get("present"):
        lines.append(
            f"- ✔ Gate 0 (`gpu_unit_tests`): passed={g0['passed']} "
            f"(ran={g0['ran']}, skipped={g0['skipped']})"
        )
    else:
        lines.append("- Gate 0 (`gpu_unit_tests`): missing")
    dv = summary.get("data_verify")
    if dv is not None:
        lines.append(f"- ✔ `prepare_ultrafineweb_3b`: status={dv.get('status', 'ok')}")
    else:
        lines.append("- `prepare_ultrafineweb_3b`: missing")

    lines += [
        "",
        "## 2. Short-horizon LR bracketing (1,500 updates, decay 1,000 -> 1,500)",
        "",
    ]
    short = summary["short_horizon"]
    if not short.get("present"):
        lines.append("Short-horizon controls missing.")
    else:
        ctl = short["control"]
        lines += [
            (
                f"- ✔ control val CE @1,500: {ctl['final_validation']} "
                f"(mean {ctl['mean_validation']:.5f}, noise {ctl['noise']:.2e}, "
                f"tau {ctl['tau']:.2e})"
            ),
            (
                f"- ✔ cross-suite anchor vs row-84 control ({ROW84_CONTROL_MEAN:.5f}): "
                f"{short['row84_control_anchor_diff']:+.2e}"
            ),
            (
                f"- K = {short['ce_per_percent']:.1e} CE per 1% updates "
                f"(◇ {short['ce_per_percent_assumption']})"
            ),
            "",
            "| arm | val CE @1500 | Δ val | Δ train (last 100) | time ratio | skips | nonfinite | max grad | decision |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for name, arm in sorted(short["arms"].items()):
            if not arm.get("present") or "delta_validation" not in arm:
                lines.append(f"| {name} | | | | | | | | {arm['decision']} |")
                continue
            gn_max = (arm.get("grad_norm") or {}).get("max_post_warmup")
            lines.append(
                f"| {name} | {arm['final_validation']:.5f} | "
                f"{arm['delta_validation']:+.2e} | "
                f"{_fmt(arm['delta_train_loss'], '+.2e')} | "
                f"{_fmt(arm['time_ratio'], '.4f')} | {arm['skipped']} | "
                f"{arm['nonfinite']} | {_fmt(gn_max, '.2f')} | {arm['decision']} |"
            )
        lines += ["", "### LR bracketing check", ""]
        for axis, info in short.get("lr_bracketing", {}).items():
            lines.append(f"- **{axis}** (`{info['status']}`): {info['note']}")

    sel = summary["long_lr_selection"]
    lines += [
        "",
        "## 3. Selected LR for long-horizon confirmation",
        "",
        f"- selected arm: `{sel['selected_arm']}` (`{sel['source']}`)",
        f"- `MUON_LR={sel['muon_lr']:g}`, `ADAMW_LR={sel['adamw_lr']:g}`",
        f"- rationale: {sel['reason']}",
        "",
        f"## 4. Long-horizon confirmation ({LONG_FINAL_STEP:,} updates, decay 3,000 -> 4,000)",
        "",
    ]
    lh = summary["long_horizon"]
    if not lh.get("present"):
        lines.append("Long-horizon arms incomplete or missing.")
    else:
        c0, c1 = lh["control"], lh["candidate"]
        lines += [
            (
                f"- ✔ control (`{LONG_CONTROL}`) val CE @{LONG_FINAL_STEP}: "
                f"{c0['final_validation']:.5f} (healthy={c0['healthy']}, "
                f"skips={c0['skipped']}, max_grad={_fmt((c0.get('grad_norm') or {}).get('max_post_warmup'), '.2f')})"
            ),
            (
                f"- ✔ candidate (`{LONG_CANDIDATE}`) val CE @{LONG_FINAL_STEP}: "
                f"{c1['final_validation']:.5f} (healthy={c1['healthy']}, "
                f"skips={c1['skipped']}, max_grad={_fmt((c1.get('grad_norm') or {}).get('max_post_warmup'), '.2f')})"
            ),
            (
                f"- ✔ **Δ val @{LONG_FINAL_STEP}**: `{lh['delta_validation']:+.5f}` "
                f"(gain `{lh['gain']:+.5f}`), time ratio `{_fmt(lh['time_ratio'], '.4f')}`"
            ),
            "",
            "| step | control val CE | candidate val CE | Δ (cand − ctl) |",
            "|---:|---:|---:|---:|",
        ]
        for pt in lh["trajectory"]:
            lines.append(
                f"| {pt['step']:,} | {pt['ctl']:.5f} | {pt['cand']:.5f} | {pt['delta']:+.5f} |"
            )

    dec = summary["decision_3b"]
    lines += [
        "",
        "## 5. Pre-registered 3B candidate and schedule decision",
        "",
        f"- LR decision: **`{dec['lr_decision']}`**",
        f"- Schedule decision: **`{dec['schedule_decision']}`**",
        (
            f"- Confirmation gate: gain `{_fmt(dec['long_gain'], '+.5f')}` vs "
            f"min_confirm `{dec['min_confirm']:.5f}` (confirmed={dec['confirmed']})"
        ),
        (
            f"- ◇ Conservative 3B budget: retention `{_fmt(dec['effective_retention'], '.2f')}`, "
            f"noise margin `{dec['noise_margin']:.5f}`, spendable budget "
            f"`{_fmt(dec['spendable_budget'], '+.5f')}`"
        ),
        (
            f"- Chosen `LR_DECAY_END_STEP`: `{dec['chosen_lr_decay_end_step']}` "
            f"(reference gap `{_fmt(dec['chosen_ref_gap'], '.5f')}`)"
        ),
        (
            f"- Recommended 3B env additions (on top of Step 2a stack): "
            f"`{json.dumps(dec['recommended_3b_env'], sort_keys=True)}`"
        ),
        f"- Rationale: {dec['reason']}",
        "",
        (
            "> Note: A screening/confirmation suite is not a Track C timing claim. "
            "Update `TRACK_C_3B_ARMS['candidate']` only after reviewing this report, "
            "and run the 3B candidate under matched reference conditions (AGENTS.md)."
        ),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite-dir", type=Path, required=True)
    parser.add_argument("--md-out", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument(
        "--ce-per-percent",
        type=float,
        default=check_step2b_eff.DEFAULT_CE_PER_PERCENT,
    )
    args = parser.parse_args(argv)
    summary = build_final_summary(args.suite_dir, ce_per_percent=args.ce_per_percent)
    markdown = render(summary)
    args.md_out.write_text(markdown)
    args.json_out.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(markdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
