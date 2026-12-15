"""CPU tests for Step 2c final suite, selector, and 3B schedule decision rules."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import check_step2b_eff
import check_step2c_final as final
import run_suite
import select_and_run_long_lr as selector
import test_check_step2b_eff as step2b_fixtures
import vast_3090

PLAN_PATH = ROOT / "experiments" / "suites" / "rtx3090_step2c_final.json"


class ReferenceCooldownGapTests(unittest.TestCase):
    def test_reads_verified_gaps_from_reference_metrics(self):
        gaps = final.reference_cooldown_gaps()
        self.assertEqual(sorted(gaps), list(final.CANDIDATE_DECAY_ENDS))
        # Monotonically decreasing as step approaches 18,310.
        ordered = [gaps[s] for s in final.CANDIDATE_DECAY_ENDS]
        self.assertEqual(ordered, sorted(ordered, reverse=True))
        # Spot-check against README / HEADROOM verified numbers.
        self.assertAlmostEqual(gaps[17_500], 0.016469, places=5)
        self.assertAlmostEqual(gaps[17_000], 0.029942, places=5)
        self.assertAlmostEqual(gaps[16_500], 0.046300, places=5)


class ShortLrSelectorTests(unittest.TestCase):
    def _short_summary(self, root: Path, arm_vals: dict[str, dict]) -> dict:
        step2b_fixtures.write_arm(root / "s_ctl_1", 3.6405, 1.355)
        step2b_fixtures.write_arm(root / "s_ctl_2", 3.6409, 1.356)
        for name, kw in arm_vals.items():
            step2b_fixtures.write_arm(root / name, **kw)
        return check_step2b_eff.build_summary(
            root,
            check_step2b_eff.DEFAULT_CE_PER_PERCENT,
            final_step=final.SHORT_FINAL_STEP,
            controls=final.SHORT_CONTROLS,
            arm_prefix="s_",
        )

    def test_defaults_to_row84_mu16_when_no_arm_beats_anchor_by_tau(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = self._short_summary(
                Path(tmp),
                {
                    # Only -0.0620 vs control 3.6407: within tau (4e-3) of -0.0605.
                    "s_mu24": {
                        "final_val": 3.5787,
                        "seconds": 1.355,
                        "muon_lr": 2.4e-3,
                    },
                    "s_mu32": {
                        "final_val": 3.6100,
                        "seconds": 1.355,
                        "muon_lr": 3.2e-3,
                    },
                    "s_mu16_aw9": {
                        "final_val": 3.5810,
                        "seconds": 1.355,
                        "muon_lr": 1.6e-3,
                        "lr": 9e-4,
                    },
                    "s_mu16_aw12": {
                        "final_val": 3.5950,
                        "seconds": 1.355,
                        "muon_lr": 1.6e-3,
                        "lr": 1.2e-3,
                    },
                },
            )
        sel = final.select_best_short_lr(summary)
        self.assertEqual(sel["source"], "row84_verified_default")
        self.assertAlmostEqual(sel["muon_lr"], 1.6e-3)
        self.assertAlmostEqual(sel["adamw_lr"], 6e-4)

    def test_selects_healthy_arm_beating_anchor_by_tau_and_ignores_unhealthy(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = self._short_summary(
                Path(tmp),
                {
                    # Healthy and -0.0757 <= -0.0605 - 0.004.
                    "s_mu24": {
                        "final_val": 3.5650,
                        "seconds": 1.355,
                        "muon_lr": 2.4e-3,
                    },
                    # Lower CE but had a GradScaler skip -> must be rejected!
                    "s_mu32": {
                        "final_val": 3.5500,
                        "seconds": 1.355,
                        "muon_lr": 3.2e-3,
                        "skip": True,
                    },
                    # Lower CE but grad-norm spike -> must be rejected!
                    "s_mu16_aw12": {
                        "final_val": 3.5400,
                        "seconds": 1.355,
                        "muon_lr": 1.6e-3,
                        "lr": 1.2e-3,
                        "spike_step": 800,
                    },
                },
            )
        sel = final.select_best_short_lr(summary)
        self.assertEqual(sel["source"], "short_bracket_winner")
        self.assertEqual(sel["selected_arm"], "s_mu24")
        self.assertAlmostEqual(sel["muon_lr"], 2.4e-3)
        self.assertAlmostEqual(sel["adamw_lr"], 6e-4)

    def test_fallback_when_controls_missing(self):
        sel = final.select_best_short_lr({"present": False})
        self.assertEqual(sel["source"], "fallback_controls_missing")
        self.assertAlmostEqual(sel["muon_lr"], 1.6e-3)
        self.assertAlmostEqual(sel["adamw_lr"], 6e-4)


class ScheduleDecisionTests(unittest.TestCase):
    def setUp(self):
        self.gaps = final.reference_cooldown_gaps()

    def test_unhealthy_or_below_confirm_keeps_reference_lr(self):
        unhealthy = final.choose_3b_schedule(
            0.050,
            short_gain=0.060,
            tau_short=4e-3,
            healthy=False,
            muon_lr=1.6e-3,
            adamw_lr=6e-4,
            ref_gaps=self.gaps,
        )
        self.assertEqual(unhealthy["lr_decision"], "KEEP_REF_LR")
        self.assertEqual(unhealthy["schedule_decision"], "REFERENCE_SCHEDULE")
        self.assertIsNone(unhealthy["chosen_lr_decay_end_step"])

        weak = final.choose_3b_schedule(
            0.006,
            short_gain=0.060,
            tau_short=4e-3,
            healthy=True,
            muon_lr=1.6e-3,
            adamw_lr=6e-4,
            ref_gaps=self.gaps,
        )
        self.assertEqual(weak["lr_decision"], "KEEP_REF_LR")
        self.assertFalse(weak["confirmed"])

    def test_moderate_gain_adopts_lr_with_reference_schedule(self):
        # gain_4k = 0.030, shrink_ratio = 0.50 -> retention = 0.50 -> budget = 0.015 - 0.008 = 0.007 < 0.0165.
        dec = final.choose_3b_schedule(
            0.030,
            short_gain=0.060,
            tau_short=4e-3,
            healthy=True,
            muon_lr=1.6e-3,
            adamw_lr=6e-4,
            ref_gaps=self.gaps,
        )
        self.assertEqual(dec["lr_decision"], "ADOPT_LR")
        self.assertEqual(dec["schedule_decision"], "REFERENCE_SCHEDULE")
        self.assertIsNone(dec["chosen_lr_decay_end_step"])
        self.assertEqual(
            dec["recommended_3b_env"], {"MUON_LR": "0.0016", "STOP_ON_TARGET": "1"}
        )

    def test_strong_gain_picks_shortest_covered_cooldown_with_floor(self):
        # gain_4k = 0.055, short_gain = 0.060 -> retention = 0.50 -> budget = 0.0195 >= G(17500)=0.01647.
        dec_17500 = final.choose_3b_schedule(
            0.055,
            short_gain=0.060,
            tau_short=4e-3,
            healthy=True,
            muon_lr=2.4e-3,
            adamw_lr=9e-4,
            ref_gaps=self.gaps,
        )
        self.assertEqual(dec_17500["schedule_decision"], "SHORTENED_COOLDOWN")
        self.assertEqual(dec_17500["chosen_lr_decay_end_step"], 17_500)
        self.assertEqual(dec_17500["recommended_3b_env"]["LR_DECAY_END_STEP"], "17500")
        self.assertEqual(dec_17500["recommended_3b_env"]["MUON_LR"], "0.0024")
        self.assertEqual(dec_17500["recommended_3b_env"]["ADAMW_LR"], "0.0009")

        # gain_4k = 0.080 -> budget = 0.0320 >= G(17000)=0.02994.
        dec_17000 = final.choose_3b_schedule(
            0.080,
            short_gain=0.080,
            tau_short=4e-3,
            healthy=True,
            muon_lr=1.6e-3,
            adamw_lr=6e-4,
            ref_gaps=self.gaps,
        )
        self.assertEqual(dec_17000["chosen_lr_decay_end_step"], 17_000)

        # Very large gain is capped at MIN_DECAY_END = 16,000.
        dec_cap = final.choose_3b_schedule(
            0.250,
            short_gain=0.250,
            tau_short=4e-3,
            healthy=True,
            muon_lr=1.6e-3,
            adamw_lr=6e-4,
            ref_gaps=self.gaps,
        )
        self.assertEqual(dec_cap["chosen_lr_decay_end_step"], 16_000)

    def test_steep_gain_decay_and_high_noise_tighten_schedule(self):
        # gain_4k = 0.055 would shorten if short_gain=0.060, but if short_gain=0.200
        # (shrink_ratio=0.275), retention drops to 0.275 -> budget = 0.0071 -> REFERENCE_SCHEDULE.
        dec = final.choose_3b_schedule(
            0.055,
            short_gain=0.200,
            tau_short=4e-3,
            healthy=True,
            muon_lr=1.6e-3,
            adamw_lr=6e-4,
            ref_gaps=self.gaps,
        )
        self.assertAlmostEqual(dec["effective_retention"], 0.275, places=6)
        self.assertEqual(dec["schedule_decision"], "REFERENCE_SCHEDULE")

        # High control noise (tau_short=0.010 -> noise_margin=0.020) raises threshold.
        noisy = final.choose_3b_schedule(
            0.015,
            short_gain=0.060,
            tau_short=0.010,
            healthy=True,
            muon_lr=1.6e-3,
            adamw_lr=6e-4,
            ref_gaps=self.gaps,
        )
        self.assertEqual(noisy["lr_decision"], "KEEP_REF_LR")
        self.assertAlmostEqual(noisy["min_confirm"], 0.020)


class EndToEndReportAndSuiteTests(unittest.TestCase):
    def test_synthetic_suite_end_to_end_and_selector_runner(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Gate 0 & data verification artifacts.
            (root / "gpu_unit_tests").mkdir()
            (root / "gpu_unit_tests" / "unittest.log").write_text(
                "Ran 350 tests in 10.0s\n\nOK (skipped=10)\n"
            )
            (root / "prepare_ultrafineweb_3b").mkdir()
            (root / "prepare_ultrafineweb_3b" / "data_verify.json").write_text(
                json.dumps({"status": "ok"})
            )
            # Short bracket: s_mu24 wins (-0.0757 vs row-84 -0.0605), s_mu32 spikes.
            step2b_fixtures.write_arm(root / "s_ctl_1", 3.6405, 1.355)
            step2b_fixtures.write_arm(root / "s_ctl_2", 3.6409, 1.356)
            step2b_fixtures.write_arm(
                root / "s_mu24", 3.5650, 1.354, muon_lr=2.4e-3, shift=-0.075
            )
            step2b_fixtures.write_arm(
                root / "s_mu32", 3.6000, 1.355, muon_lr=3.2e-3, spike_step=900
            )
            step2b_fixtures.write_arm(
                root / "s_mu16_aw9", 3.5790, 1.355, muon_lr=1.6e-3, lr=9e-4
            )
            step2b_fixtures.write_arm(
                root / "s_mu16_aw12", 3.5900, 1.355, muon_lr=1.6e-3, lr=1.2e-3
            )

            # Selector dry-run validates flags and writes selected_lr.json.
            code, rec = selector.run_selected_long_arm(
                root, root / "l_cand", Path("data/ultrafineweb_3b"), dry_run=True
            )
            self.assertEqual(code, 0)
            self.assertEqual(rec["selected_arm"], "s_mu24")
            self.assertEqual(rec["profile_env"]["MUON_LR"], "0.0024")
            self.assertNotIn("ADAMW_LR", rec["profile_env"])

            # Selector mocked execution invokes profile.sh and cleans compiler_cache.
            called = []

            def fake_run(cmd, cwd=None, env=None, check=False):
                called.append((cmd, env))
                out_dir = Path(env["OUT_DIR"])
                step2b_fixtures.write_arm(
                    out_dir,
                    3.2950,
                    1.355,
                    final_step=4000,
                    muon_lr=float(env["MUON_LR"]),
                    shift=-0.055,
                )
                cache = out_dir / "compiler_cache" / "inductor"
                cache.mkdir(parents=True, exist_ok=True)
                (cache / "dummy").write_text("x")
                return SimpleNamespace(returncode=0)

            code, _ = selector.run_selected_long_arm(
                root, root / "l_cand", Path("data/ultrafineweb_3b"), runner=fake_run
            )
            self.assertEqual(code, 0)
            self.assertEqual(called[0][0], ["bash", "scripts/profile.sh"])
            self.assertFalse((root / "l_cand" / "run" / "compiler_cache").exists())

            # Write long-horizon control (4,000 updates; gain = 0.055 -> 17,500).
            step2b_fixtures.write_arm(root / "l_ctl", 3.3500, 1.356, final_step=4000)

            summary = final.build_final_summary(root)
            md = final.render(summary)

        self.assertTrue(summary["gate0"]["passed"])
        self.assertEqual(
            summary["short_horizon"]["lr_bracketing"]["muon_lr"]["status"], "BRACKETED"
        )
        self.assertTrue(
            summary["short_horizon"]["lr_bracketing"]["muon_lr"][
                "upper_bound_by_instability"
            ]
        )
        self.assertEqual(
            summary["short_horizon"]["lr_bracketing"]["adamw_lr_at_muon_1.6e-3"][
                "status"
            ],
            "BRACKETED",
        )
        self.assertEqual(summary["decision_3b"]["lr_decision"], "ADOPT_LR")
        self.assertEqual(
            summary["decision_3b"]["schedule_decision"], "SHORTENED_COOLDOWN"
        )
        self.assertEqual(summary["decision_3b"]["chosen_lr_decay_end_step"], 17_500)
        self.assertIn("17,500", md)
        self.assertIn("s_mu24", md)
        self.assertIn("4,000", md)

    def test_suite_plan_is_valid_and_dry_runs_cleanly(self):
        plan = run_suite.load_plan(PLAN_PATH)
        self.assertEqual(plan["suite"], "rtx3090_step2c_final")
        self.assertGreaterEqual(plan["disk_gb"], 100)
        self.assertGreater(plan["timeout_minutes"], 0)
        # Ensure no training arm mixes M1 tile changes and all stay before 9,155.
        for step in plan["steps"]:
            if step["kind"] == "profile":
                env = step["env"]
                self.assertEqual(env["MLP_BACKEND"], "fused_fp16acc")
                self.assertEqual(env["EVAL_DTYPE"], "bf16")
                self.assertEqual(env["LIGER_FP16_MODE"], "bf16")
                self.assertLess(int(env["MAX_STEPS"]), 9155)
                self.assertLess(int(env["LR_DECAY_END_STEP"]), 9155)
                self.assertEqual(int(env["LR_DECAY_END_STEP"]) % 250, 0)
        with tempfile.TemporaryDirectory() as tmp:
            code = vast_3090.run_suite_on_vast(
                PLAN_PATH,
                settings=vast_3090.VAST_DEFAULTS,
                dry_run=True,
                runs_dir=Path(tmp),
            )
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
