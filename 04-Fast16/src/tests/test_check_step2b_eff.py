"""CPU tests for scripts/check_step2b_eff.py on a synthetic suite directory."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_step2b_eff as report

TOKENS = 163_840


def write_arm(
    directory,
    final_val,
    seconds,
    params=146_496_016,
    skip=False,
    shift=0.0,
    final_step=1500,
    grad_norm=0.3,
    spike_step=None,
    muon_lr=8e-4,
    lr=6e-4,
):
    directory.mkdir(parents=True)
    rows = [
        {
            "event": "start",
            "time_unix": 0.0,
            "schedule": {"tokens_per_step": TOKENS},
            "args": {"lr": lr, "muon_lr": muon_lr},
        }
    ]
    now = 150.0
    for step in [1, *range(10, final_step + 1, 10)]:
        now += seconds * (1 if step == 1 else 10)
        gn = (
            None if skip and step == 500 else (8.5 if spike_step == step else grad_norm)
        )
        rows.append(
            {
                "event": "train",
                "time_unix": now,
                "step": step,
                "loss": 4.0 - step / final_step + shift,
                "grad_norm": gn,
                "tokens_per_second": TOKENS / seconds,
                "candidate_min": 10_240,
                "candidate_max": 10_240,
            }
        )
        if step % 250 == 0:
            loss = final_val + (final_step - step) / 10_000
            rows.append({"event": "validation", "step": step, "loss": loss})
    (directory / "metrics.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n"
    )
    (directory / "train.log").write_text(f"trainable parameters: {params:,} (x)\n")


def build_suite(root):
    write_arm(root / "k_ctl_1", 3.900, 1.430)
    write_arm(root / "k_ctl_2", 3.902, 1.434)
    # Better per token and not slower: promoted.
    write_arm(root / "k_mu12", 3.880, 1.432, shift=-0.02)
    # Better per token but 10% slower: the time cost (1.5e-2) eats the gain.
    write_arm(root / "k_dff3584", 3.889, 1.574, params=158_292_496)
    # Faster at equal CE: promoted on wall-clock.
    write_arm(root / "k_l15", 3.903, 1.330, params=145_236_280)
    # Within noise.
    write_arm(root / "k_ple80", 3.899, 1.432, params=156_486_448)
    # Unhealthy (a skipped update).
    write_arm(root / "k_mu16", 3.850, 1.432, skip=True)


class ReportTests(unittest.TestCase):
    def test_decisions_and_adjustment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_suite(root)
            summary = report.build_summary(root, report.DEFAULT_CE_PER_PERCENT)
            markdown = report.render(summary)
        control = summary["control"]
        self.assertAlmostEqual(control["noise"], 0.002)
        self.assertAlmostEqual(control["tau"], 0.004)  # floor > 2 x noise
        arms = summary["arms"]
        self.assertEqual(arms["k_mu12"]["decision"], "PROMOTE")
        self.assertEqual(arms["k_dff3584"]["decision"], "PER-TOKEN ONLY")
        self.assertEqual(arms["k_l15"]["decision"], "PROMOTE")
        self.assertEqual(arms["k_ple80"]["decision"], "NO GAIN")
        self.assertEqual(arms["k_mu16"]["decision"], "REJECT")
        dff = arms["k_dff3584"]
        self.assertAlmostEqual(dff["delta_validation"], 3.889 - 3.901, places=9)
        expected = dff["delta_validation"] + 1.5e-3 * 100 * (1.574 / 1.432 - 1)
        self.assertAlmostEqual(dff["delta_wall_clock_adjusted"], expected, places=9)
        self.assertAlmostEqual(arms["k_mu12"]["delta_train_loss"], -0.02, places=9)
        self.assertEqual(arms["k_l15"]["parameters"], 145_236_280)
        self.assertLess(markdown.index("k_mu12"), markdown.index("k_ple80"))

    def test_out_of_band_parameters_reject(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_suite(root)
            write_arm(root / "k_big", 3.80, 1.43, params=170_000_000)
            summary = report.build_summary(root, report.DEFAULT_CE_PER_PERCENT)
        self.assertEqual(summary["arms"]["k_big"]["decision"], "REJECT")

    def test_missing_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = report.build_summary(Path(tmp), 1.5e-3)
            self.assertFalse(summary["present"])
            self.assertIn("Control arms missing", report.render(summary))

    def test_multi_horizon_single_control_and_k_assumption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_arm(root / "l_ctl", 3.350, 1.360, final_step=4000)
            write_arm(
                root / "l_cand",
                3.310,
                1.360,
                shift=-0.04,
                final_step=4000,
                muon_lr=1.6e-3,
            )
            write_arm(
                root / "l_spike",
                3.300,
                1.360,
                final_step=4000,
                spike_step=2000,
                muon_lr=3.2e-3,
            )
            summary = report.build_summary(
                root,
                report.DEFAULT_CE_PER_PERCENT,
                final_step=4000,
                controls=("l_ctl",),
                arm_prefix="l_",
            )
            markdown = report.render(summary)
        self.assertTrue(summary["present"])
        self.assertEqual(summary["final_step"], 4000)
        self.assertTrue(summary["control"]["single_control"])
        self.assertIsNone(summary["control"]["noise"])
        self.assertAlmostEqual(summary["control"]["tau"], report.TAU_FLOOR)
        self.assertIn("assumption", summary["ce_per_percent_assumption"])
        self.assertEqual(summary["arms"]["l_cand"]["decision"], "PROMOTE")
        self.assertAlmostEqual(summary["arms"]["l_cand"]["delta_validation"], -0.04)
        # Grad norm spike > 5.0 post-warmup rejects the arm.
        self.assertEqual(summary["arms"]["l_spike"]["decision"], "REJECT")
        self.assertFalse(summary["arms"]["l_spike"]["healthy"])
        self.assertIn("val CE @4000", markdown)
        self.assertIn("assumption", markdown)

    def test_lr_bracketing_rules(self):
        # Strictly interior optimum -> BRACKETED.
        interior = report.check_lr_bracketing(
            [
                {"name": "ctl", "lr": 8e-4, "val_ce": 3.64, "healthy": True},
                {"name": "mu16", "lr": 1.6e-3, "val_ce": 3.58, "healthy": True},
                {"name": "mu24", "lr": 2.4e-3, "val_ce": 3.59, "healthy": True},
            ]
        )
        self.assertEqual(interior["status"], "BRACKETED")
        self.assertFalse(interior["at_edge"])
        self.assertFalse(interior["upper_bound_by_instability"])
        self.assertEqual(interior["best_name"], "mu16")

        # Optimum bounded from above by instability -> BRACKETED.
        by_instab = report.check_lr_bracketing(
            [
                {"name": "ctl", "lr": 8e-4, "val_ce": 3.64, "healthy": True},
                {"name": "mu24", "lr": 2.4e-3, "val_ce": 3.56, "healthy": True},
                {"name": "mu32", "lr": 3.2e-3, "val_ce": None, "healthy": False},
            ]
        )
        self.assertEqual(by_instab["status"], "BRACKETED")
        self.assertFalse(by_instab["at_edge"])
        self.assertTrue(by_instab["upper_bound_by_instability"])

        # Optimum at upper edge of tested grid -> AT_UPPER_EDGE warning.
        upper = report.check_lr_bracketing(
            [
                {"name": "ctl", "lr": 8e-4, "val_ce": 3.64, "healthy": True},
                {"name": "mu16", "lr": 1.6e-3, "val_ce": 3.58, "healthy": True},
                {"name": "mu32", "lr": 3.2e-3, "val_ce": 3.55, "healthy": True},
            ]
        )
        self.assertEqual(upper["status"], "AT_UPPER_EDGE")
        self.assertTrue(upper["at_edge"])

        # Optimum at lower edge -> AT_LOWER_EDGE.
        lower = report.check_lr_bracketing(
            [
                {"name": "aw6", "lr": 6e-4, "val_ce": 3.58, "healthy": True},
                {"name": "aw9", "lr": 9e-4, "val_ce": 3.60, "healthy": True},
                {"name": "aw12", "lr": 1.2e-3, "val_ce": 3.63, "healthy": True},
            ]
        )
        self.assertEqual(lower["status"], "AT_LOWER_EDGE")
        self.assertTrue(lower["at_edge"])

        # Insufficient points -> INSUFFICIENT.
        insuff = report.check_lr_bracketing(
            [{"name": "ctl", "lr": 8e-4, "val_ce": 3.64, "healthy": True}]
        )
        self.assertEqual(insuff["status"], "INSUFFICIENT")
        self.assertTrue(insuff["at_edge"])


if __name__ == "__main__":
    unittest.main()
