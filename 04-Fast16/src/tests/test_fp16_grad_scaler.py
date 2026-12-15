"""Checks for FP16 GradScaler gradient clipping and metric sanitization in train.py."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import train

HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


class FP16GradScalerTests(unittest.TestCase):
    def test_clip_gradients_raises_when_scaler_disabled(self):
        for bad_value in (float("inf"), float("nan")):
            with self.subTest(bad_value=bad_value):
                p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
                p.grad = torch.tensor([bad_value, 1.0])
                with self.assertRaises(RuntimeError):
                    train.clip_gradients([p], 1.0, foreach=False, scaler_enabled=False)

    def test_clip_gradients_allows_nonfinite_when_scaler_enabled(self):
        for bad_value in (float("inf"), float("nan")):
            with self.subTest(bad_value=bad_value):
                p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
                p.grad = torch.tensor([bad_value, 1.0])
                norm = train.clip_gradients(
                    [p], 1.0, foreach=False, scaler_enabled=True
                )
                self.assertFalse(torch.isfinite(norm))

    def test_clip_gradients_matches_reference_on_finite_grads(self):
        grads = torch.tensor([3.0, 4.0])
        p_ref = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        p_ref.grad = grads.clone()
        ref_norm = torch.nn.utils.clip_grad_norm_(
            [p_ref], 1.0, foreach=False, error_if_nonfinite=True
        )
        for scaler_enabled in (False, True):
            with self.subTest(scaler_enabled=scaler_enabled):
                p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
                p.grad = grads.clone()
                norm = train.clip_gradients(
                    [p], 1.0, foreach=False, scaler_enabled=scaler_enabled
                )
                self.assertTrue(torch.equal(norm, ref_norm))
                self.assertTrue(torch.equal(p.grad, p_ref.grad))

    def test_sanitize_metric_value_and_log_metrics(self):
        for bad_value in (float("inf"), float("-inf"), float("nan")):
            self.assertIsNone(
                train.sanitize_metric_value(bad_value, allow_nonfinite=True)
            )
            unchanged = train.sanitize_metric_value(bad_value, allow_nonfinite=False)
            self.assertFalse(torch.isfinite(torch.tensor(unchanged)))
        self.assertEqual(train.sanitize_metric_value(1.25, allow_nonfinite=True), 1.25)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            with self.assertRaises(ValueError):
                train.log_metrics(
                    out_dir,
                    "train",
                    step=1,
                    grad_norm=train.sanitize_metric_value(float("inf"), False),
                )
            train.log_metrics(
                out_dir,
                "train",
                step=10,
                tokens=163840,
                loss=train.sanitize_metric_value(float("nan"), True),
                grad_norm=train.sanitize_metric_value(float("inf"), True),
                candidate_max=10240,
            )
            record = json.loads((out_dir / "metrics.jsonl").read_text().strip())
            self.assertIsNone(record["loss"])
            self.assertIsNone(record["grad_norm"])

    @unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is not installed")
    def test_loss_plots_handles_null_skipped_step(self):
        import loss_plots

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            train.log_metrics(out_dir, "start", step=0, total_steps=20, schedule={})
            train.log_metrics(
                out_dir, "train", step=1, tokens=163840, loss=3.5, candidate_max=10240
            )
            train.log_metrics(
                out_dir,
                "train",
                step=10,
                tokens=1638400,
                loss=None,
                grad_norm=None,
                candidate_max=10240,
            )
            train.log_metrics(
                out_dir, "train", step=20, tokens=3276800, loss=3.2, candidate_max=10240
            )
            loss_plots.save_loss_plots(out_dir)
            self.assertTrue((out_dir / "losses.png").exists())


if __name__ == "__main__":
    unittest.main()
