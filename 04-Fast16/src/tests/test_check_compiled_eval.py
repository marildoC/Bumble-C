"""CPU tests for scripts/check_compiled_eval.py (eager vs compiled validation)."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import check_compiled_eval

from model import MiniPLE, MiniPLEConfig
from train import MemmapTokenLoader, evaluate


def tiny_model() -> MiniPLE:
    torch.manual_seed(1337)
    model = MiniPLE(
        MiniPLEConfig(
            vocab_size=32,
            max_seq_len=8,
            n_layers=2,
            d_model=8,
            d_ff=16,
            n_heads=2,
            n_kv_heads=1,
            head_dim=4,
            local_window=4,
            attention_pattern="GL",
            ple_dim=4,
            attn_backend="sdpa",
            loss_backend="chunked",
        )
    )
    with torch.no_grad():
        for block in model.blocks:
            block.mlp.fc2.weight.normal_(0.0, 0.2)
    return model.eval()


class CompareTests(unittest.TestCase):
    def compare(self, path, sequences, batch_size, tolerance=1e-6):
        model = tiny_model()
        device = torch.device("cpu")

        def make_loader():
            return MemmapTokenLoader(path, batch_size, 8, device, seed=1387)

        expected = evaluate(model, make_loader(), sequences, device, torch.float32)
        report = check_compiled_eval.compare_eager_and_compiled(
            model, make_loader, sequences, batch_size, device, torch.float32,
            evaluate, backend="aot_eager", tolerance=tolerance,
        )  # fmt: skip
        torch._dynamo.reset()
        return expected, report

    def test_same_loss_as_the_eager_validation_with_a_partial_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "val.bin"
            (np.arange(128, dtype=np.uint16) % 32).tofile(path)
            expected, report = self.compare(path, sequences=5, batch_size=2)
        self.assertEqual(report["eager_loss"], expected)
        self.assertAlmostEqual(report["compiled_loss"], expected, places=6)
        self.assertTrue(report["within_tolerance"])
        self.assertTrue(report["compiled_passes_identical"])
        # Two compiled passes over 5 sequences: 2 full batches + 1 tail each.
        self.assertEqual(report["compiled_batches"], 4)
        self.assertEqual(report["eager_batches"], 2)
        for key in ("eager_seconds", "compiled_first_pass_seconds"):
            self.assertGreaterEqual(report[key], 0.0)

    def test_tolerance_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "val.bin"
            (np.arange(128, dtype=np.uint16) % 32).tofile(path)
            _, report = self.compare(path, sequences=4, batch_size=2, tolerance=-1.0)
        self.assertFalse(report["within_tolerance"])

    def test_cli_defaults(self):
        args = check_compiled_eval.parse_args(
            ["--checkpoint", "c.pt", "--out", "o.json"]
        )
        self.assertEqual(
            (args.batch_size, args.sequences, args.dtype), (20, 128, "bf16")
        )
        self.assertEqual(args.tolerance, check_compiled_eval.DEFAULT_TOLERANCE)


if __name__ == "__main__":
    unittest.main()
