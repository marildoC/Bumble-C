"""CPU tests for compiled_eval.CompiledEvaluator and --compiled-eval wiring."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from compiled_eval import CompiledEvaluator
from model import MiniPLE, MiniPLEConfig
from train import MemmapTokenLoader, evaluate, parse_args


def tiny_model() -> MiniPLE:
    torch.manual_seed(1337)
    return MiniPLE(
        MiniPLEConfig(
            vocab_size=32,
            max_seq_len=8,
            n_layers=1,
            d_model=8,
            d_ff=16,
            n_heads=2,
            n_kv_heads=1,
            head_dim=4,
            local_window=4,
            attention_pattern="G",
            ple_dim=4,
            attn_backend="sdpa",
            loss_backend="chunked",
        )
    )


class CompiledEvalTests(unittest.TestCase):
    def test_invalid_batch_size_rejected(self):
        model = tiny_model()
        with self.assertRaises(ValueError):
            CompiledEvaluator(model, 0, backend="eager")

    def test_matches_reference_evaluate_full_and_partial_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "val.bin"
            (np.arange(64, dtype=np.uint16) % 32).tofile(path)
            for dtype in (torch.float32, torch.bfloat16):
                for sequences, batch_size, exp_comp, exp_eager in (
                    (5, 2, 2, 1),
                    (4, 2, 2, 0),
                ):
                    model = tiny_model().to(dtype=dtype)
                    model.train()
                    ref_loader = MemmapTokenLoader(
                        path, batch_size, 8, torch.device("cpu"), seed=1337
                    )
                    ref_loader.next_batch()
                    expected = evaluate(
                        model, ref_loader, sequences, torch.device("cpu"), dtype
                    )

                    cand_loader = MemmapTokenLoader(
                        path, batch_size, 8, torch.device("cpu"), seed=1337
                    )
                    cand_loader.next_batch()
                    old_state = cand_loader.state_dict()
                    evaluator = CompiledEvaluator(model, batch_size, backend="eager")
                    actual = evaluate(
                        evaluator, cand_loader, sequences, torch.device("cpu"), dtype
                    )
                    self.assertAlmostEqual(actual, expected, places=5)
                    self.assertEqual(evaluator.compiled_batches, exp_comp)
                    self.assertEqual(evaluator.eager_batches, exp_eager)
                    self.assertEqual(cand_loader.state_dict(), old_state)
                    self.assertTrue(model.training)

    def test_no_recompiles_across_repeated_evals_with_partial_tail(self):
        model = tiny_model()
        evaluator = CompiledEvaluator(model, 2, backend="eager")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "val.bin"
            (np.arange(64, dtype=np.uint16) % 32).tofile(path)
            loader = MemmapTokenLoader(path, 2, 8, torch.device("cpu"), seed=1337)
            torch._dynamo.reset()
            first = evaluate(evaluator, loader, 5, torch.device("cpu"), torch.float32)
            frames_after_first = torch._dynamo.utils.counters["frames"]["total"]
            second = evaluate(evaluator, loader, 5, torch.device("cpu"), torch.float32)
            frames_after_second = torch._dynamo.utils.counters["frames"]["total"]
            self.assertAlmostEqual(first, second, places=6)
            self.assertGreater(frames_after_first, 0)
            self.assertEqual(frames_after_second, frames_after_first)
            self.assertEqual(evaluator.compiled_batches, 4)
            self.assertEqual(evaluator.eager_batches, 2)

    def test_restores_state_on_exception(self):
        model = tiny_model()
        model.train()
        evaluator = CompiledEvaluator(model, 2, backend="eager")

        class BoomLoader:
            batch_size = 2
            seq_len = 8
            tokens = np.arange(64, dtype=np.uint16)

            def __init__(self):
                self.state = {"pos": 7}

            def state_dict(self):
                return dict(self.state)

            def load_state_dict(self, state):
                self.state = dict(state)

            def reset(self, pos):
                self.state = {"pos": pos}

            def next_batch(self, batch_size=None):
                raise RuntimeError("boom")

        loader = BoomLoader()
        with self.assertRaises(RuntimeError):
            evaluate(evaluator, loader, 4, torch.device("cpu"), torch.float32)
        self.assertEqual(loader.state_dict(), {"pos": 7})
        self.assertTrue(model.training)

    def test_train_cli_flag(self):
        with patch.object(sys, "argv", ["train.py", "--data-dir", "unused"]):
            default_args = parse_args()
        self.assertFalse(default_args.compiled_eval)
        with patch.object(
            sys, "argv", ["train.py", "--data-dir", "unused", "--compiled-eval"]
        ):
            enabled_args = parse_args()
        self.assertTrue(enabled_args.compiled_eval)


if __name__ == "__main__":
    unittest.main()
