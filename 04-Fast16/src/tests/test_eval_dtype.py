"""CPU checks for eval_dtype.py (--eval-dtype)."""

import ast
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval_dtype import EVAL_DTYPES, resolve_eval_dtype
from train import parse_args


class ResolveEvalDtypeTests(unittest.TestCase):
    def test_train_reuses_the_training_dtype(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            self.assertIs(resolve_eval_dtype("train", dtype), dtype)

    def test_named_dtypes_override_the_training_dtype(self):
        expected = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32": torch.float32,
        }
        for spec, dtype in expected.items():
            self.assertIs(resolve_eval_dtype(spec, torch.float16), dtype)

    def test_unknown_spec_is_rejected(self):
        with self.assertRaises(ValueError):
            resolve_eval_dtype("auto", torch.float16)


class TrainWiringTests(unittest.TestCase):
    def parse(self, *extra):
        with patch.object(sys, "argv", ["train.py", "--data-dir", "unused", *extra]):
            return parse_args()

    def test_default_keeps_the_reference_behaviour(self):
        self.assertEqual(self.parse().eval_dtype, "train")

    def test_parser_choices_match_the_module(self):
        for spec in EVAL_DTYPES:
            self.assertEqual(self.parse("--eval-dtype", spec).eval_dtype, spec)

    def test_scheduled_validation_uses_the_resolved_dtype(self):
        tree = ast.parse((ROOT / "train.py").read_text())
        main = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        )
        calls = [
            node
            for node in ast.walk(main)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "evaluate"
        ]
        self.assertEqual(len(calls), 1)
        self.assertEqual(ast.unparse(calls[0].args[-1]), "eval_dtype")


if __name__ == "__main__":
    unittest.main()
