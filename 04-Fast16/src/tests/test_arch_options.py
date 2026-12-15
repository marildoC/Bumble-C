"""CPU tests for arch_options.py (Track C Step 2b architecture overrides)."""

import sys
import unittest
import unittest.mock
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import arch_options
from model import MiniPLE, MiniPLEConfig
from train import parse_args

WIDE_SHALLOW = {"n_layers": 15, "d_ff": 4096, "attention_pattern": "GGLLLGLLLGLLLLG"}


def args_with(**values):
    base = {name: None for name in arch_options.OVERRIDES}
    base.update(values)
    return SimpleNamespace(**base)


def count_by_formula(n_layers, d_model=640, d_ff=3072, ple_dim=64, vocab=32_768):
    """Independent parameter count from the README model specification."""
    attention = d_model * (512 + 2 * 128) + 512 * d_model + 2 * 64 + 8 + d_model
    mlp = 2 * d_model * d_ff + d_model
    ple = 2 * d_model * ple_dim + ple_dim + d_model
    blocks = n_layers * (attention + mlp + ple)
    embeddings = vocab * d_model + vocab * n_layers * ple_dim
    ple_context = d_model * n_layers * ple_dim + d_model
    return blocks + embeddings + ple_context + d_model


class OverrideTests(unittest.TestCase):
    def test_no_options_keep_the_reference_model(self):
        self.assertEqual(arch_options.requested_overrides(args_with()), {})
        cfg = arch_options.apply_overrides(MiniPLEConfig(), {})
        self.assertEqual(asdict(cfg), asdict(MiniPLEConfig()))

    def test_parameter_counts_match_the_formula(self):
        cases = (
            ({}, count_by_formula(18)),
            ({"ple_dim": 80}, count_by_formula(18, ple_dim=80)),
            ({"d_ff": 3584}, count_by_formula(18, d_ff=3584)),
            (WIDE_SHALLOW, count_by_formula(15, d_ff=4096)),
        )
        for overrides, expected in cases:
            with self.subTest(overrides=overrides):
                cfg = arch_options.apply_overrides(MiniPLEConfig(), dict(overrides))
                with torch.device("meta"):
                    model = MiniPLE(cfg)
                count = model.num_parameters()
                self.assertEqual(count, expected)
                arch_options.check_parameter_band(count)
        self.assertEqual(count_by_formula(18), 146_496_016)  # README figure

    def test_band_limits(self):
        low, high = arch_options.PARAMETER_BAND
        arch_options.check_parameter_band(low)
        arch_options.check_parameter_band(high)
        for count in (low - 1, high + 1):
            with self.assertRaises(ValueError):
                arch_options.check_parameter_band(count)
        cfg = arch_options.apply_overrides(MiniPLEConfig(), {"ple_dim": 96})
        with torch.device("meta"):
            too_big = MiniPLE(cfg).num_parameters()
        with self.assertRaises(ValueError):
            arch_options.check_parameter_band(too_big)

    def test_layers_need_a_matching_pattern(self):
        with self.assertRaises(ValueError):
            arch_options.apply_overrides(MiniPLEConfig(), {"n_layers": 15})
        with self.assertRaises(ValueError):
            arch_options.apply_overrides(
                MiniPLEConfig(), {"n_layers": 15, "attention_pattern": "GL"}
            )

    def test_resume_only_repeats_the_checkpoint_architecture(self):
        cfg = arch_options.apply_overrides(MiniPLEConfig(), dict(WIDE_SHALLOW))
        arch_options.check_resume_overrides(cfg, {})
        arch_options.check_resume_overrides(cfg, {"d_ff": 4096})
        with self.assertRaises(ValueError):
            arch_options.check_resume_overrides(cfg, {"d_ff": 3072})

    def test_checkpoint_config_round_trip(self):
        cfg = arch_options.apply_overrides(MiniPLEConfig(), dict(WIDE_SHALLOW))
        restored = MiniPLEConfig.from_checkpoint(asdict(cfg))
        self.assertEqual(asdict(restored), asdict(cfg))

    def test_wide_shallow_model_runs_causally(self):
        overrides = {"n_layers": 3, "attention_pattern": "GLG", "d_ff": 64}
        cfg = MiniPLEConfig(
            vocab_size=32, max_seq_len=8, d_model=8, n_heads=2, n_kv_heads=1,
            head_dim=4, local_window=4, ple_dim=4, attn_backend="sdpa",
            loss_backend="chunked",
        )  # fmt: skip
        cfg = arch_options.apply_overrides(cfg, overrides)
        torch.manual_seed(0)
        model = MiniPLE(cfg)
        with torch.no_grad():
            for block in model.blocks:
                block.mlp.fc2.weight.normal_(0.0, 0.2)
                block.attn.out_proj.weight.normal_(0.0, 0.2)
        ids = torch.randint(0, 32, (2, 8))
        changed = ids.clone()
        changed[:, 5:] = (changed[:, 5:] + 1) % 32
        with torch.no_grad():
            a = model._decoder(ids)
            b = model._decoder(changed)
        torch.testing.assert_close(a[:, :5], b[:, :5])  # earlier outputs unchanged
        self.assertFalse(torch.allclose(a[:, 5:], b[:, 5:]))
        loss = model(ids, ids)
        loss.backward()
        for name, p in model.named_parameters():
            self.assertTrue(torch.isfinite(p.grad).all(), name)

    def test_cli(self):
        argv = ["train.py", "--data-dir", "x", "--n-layers", "15", "--d-ff", "4096",
                "--attention-pattern", "GGLLLGLLLGLLLLG"]  # fmt: skip
        with unittest.mock.patch.object(sys, "argv", argv):
            args = parse_args()
        self.assertEqual(arch_options.requested_overrides(args), WIDE_SHALLOW)


if __name__ == "__main__":
    unittest.main()
