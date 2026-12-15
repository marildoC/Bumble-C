"""CPU checks for A6 (rope_pairswap.py and RotaryEmbedding(impl="pairswap"))."""

import math
import sys
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import model
import rope_pairswap
from model import MiniPLE, MiniPLEConfig, RotaryEmbedding

HEAD_DIM, SEQ = 8, 6


def rotaries():
    reference = RotaryEmbedding(HEAD_DIM, SEQ)
    pairswap = RotaryEmbedding(HEAD_DIM, SEQ, impl="pairswap")
    return reference.train(), pairswap.train()


def run(rope, x, grad):
    x = x.clone().requires_grad_(True)
    y = rope(x)
    y.backward(grad)
    return y.detach(), x.grad


def complex_reference(x: torch.Tensor, base: float = 10_000.0) -> torch.Tensor:
    """Independent FP64 RoPE: each pair (x[2i], x[2i+1]) times e^{i * pos * theta_i}."""
    x = x.double()
    _, t, _, d = x.shape
    theta = base ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
    angle = torch.arange(t, dtype=torch.float64)[:, None] * theta[None, :]
    rotation = torch.polar(torch.ones_like(angle), angle)[None, :, None, :]
    pairs = torch.complex(x[..., 0::2], x[..., 1::2])
    rotated = pairs * rotation
    return torch.stack((rotated.real, rotated.imag), dim=-1).flatten(-2)


class PairSwapTests(unittest.TestCase):
    def test_bit_identical_to_reference_forward_and_backward(self):
        torch.manual_seed(0)
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = torch.randn(2, SEQ, 3, HEAD_DIM).to(dtype)
                grad = torch.randn(2, SEQ, 3, HEAD_DIM).to(dtype)
                reference, pairswap = rotaries()
                ref_y, ref_dx = run(reference, x, grad)
                y, dx = run(pairswap, x, grad)
                self.assertTrue(torch.equal(y, ref_y))
                self.assertTrue(torch.equal(dx, ref_dx))

    def test_transposed_incoming_gradient_gives_identical_values(self):
        # In the model the SDPA backward hands RoPE a [B, H, T, D]-major gradient.
        # The values match the reference exactly; only the memory layout of the
        # result differs (the reference's slice backward returns a contiguous
        # tensor), which can change the summation order of later reductions.
        torch.manual_seed(4)
        x = torch.randn(2, SEQ, 3, HEAD_DIM)
        grad = torch.randn(2, 3, SEQ, HEAD_DIM).transpose(1, 2)
        reference, pairswap = rotaries()
        ref_y, ref_dx = run(reference, x, grad)
        y, dx = run(pairswap, x, grad)
        self.assertTrue(torch.equal(y, ref_y))
        self.assertTrue(torch.equal(dx, ref_dx))

    def test_matches_an_independent_complex_rotation(self):
        torch.manual_seed(1)
        x = torch.randn(1, SEQ, 2, HEAD_DIM)
        _, pairswap = rotaries()
        torch.testing.assert_close(
            pairswap(x).double(), complex_reference(x), rtol=1e-6, atol=1e-6
        )

    def test_pairs_are_adjacent_elements(self):
        # Position 1 rotates pair (0, 1) by theta_0 = 1 rad: e_0 -> (cos 1, sin 1).
        x = torch.zeros(1, 2, 1, HEAD_DIM)
        x[0, 1, 0, 0] = 1.0
        _, pairswap = rotaries()
        y = pairswap(x)[0, 1, 0]
        expected = torch.zeros(HEAD_DIM)
        expected[0], expected[1] = math.cos(1.0), math.sin(1.0)
        torch.testing.assert_close(y, expected)

    def test_swap_pairs_is_its_own_inverse(self):
        x = torch.arange(8.0)
        self.assertEqual(rope_pairswap.swap_pairs(x).tolist(), [1, 0, 3, 2, 5, 4, 7, 6])
        self.assertTrue(
            torch.equal(rope_pairswap.swap_pairs(rope_pairswap.swap_pairs(x)), x)
        )

    def test_eval_mode_runs_the_reference_code(self):
        _, pairswap = rotaries()
        x = torch.randn(1, SEQ, 2, HEAD_DIM)
        spy = patch.object(
            model, "apply_rope_pairswap", wraps=rope_pairswap.apply_rope_pairswap
        )
        with spy as mocked:
            pairswap.eval()
            pairswap(x)
            self.assertEqual(mocked.call_count, 0)
            pairswap.train()
            pairswap(x)
            self.assertEqual(mocked.call_count, 1)

    def test_model_state_dict_and_config(self):
        cfg = {
            "vocab_size": 32,
            "max_seq_len": 8,
            "n_layers": 2,
            "d_model": 8,
            "d_ff": 16,
            "n_heads": 2,
            "n_kv_heads": 1,
            "head_dim": 4,
            "local_window": 4,
            "attention_pattern": "GL",
            "ple_dim": 4,
            "attn_backend": "sdpa",
        }
        reference = MiniPLE(MiniPLEConfig(**cfg))
        pairswap = MiniPLE(MiniPLEConfig(**cfg, rope_impl="pairswap"))
        self.assertEqual(set(reference.state_dict()), set(pairswap.state_dict()))
        self.assertEqual(reference.num_parameters(), pairswap.num_parameters())
        with self.assertRaises(ValueError):
            MiniPLEConfig(**cfg, rope_impl="rotate-half").validate()
        old = asdict(MiniPLEConfig(**cfg))
        del old["rope_impl"]
        self.assertEqual(MiniPLEConfig.from_checkpoint(old).rope_impl, "reference")


if __name__ == "__main__":
    unittest.main()
