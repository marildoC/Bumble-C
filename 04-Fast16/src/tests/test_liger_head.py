"""Checks for liger_head.py (--liger-fp16-mode), the A11 FP16 loss-head fix.

The bug: Liger stores its in-forward logits gradient ``(softmax - onehot) / N`` in
FP16 before the loss scale is applied. At the real N = 40,960 tokens per
microbatch every probability below about 1.2e-3 rounds to zero. Small-N tests
cannot see this, so the gradient tests below use N = 40,960 and compare against
an unfused FP64 autograd reference of the same rounded operands.

On CPU, a small emulator stands in for Liger's storage behaviour (where and in
which dtype it rounds); the CUDA test runs the real Liger kernel through
``MiniPLE._liger_linear_ce`` under the A11 settings.
"""

import sys
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import model as model_module
from fp16_accum import fp16_accumulation_context
from liger_head import (
    LIGER_FP16_MODES,
    liger_head_loss,
    validate_liger_fp16_mode,
)
from model import MiniPLE, MiniPLEConfig

LIGER_CUDA = torch.cuda.is_available() and model_module._LIGER_AVAILABLE
TOKENS = 20 * 2048  # reference micro_batch x seq_len: Liger's mean divisor
GRAD_ACCUM = 4
LOSS_SCALE = 65536.0  # GradScaler's default initial scale
CHUNK_ROWS = 4096


def tiny_config(**overrides):
    values = {
        "vocab_size": 32,
        "max_seq_len": 8,
        "n_layers": 1,
        "d_model": 8,
        "d_ff": 16,
        "n_heads": 2,
        "n_kv_heads": 1,
        "head_dim": 4,
        "local_window": 4,
        "attention_pattern": "G",
        "ple_dim": 4,
        "attn_backend": "sdpa",
        "loss_backend": "liger",
    }
    values.update(overrides)
    return MiniPLEConfig(**values)


def rel_err(value, reference):
    value = value.double()
    return ((value - reference).norm() / reference.norm()).item()


class _LigerStorageEmulator(torch.autograd.Function):
    """CPU stand-in for where Liger's fused linear+CE rounds (liger_kernel 0.8.4).

    Logits are rounded to the hidden (autocast) dtype; the logits gradient is
    computed in the forward and stored in that dtype; grad_input is stored in
    the hidden dtype and grad_weight is accumulated per chunk in the weight
    dtype; backward multiplies the stored gradients by grad_output and rounds
    them back to their storage dtype.
    """

    @staticmethod
    def forward(ctx, hidden, weight, targets, reduction):
        with torch.autocast("cpu", enabled=False):
            count = targets.numel()
            w_op = weight.to(hidden.dtype).double()
            grad_input = torch.empty_like(hidden)
            grad_weight = torch.zeros_like(weight)
            loss = torch.zeros((), dtype=torch.float64)
            for start in range(0, count, CHUNK_ROWS):
                h = hidden[start : start + CHUNK_ROWS].double()
                y = targets[start : start + CHUNK_ROWS]
                rows = torch.arange(y.numel())
                logits = (h @ w_op.t()).to(hidden.dtype).double()
                log_p = logits.log_softmax(-1)
                loss -= log_p[rows, y].sum()
                grad = log_p.exp()
                grad[rows, y] -= 1.0
                if reduction == "mean":
                    grad /= count
                grad = grad.to(hidden.dtype).double()
                grad_input[start : start + y.numel()] = grad @ w_op
                grad_weight = (grad_weight.double() + grad.t() @ h).to(weight.dtype)
            if reduction == "mean":
                loss /= count
        ctx.save_for_backward(grad_input, grad_weight)
        return loss.float()

    @staticmethod
    def backward(ctx, grad_output):
        grad_input, grad_weight = ctx.saved_tensors
        scale = grad_output.double()
        return (
            (grad_input.double() * scale).to(grad_input.dtype),
            (grad_weight.double() * scale).to(grad_weight.dtype),
            None,
            None,
        )


def emulated_liger(hidden, weight, targets, reduction="mean", chunk_mem_const=1):
    return _LigerStorageEmulator.apply(hidden, weight, targets, reduction)


def head_problem(vocab, d_model, device="cpu"):
    """FP32 leaves, RMS-normalised hidden rows and targets in the first half
    of the vocabulary, so the second half of the rows are never a target."""
    generator = torch.Generator(device=device).manual_seed(0)
    hidden = torch.randn(TOKENS, d_model, device=device, generator=generator)
    weight = 0.02 * torch.randn(vocab, d_model, device=device, generator=generator)
    targets = torch.randint(
        0, vocab // 2, (TOKENS,), device=device, generator=generator
    )
    return hidden.requires_grad_(True), weight.requires_grad_(True), targets


def reference_grads(hidden16, weight, targets):
    """Unfused FP64 mean CE and gradients of the FP16-rounded operands."""
    h = hidden16.detach().double().requires_grad_(True)
    w = weight.detach().to(torch.float16).double().requires_grad_(True)
    total = 0.0
    for start in range(0, targets.numel(), CHUNK_ROWS):
        rows = slice(start, start + CHUNK_ROWS)
        loss = F.cross_entropy(h[rows] @ w.t(), targets[rows], reduction="sum")
        loss = loss / targets.numel()
        loss.backward()
        total += loss.item()
    return total, h.grad, w.grad


def scaled_backward(loss, hidden_leaf, weight_leaf):
    """GradScaler-style backward of one microbatch; returns unscaled grads."""
    (loss / GRAD_ACCUM * LOSS_SCALE).backward()
    unscale = GRAD_ACCUM / LOSS_SCALE
    return hidden_leaf.grad * unscale, weight_leaf.grad * unscale


class ValidationTests(unittest.TestCase):
    def test_parser_choices_match_the_module(self):
        source = (ROOT / "train.py").read_text()
        self.assertIn('"--liger-fp16-mode", choices=("default", "sum", "bf16")', source)
        self.assertEqual(LIGER_FP16_MODES, ("default", "sum", "bf16"))

    def test_non_default_modes_need_fp16(self):
        for mode in ("sum", "bf16"):
            validate_liger_fp16_mode(mode, torch.float16)
            for dtype in (torch.bfloat16, torch.float32):
                with (
                    self.subTest(mode=mode, dtype=dtype),
                    self.assertRaises(ValueError),
                ):
                    validate_liger_fp16_mode(mode, dtype)

    def test_default_is_allowed_with_any_dtype(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            validate_liger_fp16_mode("default", dtype)

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_liger_fp16_mode("mean", torch.float16)
        with self.assertRaises(ValueError):
            liger_head_loss(
                Mock(),
                torch.zeros(2, 4),
                torch.zeros(3, 4),
                torch.zeros(2, dtype=torch.long),
                mode="default",
                chunk_mem_const=1,
            )


class DispatchTests(unittest.TestCase):
    def test_sum_mode_divides_the_sum_by_the_counted_tokens(self):
        liger_fn = Mock(return_value=torch.tensor(12.0))
        hidden, weight = torch.zeros(6, 4), torch.zeros(5, 4)
        # Two ignored targets, as Liger's mean excludes them from its divisor.
        targets = torch.tensor([0, 1, -100, 2, -100, 3])
        loss = liger_head_loss(
            liger_fn, hidden, weight, targets, mode="sum", chunk_mem_const=8
        )
        self.assertEqual(loss.item(), 3.0)
        self.assertEqual(
            liger_fn.call_args.kwargs, {"reduction": "sum", "chunk_mem_const": 8}
        )

    def test_bf16_mode_casts_fp16_operands_and_keeps_fp32_weights(self):
        seen = []

        def liger_fn(hidden, weight, targets, chunk_mem_const):
            seen.append(
                (
                    hidden.dtype,
                    weight.dtype,
                    torch.is_autocast_enabled("cpu"),
                    torch.get_autocast_dtype("cpu"),
                    chunk_mem_const,
                )
            )
            return torch.zeros(())

        hidden = torch.zeros(2, 4, dtype=torch.float16)
        targets = torch.zeros(2, dtype=torch.long)
        for weight_dtype in (torch.float16, torch.float32):
            weight = torch.zeros(3, 4, dtype=weight_dtype)
            liger_head_loss(
                liger_fn, hidden, weight, targets, mode="bf16", chunk_mem_const=2
            )
        bf16 = torch.bfloat16
        self.assertEqual(
            seen,
            [
                (bf16, bf16, True, bf16, 2),
                (bf16, torch.float32, True, bf16, 2),
            ],
        )


class _ModuleStub(torch.nn.Module):
    def forward(self, weight, hidden, targets):
        return "module"


class ModelHookTests(unittest.TestCase):
    def call(self, mode, training):
        model = MiniPLE(tiny_config(liger_fp16_mode=mode))
        # With Liger installed, _liger_ce is a child module (same rules as on GPU).
        model._liger_ce = torch.nn.Identity()
        model._liger_ce = _ModuleStub()
        functional = Mock(return_value=torch.tensor(8.0))
        weight, hidden = torch.zeros(32, 8), torch.zeros(4, 8)
        targets = torch.zeros(4, dtype=torch.long)
        model.train(training)
        with patch("model.liger_fused_linear_cross_entropy", functional):
            result = model._liger_linear_ce(weight, hidden, targets)
        return result, functional

    def test_default_keeps_the_reference_call(self):
        result, functional = self.call("default", training=True)
        self.assertEqual(result, "module")
        functional.assert_not_called()

    def test_sum_mode_is_used_in_training(self):
        result, functional = self.call("sum", training=True)
        self.assertEqual(result.item(), 2.0)
        self.assertEqual(functional.call_args.kwargs["reduction"], "sum")

    def test_validation_keeps_the_reference_call(self):
        for mode in ("sum", "bf16"):
            with self.subTest(mode=mode):
                result, functional = self.call(mode, training=False)
                self.assertEqual(result, "module")
                functional.assert_not_called()

    def test_config_rejects_unknown_modes(self):
        with self.assertRaises(ValueError):
            tiny_config(liger_fp16_mode="mean").validate()

    def test_old_checkpoint_configs_load_with_the_reference_mode(self):
        config = asdict(tiny_config())
        del config["liger_fp16_mode"]
        self.assertEqual(
            MiniPLEConfig.from_checkpoint(config).liger_fp16_mode, "default"
        )


class EmulatedRealisticTokenCountTests(unittest.TestCase):
    """N = 40,960 on CPU with the Liger storage emulator."""

    VOCAB, D_MODEL = 2048, 32

    def run_head(self, mode, weight_dtype):
        hidden_leaf, weight_leaf, targets = head_problem(self.VOCAB, self.D_MODEL)
        hidden = hidden_leaf.half()
        weight = weight_leaf.half() if weight_dtype == torch.float16 else weight_leaf
        if mode == "default":
            loss = emulated_liger(hidden, weight, targets)
        else:
            loss = liger_head_loss(
                emulated_liger, hidden, weight, targets, mode=mode, chunk_mem_const=1
            )
        grad_h, grad_w = scaled_backward(loss, hidden_leaf, weight_leaf)
        ref_loss, ref_h, ref_w = reference_grads(hidden, weight_leaf, targets)
        return loss.item(), ref_loss, grad_h, ref_h, grad_w, ref_w

    def errors(self, mode, weight_dtype):
        loss, ref_loss, grad_h, ref_h, grad_w, ref_w = self.run_head(mode, weight_dtype)
        # The forward loss does not depend on the mode (FP16 logits rounding only).
        self.assertAlmostEqual(loss, ref_loss, delta=1e-3)
        non_target = slice(self.VOCAB // 2, None)
        return {
            "weight": rel_err(grad_w, ref_w),
            "non_target_rows": rel_err(grad_w[non_target], ref_w[non_target]),
            "hidden": rel_err(grad_h, ref_h),
        }

    def test_default_mean_mode_flushes_the_non_target_gradient(self):
        # p is about 1/2048 < 1.2e-3 everywhere, so p / N rounds to zero in FP16.
        for weight_dtype in (torch.float16, torch.float32):
            with self.subTest(weight_dtype=weight_dtype):
                errors = self.errors("default", weight_dtype)
                self.assertGreater(errors["non_target_rows"], 0.9)

    def test_fixed_modes_match_the_fp64_reference(self):
        # sum: FP16 storage, unit roundoff 4.9e-4 (stored gradient, per-chunk dW
        # rounding, grad_output multiply): 5e-3 allows about 10 roundoffs.
        # bf16: unit roundoff 3.9e-3 plus BF16 rounding of the operands: 2e-2.
        # The default mode's non-target error is about 1.
        for mode, tolerance in (("sum", 5e-3), ("bf16", 2e-2)):
            for weight_dtype in (torch.float16, torch.float32):
                with self.subTest(mode=mode, weight_dtype=weight_dtype):
                    errors = self.errors(mode, weight_dtype)
                    for name, value in errors.items():
                        self.assertLess(value, tolerance, name)


@unittest.skipUnless(LIGER_CUDA, "needs CUDA and Liger Kernel")
class LigerCudaRealisticTokenCountTests(unittest.TestCase):
    """Real Liger at N = 40,960, P = 10,240, d = 640 under the A11 settings."""

    VOCAB, D_MODEL = 10_240, 640

    def run_head(self, mode, weight_dtype):
        torch.manual_seed(0)
        model = MiniPLE(
            tiny_config(
                vocab_size=self.VOCAB,
                d_model=self.D_MODEL,
                liger_chunk_mem_const=8,
                liger_fp16_mode=mode,
            )
        ).cuda()
        model.train()
        hidden_leaf, weight_leaf, targets = head_problem(
            self.VOCAB, self.D_MODEL, device="cuda"
        )
        hidden = hidden_leaf.half()
        # Sampled path (rows cast to FP16) or full-vocabulary/FP32-rows path.
        weight = weight_leaf.half() if weight_dtype == torch.float16 else weight_leaf
        with (
            fp16_accumulation_context(True),
            torch.autocast("cuda", dtype=torch.float16),
        ):
            loss = model._liger_linear_ce(weight, hidden, targets)
        grad_h, grad_w = scaled_backward(loss, hidden_leaf, weight_leaf)
        self.assertTrue(torch.isfinite(grad_h).all() and torch.isfinite(grad_w).all())
        ref_loss, ref_h, ref_w = reference_grads(hidden, weight_leaf, targets)
        self.assertAlmostEqual(loss.item(), ref_loss, delta=2e-3)
        non_target = slice(self.VOCAB // 2, None)
        return {
            "weight": rel_err(grad_w, ref_w),
            "non_target_rows": rel_err(grad_w[non_target], ref_w[non_target]),
            "hidden": rel_err(grad_h, ref_h),
        }

    def test_default_mean_mode_flushes_the_non_target_gradient(self):
        for weight_dtype in (torch.float16, torch.float32):
            with self.subTest(weight_dtype=weight_dtype):
                errors = self.run_head("default", weight_dtype)
                self.assertGreater(errors["non_target_rows"], 0.5)

    def test_fixed_modes_match_the_fp64_reference(self):
        # FP16-accumulated weight-gradient GEMMs at K = 40,960 measured up to
        # 1.05e-2 relative Frobenius error (ledger rows 66 and 71); BF16 long-K
        # cuBLAS 3-4e-3. 3e-2 allows about 3x the worst measured GEMM error and
        # is still far below the default mode's non-target error (about 1).
        for mode in ("sum", "bf16"):
            for weight_dtype in (torch.float16, torch.float32):
                with self.subTest(mode=mode, weight_dtype=weight_dtype):
                    errors = self.run_head(mode, weight_dtype)
                    for name, value in errors.items():
                        self.assertLess(value, 3e-2, name)


if __name__ == "__main__":
    unittest.main()
