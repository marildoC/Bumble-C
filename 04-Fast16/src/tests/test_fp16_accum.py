"""CPU tests for fp16_accum.py (Track C A11) and train.py --fp16-accum wiring."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fp16_accum import (
    fp16_accumulation_context,
    fp16_accumulation_disabled,
    fp16_accumulation_disabled_for_mixed_dtypes,
    validate_fp16_accum,
)
from model import _LIGER_AVAILABLE, MiniPLE, MiniPLEConfig
from train import parse_args


class FP16AccumTests(unittest.TestCase):
    def test_validate_rejects_non_fp16_dtype(self):
        validate_fp16_accum(False, torch.bfloat16, torch.device("cpu"))
        validate_fp16_accum(True, torch.float16, torch.device("cpu"))
        validate_fp16_accum(True, torch.float16, torch.device("cpu"), mode="forward")
        for bad in (torch.bfloat16, torch.float32):
            with self.assertRaises(ValueError):
                validate_fp16_accum(True, bad, torch.device("cpu"))
        with self.assertRaises(ValueError):
            validate_fp16_accum(True, torch.float16, torch.device("cpu"), mode="bad")

    def test_context_sets_and_restores_flags_on_normal_and_error_exit(self):
        matmul = SimpleNamespace(allow_fp16_accumulation=False)
        inductor = SimpleNamespace(max_autotune_gemm_backends="ATEN,TRITON")

        with fp16_accumulation_context(
            True, matmul_backend=matmul, inductor_config=inductor
        ):
            self.assertTrue(matmul.allow_fp16_accumulation)
            self.assertEqual(inductor.max_autotune_gemm_backends, "ATEN")
        self.assertFalse(matmul.allow_fp16_accumulation)
        self.assertEqual(inductor.max_autotune_gemm_backends, "ATEN,TRITON")

        with (
            self.assertRaises(RuntimeError),
            fp16_accumulation_context(
                True, matmul_backend=matmul, inductor_config=inductor
            ),
        ):
            self.assertTrue(matmul.allow_fp16_accumulation)
            raise RuntimeError("boom")
        self.assertFalse(matmul.allow_fp16_accumulation)
        self.assertEqual(inductor.max_autotune_gemm_backends, "ATEN,TRITON")

    def test_disabled_subcontext_temporarily_disables_and_restores(self):
        matmul = SimpleNamespace(allow_fp16_accumulation=True)
        with fp16_accumulation_disabled(matmul_backend=matmul):
            self.assertFalse(matmul.allow_fp16_accumulation)
        self.assertTrue(matmul.allow_fp16_accumulation)

        with (
            self.assertRaises(RuntimeError),
            fp16_accumulation_disabled(matmul_backend=matmul),
        ):
            self.assertFalse(matmul.allow_fp16_accumulation)
            raise RuntimeError("boom")
        self.assertTrue(matmul.allow_fp16_accumulation)

    def test_noop_when_disabled(self):
        matmul = SimpleNamespace(allow_fp16_accumulation=False)
        inductor = SimpleNamespace(max_autotune_gemm_backends="ATEN,TRITON")
        with fp16_accumulation_context(
            False, matmul_backend=matmul, inductor_config=inductor
        ):
            self.assertFalse(matmul.allow_fp16_accumulation)
            self.assertEqual(inductor.max_autotune_gemm_backends, "ATEN,TRITON")

    def test_train_cli_flag(self):
        with patch.object(sys, "argv", ["train.py", "--data-dir", "unused"]):
            default_args = parse_args()
        self.assertFalse(default_args.fp16_accum)
        with patch.object(
            sys,
            "argv",
            ["train.py", "--data-dir", "unused", "--dtype", "fp16", "--fp16-accum"],
        ):
            enabled_args = parse_args()
        self.assertTrue(enabled_args.fp16_accum)
        self.assertEqual(enabled_args.dtype, "fp16")
        self.assertEqual(enabled_args.fp16_accum_mode, "all")
        self.assertEqual(enabled_args.grad_scaler_init_scale, 65536.0)

        with patch.object(
            sys,
            "argv",
            [
                "train.py",
                "--data-dir",
                "unused",
                "--dtype",
                "fp16",
                "--fp16-accum",
                "--fp16-accum-mode",
                "forward",
                "--grad-scaler-init-scale",
                "256",
            ],
        ):
            diag_args = parse_args()
        self.assertEqual(diag_args.fp16_accum_mode, "forward")
        self.assertEqual(diag_args.grad_scaler_init_scale, 256.0)

    def test_disabled_for_mixed_dtypes_only_on_fp32_weight_fp16_hidden(self):
        matmul = SimpleNamespace(allow_fp16_accumulation=True)
        with fp16_accumulation_disabled_for_mixed_dtypes(
            torch.float32, torch.float16, matmul_backend=matmul
        ):
            self.assertFalse(matmul.allow_fp16_accumulation)
        self.assertTrue(matmul.allow_fp16_accumulation)

        with (
            self.assertRaises(RuntimeError),
            fp16_accumulation_disabled_for_mixed_dtypes(
                torch.float32, torch.float16, matmul_backend=matmul
            ),
        ):
            self.assertFalse(matmul.allow_fp16_accumulation)
            raise RuntimeError("boom")
        self.assertTrue(matmul.allow_fp16_accumulation)

        for w_dtype, h_dtype in (
            (torch.float16, torch.float16),
            (torch.float32, torch.bfloat16),
        ):
            with fp16_accumulation_disabled_for_mixed_dtypes(
                w_dtype, h_dtype, matmul_backend=matmul
            ):
                self.assertTrue(matmul.allow_fp16_accumulation)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class FP16AccumCudaTests(unittest.TestCase):
    def test_cuda_fp16_accum_context_and_disabled_subcontext(self):
        a = torch.randn((32, 64), device="cuda", dtype=torch.float16)
        b = torch.randn((64, 32), device="cuda", dtype=torch.float16)
        orig_acc = torch.backends.cuda.matmul.allow_fp16_accumulation
        with fp16_accumulation_context(True):
            self.assertTrue(torch.backends.cuda.matmul.allow_fp16_accumulation)
            out_acc = a @ b
            self.assertTrue(torch.isfinite(out_acc).all().item())
            with fp16_accumulation_disabled():
                self.assertFalse(torch.backends.cuda.matmul.allow_fp16_accumulation)
                out_eval = a @ b
                self.assertTrue(torch.isfinite(out_eval).all().item())
            self.assertTrue(torch.backends.cuda.matmul.allow_fp16_accumulation)
        self.assertEqual(torch.backends.cuda.matmul.allow_fp16_accumulation, orig_acc)

    def test_cuda_mixed_dtype_addmm_under_guard(self):
        if not _LIGER_AVAILABLE:
            self.skipTest("needs liger-kernel")
        cfg = MiniPLEConfig(
            n_layers=1,
            d_model=64,
            d_ff=128,
            n_heads=2,
            n_kv_heads=1,
            head_dim=32,
            attention_pattern="G",
            vocab_size=256,
            max_seq_len=32,
            ple_dim=16,
            loss_backend="liger",
            liger_chunk_mem_const=8,
        )
        model = MiniPLE(cfg).cuda().train()
        hidden = torch.randn(
            (32, 64), device="cuda", dtype=torch.float16, requires_grad=True
        )
        targets = torch.randint(0, 256, (32,), device="cuda", dtype=torch.long)
        with (
            fp16_accumulation_context(True),
            torch.amp.autocast("cuda", dtype=torch.float16),
        ):
            loss = model._liger_linear_ce(model.token_embedding.weight, hidden, targets)
            loss.backward()
            self.assertTrue(torch.backends.cuda.matmul.allow_fp16_accumulation)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertIsNotNone(model.token_embedding.weight.grad)
        self.assertTrue(torch.isfinite(model.token_embedding.weight.grad).all().item())
        self.assertIsNotNone(hidden.grad)
        self.assertTrue(torch.isfinite(hidden.grad).all().item())


if __name__ == "__main__":
    unittest.main()
