"""Checks for scripts/gemm_precision.py (helpers on CPU, kernels on CUDA)."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import gemm_precision
import microbench

CUDA_TRITON = torch.cuda.is_available() and bool(importlib.util.find_spec("triton"))


class HelperTests(unittest.TestCase):
    def test_shapes_are_the_mlp_gemms_with_k_equal_rows_for_weight_grads(self):
        shapes = gemm_precision.gemm_shapes(rows=40960, d_model=640, d_ff=3072)
        self.assertEqual(shapes["fc1_da"], (40960, 640, 3072, False))
        self.assertEqual(shapes["fc2_dx"], (40960, 3072, 640, False))
        self.assertEqual(shapes["dW2"], (640, 40960, 3072, True))
        self.assertEqual(shapes["dW1"], (3072, 40960, 640, True))
        # Every MLP shape is 2·M·N·K = 161.06 GFLOP, like the trace's templates.
        for name in ("fc1_da", "fc2_dx", "dW2", "dW1"):
            m, k, n, _ = shapes[name]
            self.assertEqual(2 * m * n * k, 161_061_273_600)

    def test_available_modes_drop_what_the_environment_lacks(self):
        everything = gemm_precision.available_modes(True, True)
        self.assertEqual(everything, list(gemm_precision.MODES))
        no_flag = gemm_precision.available_modes(False, True)
        self.assertNotIn("fp16_fp16acc_cublas", no_flag)
        self.assertIn("fp16_fp16acc_triton", no_flag)
        self.assertIn("fp16_fp16acc_p4_triton", no_flag)
        self.assertIn("fp16_fp16acc_p8_triton", no_flag)
        no_triton = gemm_precision.available_modes(True, False)
        self.assertTrue(all(m.endswith("cublas") for m in no_triton))

    def test_error_stats_against_hand_computed_values(self):
        ref = torch.full((2, 2), 2.0, dtype=torch.float64)  # Frobenius norm 4
        out = ref.clone().float()
        out[0, 1] += 0.4
        stats = gemm_precision.error_stats(out, ref)
        self.assertAlmostEqual(stats["rel_fro"], 0.1, places=6)
        self.assertAlmostEqual(stats["max_abs"], 0.4, places=6)
        self.assertAlmostEqual(stats["max_abs_over_ref_max"], 0.2, places=6)
        self.assertEqual(stats["nonfinite"], 0)
        out[1, 1] = float("inf")
        self.assertEqual(gemm_precision.error_stats(out, ref)["nonfinite"], 1)

    def test_inputs_have_the_requested_layout_and_unit_output_scale(self):
        a, b = gemm_precision.make_inputs(64, 512, 32, True, "cpu", seed=1)
        self.assertEqual(tuple(a.shape), (64, 512))
        self.assertEqual(a.stride(), (1, 64))  # a transposed view, as X.T
        out = a @ b
        self.assertLess(abs(out.std().item() - 1.0), 0.1)
        a2, _ = gemm_precision.make_inputs(64, 512, 32, False, "cpu", seed=1)
        self.assertTrue(a2.is_contiguous())

    def test_cublas_flag_is_restored_after_the_call(self):
        matmul = torch.backends.cuda.matmul
        if not hasattr(matmul, "allow_fp16_accumulation"):
            self.skipTest("this torch has no allow_fp16_accumulation")
        before = matmul.allow_fp16_accumulation
        a = torch.randn(4, 4)
        gemm_precision.cublas_mm(a, a, fp16_acc=True)  # CPU: the flag is inert
        self.assertEqual(matmul.allow_fp16_accumulation, before)

    def test_fp16_accumulator_needs_fp16_inputs(self):
        if gemm_precision.triton is None:
            self.skipTest("Triton is not installed")
        a = torch.randn(4, 4).bfloat16()
        with self.assertRaises(ValueError):
            gemm_precision.triton_mm(a, a, fp16_acc=True)
        with self.assertRaises(ValueError):
            gemm_precision.triton_mm(
                a.half(), a.half(), fp16_acc=False, promote_every=4
            )

    def test_case_is_selectable(self):
        args = microbench.parse_args(["--case", "gemm-precision", "--out", "x.json"])
        self.assertEqual(args.case, "gemm-precision")


INTERPRETER_SCRIPT = textwrap.dedent(
    """
    import json, sys, torch, triton
    sys.path.insert(0, sys.argv[1])
    import gemm_precision as gp

    kernel = gp._mm_kernel.fn  # the autotuner cannot benchmark in the interpreter
    result = []
    for m, k, n, transposed in ((37, 70, 45, False), (64, 96, 33, True)):
        a32, b32 = gp.make_inputs(m, k, n, transposed, "cpu", seed=1)
        a, b = a32.half(), b32.half()
        ref = a.double() @ b.double()
        rounded = gp.error_stats((a.float() @ b.float()).half(), ref)["rel_fro"]
        for acc, promote in ((False, 0), (True, 0)):
            c = torch.empty((m, n), dtype=a.dtype)
            grid = (triton.cdiv(m, 16) * triton.cdiv(n, 16),)
            kernel[grid](
                a, b, c, m, n, k, a.stride(0), a.stride(1), b.stride(0),
                b.stride(1), c.stride(0), c.stride(1), FP16_ACC=acc,
                PROMOTE_EVERY=promote,
                BLOCK_M=16, BLOCK_N=16, BLOCK_K=16, GROUP_M=2,
            )
            error = gp.error_stats(c, ref)["rel_fro"]
            result.append({"acc16": acc, "promote": promote, "error": error, "rounded": rounded})
    a32, b32 = gp.make_inputs(32, 256, 32, True, "cpu", seed=2)
    a, b = a32.half(), b32.half()
    ref = a.double() @ b.double()
    errs = {}
    for promote in (0, 4):
        c = torch.empty((32, 32), dtype=a.dtype)
        grid = (triton.cdiv(32, 16) * triton.cdiv(32, 16),)
        kernel[grid](
            a, b, c, 32, 32, 256, a.stride(0), a.stride(1), b.stride(0),
            b.stride(1), c.stride(0), c.stride(1), FP16_ACC=True,
            PROMOTE_EVERY=promote,
            BLOCK_M=16, BLOCK_N=16, BLOCK_K=16, GROUP_M=2,
        )
        errs[str(promote)] = gp.error_stats(c, ref)["rel_fro"]
    print(json.dumps({"cases": result, "periodic": errs}))
    """
)


@unittest.skipUnless(importlib.util.find_spec("triton"), "Triton is not installed")
@unittest.skipIf(torch.cuda.is_available(), "the CUDA tests check the real kernel")
class TritonInterpreterTests(unittest.TestCase):
    def test_kernel_masks_layouts_and_both_accumulators(self):
        # Odd sizes exercise the masks; one case reads A transposed (X.T).
        env = {**os.environ, "TRITON_INTERPRET": "1"}
        run = subprocess.run(
            [sys.executable, "-c", INTERPRETER_SCRIPT, str(ROOT / "scripts")],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])
        payload = json.loads(run.stdout.strip().splitlines()[-1])
        for case in payload["cases"]:
            if case["acc16"]:
                # FP16 accumulation: larger error than one final rounding.
                self.assertGreater(case["error"], case["rounded"])
                self.assertLess(case["error"], 10 * case["rounded"])
            else:
                # FP32 accumulation: the error of an FP32 product rounded once.
                self.assertLess(abs(case["error"] - case["rounded"]), 1e-6)
        self.assertLess(payload["periodic"]["4"], payload["periodic"]["0"])


@unittest.skipUnless(CUDA_TRITON, "needs CUDA and Triton")
class CudaTests(unittest.TestCase):
    def test_triton_gemm_matches_fp64_and_fp16_accumulation_costs_accuracy(self):
        a32, b32 = gemm_precision.make_inputs(512, 4096, 384, True, "cuda", seed=3)
        a, b = a32.half(), b32.half()
        ref = a.double() @ b.double()
        fp32 = gemm_precision.error_stats(gemm_precision.triton_mm(a, b, False), ref)
        fp16 = gemm_precision.error_stats(gemm_precision.triton_mm(a, b, True), ref)
        cublas = gemm_precision.error_stats(torch.mm(a, b), ref)
        # FP32 accumulation: only the final rounding to FP16 (≈ 2^-11 relative).
        self.assertLess(fp32["rel_fro"], 1e-3)
        self.assertLess(fp32["rel_fro"], 2 * cublas["rel_fro"] + 1e-6)
        # Summing 4,096 products in FP16 must be measurably worse, but finite.
        self.assertGreater(fp16["rel_fro"], fp32["rel_fro"])
        self.assertEqual(fp16["nonfinite"], 0)

    def test_case_runs_and_records_time_and_error_per_arm(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "bench.json"
            argv = [
                "--case", "gemm-precision", "--rows", "1024", "--warmup", "1",
                "--rounds", "2", "--iters-per-round", "1", "--out", str(out),
            ]  # fmt: skip
            self.assertEqual(microbench.main(argv), 0)
            record = json.loads(out.read_text())
        self.assertEqual(set(record["arms"]), set(record["errors"]))
        self.assertIn("dW1_fp16_fp16acc_triton", record["arms"])
        for name, error in record["errors"].items():
            self.assertEqual(error["nonfinite"], 0, name)
            self.assertGreater(record["arms"][name]["tflops"], 0, name)


if __name__ == "__main__":
    unittest.main()
