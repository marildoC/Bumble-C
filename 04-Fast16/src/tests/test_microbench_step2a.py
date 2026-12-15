"""Tests for scripts/microbench_step2a.py (CPU: arguments; CUDA: each case runs)."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import microbench_step2a

SCRIPT = ROOT / "scripts" / "microbench_step2a.py"

CUDA_TRITON = torch.cuda.is_available() and bool(importlib.util.find_spec("triton"))
LIGER = bool(importlib.util.find_spec("liger_kernel"))


class ArgumentTests(unittest.TestCase):
    def test_every_case_is_selectable_and_registered(self):
        self.assertEqual(
            set(microbench_step2a.CASES), set(microbench_step2a.CASE_NAMES)
        )
        for case in microbench_step2a.CASE_NAMES:
            args = microbench_step2a.parse_args(["--case", case, "--out", "o.json"])
            self.assertEqual(args.case, case)
        args = microbench_step2a.parse_args(["--case", "mlp", "--out", "o.json"])
        self.assertEqual((args.rows, args.chunk_mem_const), (40960, 8))

    def test_tile_names_are_unique(self):
        import fp16_mlp

        configs = (*fp16_mlp.AUTOTUNE_CONFIGS, *microbench_step2a.EXTRA_TILE_CONFIGS)
        names = [microbench_step2a.tile_name(c) for c in configs]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(names[0], "BM256_BN128_BK32_s3_w8")

    def test_relative_difference(self):
        ref = torch.tensor([1.0, -4.0])
        got = torch.tensor([1.5, -4.0])
        self.assertAlmostEqual(
            microbench_step2a.max_relative_difference(got, ref), 0.125
        )

    def test_output_path_must_be_fresh(self):
        with tempfile.NamedTemporaryFile() as existing, self.assertRaises(SystemExit):
            microbench_step2a.main(["--case", "mlp", "--out", existing.name])


@unittest.skipUnless(CUDA_TRITON, "needs CUDA and Triton")
class CaseCudaTests(unittest.TestCase):
    """Each case runs as the suite runs it: a fresh process (ledger row 82).

    In row 82 the in-process run of the mlp case crashed the Gate 0 process
    (exit -11, no Python traceback) after ~300 earlier tests had compiled in it,
    while the same script in its own process succeeded at the full size. A
    subprocess with faulthandler isolates the case and reports its stack.
    """

    SMALL = ("--rows", "4096", "--compile-mode", "default")

    def run_case(self, case, *extra):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "bench.json"
            argv = [
                "--case", case, "--warmup", "1", "--rounds", "2",
                "--iters-per-round", "1", "--out", str(out), *extra,
            ]  # fmt: skip
            result = subprocess.run(
                [sys.executable, "-X", "faulthandler", str(SCRIPT), *argv],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-4000:])
            return json.loads(out.read_text())

    def test_mlp_case(self):
        # The suite's own settings (40,960 rows, max-autotune): the configuration
        # that step b_mlp ran without error in row 82.
        record = self.run_case("mlp")
        self.assertIn("fwdbwd_fused_fp16acc", record["arms"])
        self.assertIn("da_relu2_grad_kernel", record["arms"])
        differences = record["facts"]["max_relative_difference_vs_reference"]
        for name, value in differences.items():
            self.assertLess(value, 2**-4, name)

    def test_norm_case(self):
        record = self.run_case("norm", *self.SMALL)
        self.assertEqual(
            set(record["arms"]), {"fwdbwd_reference", "fwdbwd_n1", "fwdbwd_n2a"}
        )

    def test_mlp_tiles_case(self):
        record = self.run_case("mlp-tiles", "--rows", "4096")
        self.assertIn("cublas_fc1_gemm_only", record["arms"])
        self.assertIn("fwd_BM128_BN128_BK32_s4_w4", record["arms"])
        self.assertIn("bwd_BM128_BN128_BK32_s4_w4", record["arms"])
        self.assertIn("autotuner_choice", record["facts"])

    @unittest.skipUnless(LIGER, "needs Liger Kernel")
    def test_loss_head_case(self):
        record = self.run_case("loss-head", "--widths", "1024", "32768", *self.SMALL)
        self.assertEqual(len(record["arms"]), 2 * len(microbench_step2a.HEAD_MODES))


if __name__ == "__main__":
    unittest.main()
