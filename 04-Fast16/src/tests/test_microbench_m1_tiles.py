"""Tests for scripts/microbench_m1_tiles.py (CPU: plan and helpers; CUDA: a run)."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import microbench_m1_tiles as bench

SCRIPT = ROOT / "scripts" / "microbench_m1_tiles.py"
CUDA_TRITON = torch.cuda.is_available() and bool(importlib.util.find_spec("triton"))


class PlanTests(unittest.TestCase):
    def test_plan_covers_both_directions_and_the_comparisons(self):
        plan = bench.arm_plan(40960)
        for direction in ("fwd", "bwd"):
            for name in (
                "cublas", "m1_op", "even_op", "m1_s4w4", "m1_s3w4", "even_s4w4",
                "even_s3w4", "plain_s4w4", "even_s4w4_G1", "even_s4w4_Gcol",
                "single_m1_op", "single_cublas",
            ):  # fmt: skip
                self.assertIn(f"{name}_{direction}", plan)
                self.assertEqual(plan[f"{name}_{direction}"]["direction"], direction)
        self.assertEqual(plan["even_s4w4_Gcol_fwd"]["config"]["GROUP_M"], 320)
        self.assertTrue(plan["single_m1_s4w4_bwd"]["single"])
        self.assertEqual(plan["single_m1_s4w4_bwd"]["config"]["num_stages"], 4)
        self.assertNotIn("single", plan["m1_s4w4_bwd"])

    def test_column_major_group(self):
        self.assertEqual(bench.column_major_group(40960), 320)
        self.assertEqual(bench.column_major_group(129), 2)

    def test_per_call(self):
        summary = {key: 10.0 for key in bench.TIMING_KEYS}
        summary.update(n=4, round_medians_ms=[10.0, 20.0])
        result = bench.per_call(summary, 10)
        self.assertEqual(result["median_ms"], 1.0)
        self.assertEqual(result["round_medians_ms"], [1.0, 2.0])
        self.assertEqual((result["n"], result["launches_per_sample"]), (4, 10))

    def test_repeat_calls(self):
        calls = []
        bench.repeat(lambda: calls.append(1), 3)()
        self.assertEqual(len(calls), 3)

    def test_autotuner_facts(self):
        tuner = types.SimpleNamespace(
            cache={(1, 2): "cfg"},
            configs_timings={"cfg": [1.0, 0.9, 1.1]},
            bench_time=0.5,
        )
        facts = bench.autotuner_facts(tuner)
        self.assertEqual(facts["choice"], {"(1, 2)": "cfg"})
        self.assertEqual(facts["configs_timings_ms"], {"cfg": [1.0, 0.9, 1.1]})
        self.assertEqual(bench.autotuner_facts(object())["choice"], {})

    def test_arguments(self):
        args = bench.parse_args(["--out", "o.json"])
        self.assertEqual((args.rows, args.inner), (40960, 10))
        with self.assertRaises(SystemExit):
            bench.parse_args(["--out", "o.json", "--rows", "100"])
        with tempfile.NamedTemporaryFile() as existing, self.assertRaises(SystemExit):
            bench.main(["--out", existing.name])


@unittest.skipUnless(CUDA_TRITON, "needs CUDA and Triton")
class CudaRunTests(unittest.TestCase):
    def test_small_run_in_a_fresh_process(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "bench.json"
            argv = [
                "--rows", "4096", "--inner", "2", "--warmup", "1", "--rounds", "2",
                "--iters-per-round", "1", "--out", str(out),
            ]  # fmt: skip
            result = subprocess.run(
                [sys.executable, "-X", "faulthandler", str(SCRIPT), *argv],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-3000:])
            record = json.loads(out.read_text())
        self.assertEqual(set(record["arms"]), set(bench.arm_plan(4096)))
        equal = record["facts"]["equal_outputs"]
        for key in ("even_s4w4_fwd_vs_m1_s4w4", "even_s3w4_bwd_vs_m1_s4w4"):
            self.assertTrue(equal[key], equal)
        self.assertTrue(record["facts"]["autotuners"]["even"]["choice"])


if __name__ == "__main__":
    unittest.main()
