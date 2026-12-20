"""CPU tests for scripts/check_step2a_speed.py on a synthetic suite directory."""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_step2a_speed as report

TOKENS = 163_840
CONTROL_S = {10_240: 1.43, 14_336: 1.46, 32_768: 1.63}


def width_at(step: int) -> int:
    return 10_240 if step <= 60 else 14_336 if step <= 80 else 32_768


def write_arm(directory: Path, factor: float, loss_shift: float = 0.0, skip=False):
    directory.mkdir(parents=True)
    rows = [
        {
            "event": "start",
            "time_unix": 1000.0,
            "schedule": {"tokens_per_step": TOKENS},
        }
    ]
    now = 1150.0
    for step in [1, *range(10, 121, 10)]:
        width = width_at(step)
        seconds = CONTROL_S[width] * factor
        now += seconds * (1 if step == 1 else 10)
        rows.append(
            {
                "event": "train",
                "time_unix": now,
                "step": step,
                "loss": 9.0 - step / 100 + loss_shift,
                "grad_norm": None if skip and step == 50 else 1.0,
                "tokens_per_second": TOKENS / seconds,
                "candidate_min": width,
                "candidate_max": width,
            }
        )
        if step % 40 == 0:
            rows.append({"event": "validation", "step": step, "loss": 11.0})
    (directory / "metrics.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n"
    )


def write_trace(directory: Path, kernels: dict):
    directory.mkdir(parents=True)
    events = [
        {"cat": "kernel", "name": name, "dur": dur * 1000 * 3}
        for name, dur in kernels.items()
    ]
    (directory / "trace_steps_21-23.json").write_text(
        json.dumps({"traceEvents": events})
    )


def write_json(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def build_suite(root: Path, m1_loss_shift: float = 0.0):
    (root / "gpu_unit_tests").mkdir(parents=True)
    (root / "gpu_unit_tests" / "unittest.log").write_text(
        "test_x ... ok\n\n----\nRan 300 tests in 99.0s\n\nOK (skipped=8)\n"
    )
    factors = {"ctl": (1.0, 1.002), "m1": (0.95, 0.951), "n2a": (0.999, 1.001)}
    factors["comb"] = (0.94, 0.941)
    for arm, (first, second) in factors.items():
        shift = m1_loss_shift if arm == "m1" else 0.0
        write_arm(root / f"k_{arm}_1", first, shift)
        write_arm(root / f"k_{arm}_2", second, shift)
    write_trace(
        root / "t_ctl_trace",
        {
            "triton_poi_fused__to_copy_pow_relu_12": 42.9,
            "triton_poi_fused__to_copy_mul_pow_relu_threshold_backward_9": 64.0,
            "ampere_h16816gemm_256x128_ldg8_stages_32x3_tn": 800.0,
            "triton_poi_fused_add_17": 11.2,
        },
    )
    write_trace(
        root / "t_cand_trace",
        {
            "_relu2_gemm_kernel_0": 1.0,
            "_relu2_gemm_kernel_1": 1.0,
            "ampere_h16816gemm_256x128_ldg8_stages_32x3_tn": 760.0,
        },
    )
    write_json(
        root / "b_mlp" / "microbench.json",
        {
            "arms": {
                "fwdbwd_reference": {"median_ms": 16.0},
                "fwdbwd_fused_fp16acc": {"median_ms": 15.0},
            }
        },
    )
    for name in ("e_compiled_eval_ref", "e_compiled_eval_smoke"):
        write_json(
            root / name / "compiled_eval.json",
            {"compiled_minus_eager": 1e-6, "within_tolerance": True},
        )


class ReportTests(unittest.TestCase):
    def test_decisions_on_a_synthetic_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_suite(root)
            markdown, summary = report.build_report(root)
        self.assertTrue(summary["unit_tests"]["passed"])
        self.assertEqual(summary["unit_tests"]["skipped"], 8)
        decisions = summary["decisions"]
        self.assertEqual(decisions["m1"], "KEEP")
        self.assertEqual(decisions["comb"], "KEEP")
        self.assertIn("faster_beyond_spread", decisions["n2a"])
        self.assertEqual(decisions["compiled_eval"], "KEEP")
        m1 = summary["abba"]["arms"]["m1"]["phases"]["P=10,240"]
        self.assertAlmostEqual(m1["speedup"], 1.001 / 0.9505, places=6)
        mlp = summary["microbench"]["mlp_fwdbwd"]
        self.assertAlmostEqual(mlp["delta_ms_per_update"], -72.0)
        ctl = summary["traces"]["t_ctl_trace"]["ms_per_update"]
        cand = summary["traces"]["t_cand_trace"]["ms_per_update"]
        self.assertAlmostEqual(ctl["relu2_elementwise"], 106.9, places=6)
        self.assertAlmostEqual(ctl["residual_add"], 11.2, places=6)
        self.assertEqual(cand["relu2_elementwise"], 0.0)
        self.assertAlmostEqual(cand["m1_triton_gemm"], 2.0, places=6)
        self.assertIn("## Decisions", markdown)

    def test_loss_drift_rejects_the_arm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_suite(root, m1_loss_shift=0.01)
            _, summary = report.build_report(root)
        self.assertIn("loss_neutral", summary["decisions"]["m1"])

    def test_failed_unit_tests_reject_everything(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_suite(root)
            (root / "gpu_unit_tests" / "unittest.log").write_text(
                "Ran 300 tests in 99.0s\n\nFAILED (failures=1)\n"
            )
            _, summary = report.build_report(root)
        for name in ("m1", "comb", "compiled_eval"):
            self.assertTrue(summary["decisions"][name].startswith("REJECT"), name)

    def test_arms_absent_from_the_plan_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_suite(root)
            for arm in ("n2a", "comb"):
                for index in (1, 2):
                    shutil.rmtree(root / f"k_{arm}_{index}")
            _, summary = report.build_report(root)
        self.assertEqual(set(summary["abba"]["arms"]), {"m1"})
        self.assertEqual(summary["decisions"]["m1"], "KEEP")
        self.assertNotIn("n2a", summary["decisions"])

    def test_missing_suite_outputs_are_not_resolved(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, summary = report.build_report(Path(tmp))
        self.assertFalse(summary["unit_tests"]["present"])
        self.assertFalse(summary["abba"]["present"])
        self.assertTrue(summary["decisions"]["compiled_eval"].startswith("NOT"))


if __name__ == "__main__":
    unittest.main()
