"""CPU tests for scripts/analyze_3090_cal.py."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_3090_cal


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")


class Analyze3090CalTests(unittest.TestCase):
    def test_gemm_precision_speedup_and_a10g_ratio(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s3090 = root / "rtx3090_cal01"
            sa10g = root / "a10g_suite08_gemmprec"
            _write_json(
                s3090 / "g0_gemm_precision" / "microbench.json",
                {
                    "cublas_fp16_accumulation_available": True,
                    "shapes": {"fc1_da": [40960, 640, 3072, False]},
                    "arms": {
                        "fc1_da_bf16_fp32acc_cublas": {
                            "median_ms": 2.0,
                            "iqr_ms": 0.01,
                            "tflops": 80.0,
                        },
                        "fc1_da_bf16_fp32acc_triton": {
                            "median_ms": 2.0,
                            "iqr_ms": 0.01,
                            "tflops": 80.0,
                        },
                        "fc1_da_fp16_fp16acc_cublas": {
                            "median_ms": 1.0,
                            "iqr_ms": 0.01,
                            "tflops": 160.0,
                        },
                    },
                    "errors": {
                        "fc1_da_fp16_fp16acc_cublas": {
                            "rel_fro": 1e-3,
                            "max_abs": 1e-2,
                            "nonfinite": 0,
                        }
                    },
                },
            )
            _write_json(
                sa10g / "g0_gemm_precision" / "microbench.json",
                {
                    "arms": {
                        "fc1_da_fp16_fp16acc_cublas": {"median_ms": 2.5},
                    }
                },
            )
            res = analyze_3090_cal.analyze_gemm_precision(s3090, [sa10g])
            self.assertTrue(res["present"])
            fp16_row = next(
                r for r in res["rows"] if r["mode"] == "fp16_fp16acc_cublas"
            )
            self.assertAlmostEqual(fp16_row["speedup_vs_bf16_cublas"], 2.0)
            self.assertAlmostEqual(fp16_row["a10g_over_3090"], 2.5)

    def test_mirrored_pair_cancels_linear_drift_and_tags_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "rtx3090_cal01"
            # Linear drift across mirrored order: k_ref_1 (+0ms), k_a7b_1 (+10ms),
            # k_a7b_2 (+20ms), k_ref_2 (+30ms). True A7b effect = -100ms/step.
            # Pair means: ref = 1015ms, a7b = 915ms -> exact -100ms!
            arm_times_ms = {
                "k_ref_1": 1000.0,
                "k_a7b_1": 910.0,
                "k_a7b_2": 920.0,
                "k_ref_2": 1030.0,
            }
            for arm, step_ms in arm_times_ms.items():
                tps = 163840.0 / (step_ms / 1000.0)
                rows = [
                    {"event": "start", "schedule": {"tokens_per_step": 163840}},
                    {"event": "train", "step": 1, "tokens_per_second": 1000.0},
                ]
                for step in (20, 30, 40, 50, 60):
                    rows.append(
                        {"event": "train", "step": step, "tokens_per_second": tps}
                    )
                _write_jsonl(sdir / arm / "metrics.jsonl", rows)

            res = analyze_3090_cal.analyze_mirrored_arms(sdir)
            self.assertAlmostEqual(res["k_ref"]["p10240_s"], 1.015, places=6)
            self.assertAlmostEqual(res["k_a7b"]["p10240_s"], 0.915, places=6)
            self.assertAlmostEqual(res["k_a7b"]["delta_p10240_ms"], -100.0, places=4)
            self.assertTrue(res["k_a7b"]["above_noise_p10240"])

    def test_sync_evalckpt_and_fp16_smoke_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "rtx3090_cal01"
            _write_json(
                sdir / "ref_sync_evalckpt" / "profile_summary.json",
                {
                    "steps": 40,
                    "steady_steps": 37,
                    "steady_mean_step_s": 1.5,
                    "regions": {},
                },
            )
            _write_jsonl(
                sdir / "ref_sync_evalckpt" / "profile.jsonl",
                [
                    {
                        "event": "step",
                        "step": 1,
                        "wall_s": 200.0,
                        "regions": {"P1/forward": 70.0},
                        "peak_allocated_gib": 18.0,
                        "peak_reserved_gib": 19.0,
                    },
                    {
                        "event": "step",
                        "step": 20,
                        "wall_s": 10.0,
                        "regions": {"P3/eval": 8.2, "P3/checkpoint": 0.9},
                        "peak_allocated_gib": 18.5,
                        "peak_reserved_gib": 19.5,
                    },
                ],
            )
            _write_json(
                sdir / "fp16_smoke" / "profile_summary.json",
                {
                    "steps": 20,
                    "steady_steps": 17,
                    "steady_mean_step_s": 1.4,
                    "regions": {},
                },
            )
            _write_jsonl(sdir / "fp16_smoke" / "profile.jsonl", [])
            _write_jsonl(
                sdir / "fp16_smoke" / "metrics.jsonl",
                [
                    {"event": "train", "step": 1, "loss": 9.0, "grad_norm": None},
                    {"event": "train", "step": 10, "loss": 7.5, "grad_norm": 1.2},
                    {"event": "train", "step": 20, "loss": 6.8, "grad_norm": None},
                ],
            )
            res = analyze_3090_cal.analyze_sync_profiles(sdir, [])
            self.assertEqual(res["ref_sync_evalckpt"]["eval_s"], [8.2])
            self.assertEqual(res["ref_sync_evalckpt"]["checkpoint_s"], [0.9])
            self.assertEqual(
                res["fp16_smoke"]["fp16_stats"]["null_grad_norm_windows"], 2
            )
            self.assertEqual(res["fp16_smoke"]["fp16_stats"]["nonfinite_losses"], 0)

    def test_trace_deduplication_and_markers(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "trace_summary.txt"
            p.write_text(
                "trace_steps_21-23\n"
                "---\n"
                "Name  Self CPU %  Self CPU  CPU total %  CPU total  "
                "CPU time avg  Self CUDA  Self CUDA %  CUDA total  "
                "CUDA time avg  # of Calls\n"
                "triton_tem_fused_mm_15  0.0%  1ms  0.0%  1ms  1us  "
                "500.0ms  10.0%  500.0ms  2.0ms  216\n"
                "triton_tem_fused_mm_15  0.0%  0ms  0.0%  0ms  0us  "
                "500.0ms  10.0%  500.0ms  2.0ms  216\n"
                "triton_red_fused__to_copy_mul_sum_2  0.0%  1ms  0.0%  "
                "1ms  1us  135.0ms  2.0%  135.0ms  0.2ms  648\n"
            )
            parsed = analyze_3090_cal.parse_trace_summary(p)
            self.assertEqual(len(parsed["top_kernels"]), 2)
            self.assertTrue(parsed["markers"]["mul_sum_2"])
            self.assertFalse(parsed["markers"]["threshold_backward"])

    def test_empty_suite_renders_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = analyze_3090_cal.build_report(Path(tmp) / "missing_suite", [])
            md = analyze_3090_cal.render_markdown(report)
            self.assertIn("suite.json", md)


if __name__ == "__main__":
    unittest.main()
