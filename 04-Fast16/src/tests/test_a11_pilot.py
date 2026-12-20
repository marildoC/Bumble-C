"""CPU tests for scripts/prepare_and_verify_3b.py, scripts/check_a11_pilot.py, and rtx3090_a11_pilot.json."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_a11_diag
import check_a11_pilot
import prepare_and_verify_3b
import run_suite


def _write_metrics(
    path: Path, *, s_per_upd: float, steps: int, eval_losses=None, skip_steps=()
):
    path.parent.mkdir(parents=True, exist_ok=True)
    tps = 163_840
    rows = [{"event": "start", "step": 0, "schedule": {"tokens_per_step": tps}}]
    for step in range(1, steps + 1):
        if step == 1 or step % 10 == 0:
            rows.append(
                {
                    "event": "train",
                    "step": step,
                    "tokens": step * tps,
                    "loss": 5.0 - 0.001 * step,
                    "grad_norm": None if step in skip_steps else 0.5,
                    "tokens_per_second": tps / s_per_upd,
                }
            )
    if eval_losses:
        for step, loss in eval_losses.items():
            rows.append(
                {
                    "event": "validation",
                    "step": step,
                    "tokens": step * tps,
                    "loss": loss,
                    "perplexity": 100.0,
                }
            )
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


class PrepareAndVerify3BTests(unittest.TestCase):
    def test_parse_and_verify_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            data_dir.mkdir()
            blob = b"hello-miniple"
            (data_dir / "stage1_l2.bin").write_bytes(blob)
            digest = hashlib.sha256(blob).hexdigest()
            sha_file = root / "data.sha256"
            sha_file.write_text(f"{digest}  stage1_l2.bin\n")

            parsed = prepare_and_verify_3b.parse_sha256_file(sha_file)
            self.assertEqual(parsed, {"stage1_l2.bin": digest})
            verified = prepare_and_verify_3b.verify_data_hashes(data_dir, parsed)
            self.assertTrue(verified["stage1_l2.bin"]["match"])

            (data_dir / "stage1_l2.bin").write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                prepare_and_verify_3b.verify_data_hashes(data_dir, parsed)

            (data_dir / "stage1_l2.bin").unlink()
            with self.assertRaises(ValueError):
                prepare_and_verify_3b.verify_data_hashes(data_dir, parsed)

    def test_command_builders(self):
        prep = prepare_and_verify_3b.build_prepare_command(
            "/usr/bin/python3", Path("data/ultrafineweb_3b"), ROOT
        )
        self.assertIn("--stage1-tokens", prep)
        self.assertIn("2100000000", prep)
        self.assertIn("--validation-reference", prep)
        val = prepare_and_verify_3b.build_validate_command(
            "/usr/bin/python3", Path("data/ultrafineweb_3b"), ROOT
        )
        self.assertIn("--validate-data-only", val)


class CheckA11PilotTests(unittest.TestCase):
    def _populate_gate1_suite(
        self, suite_dir: Path, *, a11_s: float, ref_s: float = 1.90
    ):
        _write_metrics(
            suite_dir / "a11_sync_eval" / "metrics.jsonl",
            s_per_upd=a11_s,
            steps=40,
            eval_losses={20: 6.2, 40: 5.9},
        )
        _write_metrics(
            suite_dir / "a11_sync_full" / "metrics.jsonl",
            s_per_upd=a11_s + 0.10,
            steps=40,
        )
        _write_metrics(
            suite_dir / "k_ref_1" / "metrics.jsonl", s_per_upd=ref_s, steps=110
        )
        _write_metrics(
            suite_dir / "k_a11_1" / "metrics.jsonl", s_per_upd=a11_s, steps=110
        )
        _write_metrics(
            suite_dir / "k_a11_2" / "metrics.jsonl", s_per_upd=a11_s, steps=110
        )
        _write_metrics(
            suite_dir / "k_ref_2" / "metrics.jsonl", s_per_upd=ref_s, steps=110
        )

    def test_gate1_pass_and_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite_pass = Path(tmp) / "pass"
            self._populate_gate1_suite(suite_pass, a11_s=1.35, ref_s=1.90)
            res = check_a11_pilot.evaluate_gate1(suite_pass, min_speedup=1.15)
            self.assertTrue(res["passed"])
            self.assertAlmostEqual(res["speedup"], 1.90 / 1.35, places=3)

            suite_slow = Path(tmp) / "slow"
            self._populate_gate1_suite(suite_slow, a11_s=1.80, ref_s=1.90)
            res_slow = check_a11_pilot.evaluate_gate1(suite_slow, min_speedup=1.15)
            self.assertFalse(res_slow["passed"])
            self.assertTrue(any("speedup" in r for r in res_slow["reasons"]))

    def test_report_go_and_nogo_and_projection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite_dir = root / "rtx3090_a11_pilot"
            self._populate_gate1_suite(suite_dir, a11_s=1.30, ref_s=1.90)
            (suite_dir / "suite.json").write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "gpu": {"name": "RTX 3090", "power_limit_w": 350.0},
                    }
                )
            )
            (suite_dir / "a11_trace_p10240").mkdir(parents=True)
            (suite_dir / "a11_trace_p10240" / "trace_summary.txt").write_text(
                "ampere_fp16_s16816gemm_f16f16 42.1%\n"
            )
            baseline = root / "baseline.jsonl"
            _write_metrics(
                baseline,
                s_per_upd=1.95,
                steps=1500,
                eval_losses={250: 5.43, 500: 4.40, 1000: 3.87, 1500: 3.69},
            )
            _write_metrics(
                suite_dir / "a11_real_1500" / "metrics.jsonl",
                s_per_upd=1.32,
                steps=1500,
                eval_losses={250: 5.44, 500: 4.41, 1000: 3.875, 1500: 3.695},
            )
            md, summary = check_a11_pilot.build_pilot_report(
                suite_dir, baseline_metrics=baseline
            )
            self.assertEqual(summary["verdict"], "GO")
            self.assertIn("**GO**", md)
            self.assertIsNotNone(summary["projection_3b"])
            self.assertGreater(summary["projection_3b"]["speedup_vs_baseline"], 1.3)

            # High CE delta triggers NO-GO
            _write_metrics(
                suite_dir / "a11_real_1500" / "metrics.jsonl",
                s_per_upd=1.32,
                steps=1500,
                eval_losses={250: 5.50, 1000: 3.95, 1500: 3.76},
            )
            _, summary_bad = check_a11_pilot.build_pilot_report(
                suite_dir, baseline_metrics=baseline
            )
            self.assertEqual(summary_bad["verdict"], "NO-GO")

    def test_pilot_plan_loads_and_dry_runs(self):
        for plan_name in (
            "rtx3090_a11_pilot.json",
            "rtx3090_a11_pilot02.json",
            "rtx3090_a11_diag01.json",
        ):
            plan_path = ROOT / "experiments" / "suites" / plan_name
            plan = run_suite.load_plan(plan_path)
            with tempfile.TemporaryDirectory() as tmp:
                problems = run_suite.dry_run(
                    plan, Path(tmp) / plan["suite"], Path(tmp) / "smoke_ref"
                )
            self.assertEqual(problems, [])

    def test_diag_report_classifies_converged_and_diverged_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite_dir = Path(tmp) / "rtx3090_a11_diag01"
            for arm, l60, gn60, s_upd in (
                ("d0_ref_bf16", 5.86, 0.18, 1.95),
                ("d1_fp16_fp32acc", 6.70, 1.12, 1.94),
                ("d2_a11_liger_sum", 5.90, 0.21, 1.45),
                ("d4_a11_liger_bf16", 5.88, 0.20, 1.47),
            ):
                m_path = suite_dir / arm / "metrics.jsonl"
                m_path.parent.mkdir(parents=True, exist_ok=True)
                tps = 163_840
                rows = [
                    {"event": "start", "step": 0, "schedule": {"tokens_per_step": tps}},
                    {
                        "event": "train",
                        "step": 10,
                        "loss": 8.0,
                        "grad_norm": 1.5,
                        "tokens_per_second": tps / s_upd,
                    },
                    {
                        "event": "train",
                        "step": 30,
                        "loss": 6.1,
                        "grad_norm": 0.4,
                        "tokens_per_second": tps / s_upd,
                    },
                    {
                        "event": "train",
                        "step": 60,
                        "loss": l60,
                        "grad_norm": gn60,
                        "tokens_per_second": tps / s_upd,
                    },
                ]
                m_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

            md, summary = check_a11_diag.build_diag_report(suite_dir)
            by_arm = {a["arm"]: a for a in summary["arms"]}
            self.assertTrue(by_arm["d0_ref_bf16"]["converged"])
            self.assertFalse(by_arm["d1_fp16_fp32acc"]["converged"])
            self.assertTrue(by_arm["d2_a11_liger_sum"]["converged"])
            self.assertFalse(by_arm["d3_a11_liger_sum_fp32w"]["present"])
            self.assertFalse(by_arm["d3_a11_liger_sum_fp32w"]["converged"])
            self.assertTrue(by_arm["d4_a11_liger_bf16"]["converged"])
            self.assertIn("d2_a11_liger_sum", md)

    def test_extract_sync_profile_parses_summary_and_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            step_dir = Path(tmp)
            (step_dir / "profile_summary.json").write_text(
                json.dumps(
                    {
                        "skipped_wall_s": 164.93,
                        "regions": {
                            "P1/forward": {"steady_median_s": 0.502},
                            "P1/backward": {"steady_median_s": 0.843},
                        },
                    }
                )
            )
            (step_dir / "profile.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "event": "step",
                                "step": 20,
                                "wall_s": 15.4,
                                "regions": {"P3/eval": 14.046},
                                "peak_allocated_gib": 19.67,
                                "peak_reserved_gib": 20.24,
                            }
                        ),
                        json.dumps(
                            {
                                "event": "step",
                                "step": 40,
                                "wall_s": 2.6,
                                "regions": {"P4/ckpt_periodic": 1.272},
                            }
                        ),
                    ]
                )
            )
            prof = check_a11_pilot.extract_sync_profile(step_dir)
            self.assertTrue(prof["present"])
            self.assertAlmostEqual(prof["compile_s"], 164.93)
            self.assertAlmostEqual(prof["eval_median_s"], 14.046)
            self.assertAlmostEqual(prof["checkpoint_median_s"], 1.272)
            self.assertAlmostEqual(prof["regions_s"]["P1/forward"], 0.502)
            self.assertAlmostEqual(prof["peak_allocated_gib"], 19.67)


if __name__ == "__main__":
    unittest.main()
