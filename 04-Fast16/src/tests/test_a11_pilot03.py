"""CPU checks for scripts/check_a11_pilot03.py and the rtx3090_a11_pilot03 plan."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_a11_pilot03
import run_suite

TPS = 163_840


def write_arm(
    arm_dir, val, *, widths=(10_240,), s_upd=1.5, skipped=False, bf16_log=False
):
    """metrics.jsonl with train windows every 10 steps and the given validations."""
    arm_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"event": "start", "step": 0, "schedule": {"tokens_per_step": TPS}}]
    last = max(val)
    for step in range(10, last + 1, 10):
        width = widths[min(len(widths) - 1, (step - 1) * len(widths) // last)]
        rows.append(
            {
                "event": "train",
                "step": step,
                "loss": 5.0,
                "grad_norm": None if skipped and step == 20 else 0.3,
                "tokens_per_second": TPS / s_upd,
                "candidate_min": width,
            }
        )
    rows += [{"event": "validation", "step": s, "loss": v} for s, v in val.items()]
    (arm_dir / "metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n"
    )
    log = "validation autocast dtype: torch.bfloat16\n" if bf16_log else ""
    (arm_dir / "train.log").write_text(
        "device: cuda; autocast dtype: torch.float16\n" + log
    )


def write_eval(step_dir, loss):
    step_dir.mkdir(parents=True, exist_ok=True)
    (step_dir / "validation.json").write_text(json.dumps({"loss": loss}))


class ValidationOffsetTests(unittest.TestCase):
    def test_offset_and_reproduction(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_eval(tmp / "b", 3.00825)
            write_eval(tmp / "f", 3.00780)
            out = check_a11_pilot03.validation_offset(
                tmp / "b" / "validation.json", tmp / "f" / "validation.json"
            )
        self.assertAlmostEqual(out["fp16_minus_bf16"], -4.5e-4, places=9)
        self.assertTrue(out["reproduces_official"])

    def test_missing_outputs(self):
        out = check_a11_pilot03.validation_offset(
            Path("/no/a.json"), Path("/no/b.json")
        )
        self.assertFalse(out["present"])


class PairGateTests(unittest.TestCase):
    def pair(self, tmp, candidate_val, **candidate_kwargs):
        control_val = {250 * i: 5.0 - 0.1 * i for i in range(1, 7)}
        write_arm(tmp / "c", control_val, s_upd=2.0)
        write_arm(tmp / "t", candidate_val, bf16_log=True, **candidate_kwargs)
        return check_a11_pilot03.compare_pair(tmp, "c", "t")

    def gate(self, pair, widths=()):
        return check_a11_pilot03.pair_gate(
            pair,
            expected_evals=6,
            max_abs_delta=2e-3,
            max_final_delta=5e-4,
            required_widths=widths,
        )

    def test_equivalent_candidate_passes_and_reports_speed(self):
        with tempfile.TemporaryDirectory() as tmp:
            val = {250 * i: 5.0 - 0.1 * i + 1e-4 for i in range(1, 7)}
            pair = self.pair(Path(tmp), val)
        ok, reasons = self.gate(pair)
        self.assertTrue(ok, reasons)
        self.assertAlmostEqual(pair["validation_delta"][1500], 1e-4, places=9)
        self.assertAlmostEqual(pair["speedup"], 2.0 / 1.5, places=9)

    def test_final_drift_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            val = {
                250 * i: 5.0 - 0.1 * i + (1e-3 if i == 6 else 0.0) for i in range(1, 7)
            }
            ok, reasons = self.gate(self.pair(Path(tmp), val))
        self.assertFalse(ok)
        self.assertTrue(any("final delta" in r for r in reasons))

    def test_large_intermediate_gap_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            val = {
                250 * i: 5.0 - 0.1 * i - (3e-3 if i == 2 else 0.0) for i in range(1, 7)
            }
            ok, reasons = self.gate(self.pair(Path(tmp), val))
        self.assertFalse(ok)
        self.assertTrue(any("max |delta" in r for r in reasons))

    def test_skips_missing_evals_and_widths_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            val = {250 * i: 5.0 - 0.1 * i for i in range(1, 6)}
            pair = self.pair(Path(tmp), val, skipped=True)
        ok, reasons = self.gate(pair, widths=(10_240, 32_768))
        self.assertFalse(ok)
        text = " ".join(reasons)
        for expected in ("5/6 paired", "skipped", "widths not exercised"):
            self.assertIn(expected, text)

    def test_candidate_without_bf16_validation_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            val = {250 * i: 5.0 for i in range(1, 7)}
            write_arm(tmp / "c", val)
            write_arm(tmp / "t", val)
            ok, reasons = self.gate(check_a11_pilot03.compare_pair(tmp, "c", "t"))
        self.assertFalse(ok)
        self.assertTrue(any("BF16 validation" in r for r in reasons))


class ReportTests(unittest.TestCase):
    def test_report_on_a_complete_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite = Path(tmp) / "rtx3090_a11_pilot03"
            write_eval(suite / "e_eval_bf16", 3.00824)
            write_eval(suite / "e_eval_fp16", 3.00782)
            smoke_val = {40: 6.0, 80: 5.5, 120: 5.2}
            write_arm(suite / "s0_ref_bf16", smoke_val, s_upd=2.0)
            write_arm(
                suite / "s4_a11_liger_bf16",
                smoke_val,
                widths=check_a11_pilot03.SMOKE_PHASES,
                bf16_log=True,
            )
            real_val = {250 * i: 5.0 - 0.1 * i for i in range(1, 7)}
            write_arm(suite / "r0_ref_bf16", real_val, s_upd=2.0)
            write_arm(suite / "r4_a11_liger_bf16", real_val, bf16_log=True)
            md, summary = check_a11_pilot03.build_report(
                suite, max_abs_delta=2e-3, max_final_delta=5e-4
            )
        self.assertTrue(summary["smoke"]["passed"], summary["smoke"]["reasons"])
        self.assertTrue(summary["real"]["passed"], summary["real"]["reasons"])
        self.assertIn("FP16 \u2212 BF16 = -4.20e-04", md)

    def test_plan_loads_and_dry_runs(self):
        plan = run_suite.load_plan(ROOT / "experiments/suites/rtx3090_a11_pilot03.json")
        with tempfile.TemporaryDirectory() as tmp:
            problems = run_suite.dry_run(
                plan, Path(tmp) / plan["suite"], Path(tmp) / "smoke_ref"
            )
        self.assertEqual(problems, [])
        names = [step["name"] for step in plan["steps"]]
        for arm in (
            *check_a11_pilot03.PAIRS["smoke"],
            *check_a11_pilot03.PAIRS["real"],
        ):
            self.assertIn(arm, names)


if __name__ == "__main__":
    unittest.main()
