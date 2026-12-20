"""CPU tests for scripts/check_m1_tiles.py on a synthetic suite directory."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_m1_tiles as report

TOKENS = 163_840
CONTROL_S = {10_240: 1.436, 14_336: 1.466, 32_768: 1.670}


def width_at(step: int) -> int:
    return 10_240 if step <= 60 else 14_336 if step <= 80 else 32_768


def write_arm(directory: Path, factor: float, loss_shift=0.0, peak=19.73):
    directory.mkdir(parents=True)
    rows = [
        {"event": "start", "time_unix": 1000.0, "schedule": {"tokens_per_step": TOKENS}}
    ]
    log = []
    now = 1170.0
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
                "grad_norm": 1.0,
                "tokens_per_second": TOKENS / seconds,
                "candidate_min": width,
                "candidate_max": width,
            }
        )
        log.append(f"step {step:6d}/120 | loss 1.0 | peak {peak:.2f} GiB")
        if step % 40 == 0:
            rows.append({"event": "validation", "step": step, "loss": 12.0})
    text = "\n".join(json.dumps(row) for row in rows) + "\n"
    (directory / "metrics.jsonl").write_text(text)
    (directory / "train.log").write_text("\n".join(log) + "\n")


def write_trace(directory: Path, kernel: str, extra=None):
    directory.mkdir(parents=True)
    args = {
        "grid": [7680, 1, 1],
        "block": [128, 1, 1],
        "shared memory": 32768,
        "registers per thread": 168,
    }
    events = [
        {"cat": "kernel", "name": kernel, "dur": 1500.0, "args": args}
        for _ in range(432)
    ]
    for name, dur in (extra or {}).items():
        events.append({"cat": "kernel", "name": name, "dur": dur})
    (directory / "trace_steps_21-23.json").write_text(
        json.dumps({"traceEvents": events})
    )


def write_json(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def build_suite(
    root: Path, cand=(0.99, 0.991), loss_shift=0.0, peak=19.73, kernel=None
):
    (root / "gpu_unit_tests").mkdir(parents=True)
    (root / "gpu_unit_tests" / "unittest.log").write_text(
        "test_x ... ok\n\n----\nRan 350 tests in 99.0s\n\nOK (skipped=10)\n"
    )
    write_arm(root / "k_ctl_1", 1.0)
    write_arm(root / "k_ctl_2", 1.001)
    write_arm(root / "k_even_1", cand[0], loss_shift, peak)
    write_arm(root / "k_even_2", cand[1], loss_shift, peak)
    write_trace(root / "t_ctl_trace", "_relu2_gemm_kernel")
    write_trace(root / "t_cand_trace", kernel or "_relu2_gemm_even_kernel")
    arms = {}
    for direction, base in (("fwd", 1.6), ("bwd", 1.5)):
        for name, ms in (
            ("cublas", base - 0.2), ("m1_op", base), ("even_op", base - 0.03),
            ("m1_s4w4", base), ("even_s4w4", base - 0.02), ("even_s3w4", base - 0.03),
            ("m1_s3w4", base + 0.01), ("plain_s4w4", base - 0.15),
            ("single_m1_op", base + 0.08), ("single_m1_s4w4", base + 0.01),
            ("even_s4w4_G1", base - 0.02), ("even_s4w4_Gcol", base + 0.3),
        ):  # fmt: skip
            arms[f"{name}_{direction}"] = {"median_ms": ms, "iqr_ms": 0.01}
    write_json(root / "b_m1_tiles" / "microbench.json", {"arms": arms, "facts": {}})
    variant = {"reg": 168, "local": 0, "shared_bytes": 32768}
    variant.update(occupancy={"ctas_per_sm": 3}, sass={"instructions": 1712})
    write_json(
        root / "i_inspect" / "inspect.json",
        {
            "triton": "3.4.0",
            "variants": {"even_bwd_BM128_BN128_BK32_s3_w4_G8": variant},
        },
    )
    write_json(root / "i_ncu" / "ncu.json", {"available": False, "reason": "x"})


class ReportTests(unittest.TestCase):
    def summary(self, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_suite(root, **kwargs)
            summary = report.build_summary(root)
            text = report.markdown(summary)
        return summary, text

    def test_keep_when_every_check_passes(self):
        summary, text = self.summary()
        self.assertEqual(summary["decision"], "KEEP")
        self.assertIn("**M1-E**", text)
        derived = summary["microbench"]["derived"]
        row = derived["fwd: masks (m1_s4w4 - even_s4w4)"]
        self.assertAlmostEqual(row["ms_per_call"], 0.02)
        self.assertAlmostEqual(row["ms_per_update_estimate"], 0.02 * 72)
        self.assertAlmostEqual(
            derived["bwd: GROUP_M col - GROUP_M 8"]["ms_per_call"], 0.32
        )
        trace = summary["traces"]["t_cand_trace"]
        self.assertAlmostEqual(trace["m1_ms_per_update"], 432 * 1.5 / 3)
        variant = summary["inspection"]["variants"][
            "even_bwd_BM128_BN128_BK32_s3_w4_G8"
        ]
        self.assertEqual(variant["ctas_per_sm"], 3)
        self.assertEqual(summary["abba"]["peak_gib"]["candidate"], [19.73, 19.73])

    def test_reject_when_not_faster_than_the_spread(self):
        summary, _ = self.summary(cand=(0.999, 1.0))
        self.assertIn("faster_beyond_spread", summary["decision"])

    def test_reject_on_loss_drift(self):
        summary, _ = self.summary(loss_shift=3e-3)
        self.assertIn("loss_neutral", summary["decision"])

    def test_reject_on_more_memory(self):
        summary, _ = self.summary(peak=19.75)
        self.assertIn("memory_not_worse", summary["decision"])
        summary, _ = self.summary(peak=19.74)  # within the log resolution
        self.assertEqual(summary["decision"], "KEEP")

    def test_reject_when_the_candidate_trace_runs_m1(self):
        summary, _ = self.summary(kernel="_relu2_gemm_kernel")
        self.assertIn("trace_even_kernel", summary["decision"])

    def test_missing_arm_is_not_resolved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_suite(root)
            (root / "k_even_2" / "metrics.jsonl").unlink()
            summary = report.build_summary(root)
        self.assertTrue(summary["decision"].startswith("NOT RESOLVED"))


if __name__ == "__main__":
    unittest.main()
