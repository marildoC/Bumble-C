"""CPU tests for lr_schedule.py and its train.py wiring (Track C Step 2b)."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import make_smoke_data

import lr_schedule
import train
from train import parse_args, wsd_lr

# Reference schedule (README section 2): 62 warmup updates, decay from 12,817.
STAGE1, TOTAL, WARMUP = 12_817, 18_310, 62


def expected_factor(step, start, end, warmup):
    """Independent piecewise-linear LR factor: warmup, flat, linear to 0 at end - 1."""
    if step < warmup:
        return (step + 1) / warmup
    if step < start:
        return 1.0
    return max(0.0, 1.0 - (step - start) / (end - 1 - start))


class BoundsTests(unittest.TestCase):
    def test_unset_options_give_the_reference_bounds(self):
        bounds = lr_schedule.lr_decay_bounds(STAGE1, TOTAL, WARMUP, 250)
        self.assertEqual(bounds, (STAGE1, TOTAL))

    def test_shortened_and_mini_cooldowns(self):
        self.assertEqual(
            lr_schedule.lr_decay_bounds(STAGE1, TOTAL, WARMUP, 250, end=16_500),
            (STAGE1, 16_500),
        )
        self.assertEqual(
            lr_schedule.lr_decay_bounds(STAGE1, TOTAL, WARMUP, 250, 1_000, 1_500),
            (1_000, 1_500),
        )

    def test_invalid_bounds_are_rejected(self):
        for start, end in (
            (None, 16_501),
            (12_000, 11_000),
            (10, 1_500),
            (None, 19_000),
        ):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                lr_schedule.lr_decay_bounds(STAGE1, TOTAL, WARMUP, 250, start, end)

    def test_stop_only_for_a_shortened_decay(self):
        self.assertTrue(lr_schedule.stops_at_lr_end(1_500, 1_500, TOTAL))
        self.assertFalse(lr_schedule.stops_at_lr_end(1_499, 1_500, TOTAL))
        self.assertFalse(lr_schedule.stops_at_lr_end(TOTAL, TOTAL, TOTAL))


class FactorTests(unittest.TestCase):
    def test_wsd_lr_with_bounds_matches_an_independent_schedule(self):
        for start, end in ((STAGE1, TOTAL), (STAGE1, 16_500), (1_000, 1_500)):
            for step in (0, 61, 62, 999, 1_000, 1_250, 1_499, 12_816, 12_817, 16_499):
                if step >= end:
                    continue
                with self.subTest(start=start, end=end, step=step):
                    self.assertAlmostEqual(
                        wsd_lr(step, end, start, 1.0, WARMUP),
                        expected_factor(step, start, end, WARMUP),
                        places=12,
                    )

    def test_last_update_has_zero_lr(self):
        self.assertEqual(wsd_lr(1_499, 1_500, 1_000, 1.0, WARMUP), 0.0)
        self.assertEqual(wsd_lr(TOTAL - 1, TOTAL, STAGE1, 1.0, WARMUP), 0.0)


class ResumeAndCliTests(unittest.TestCase):
    def test_resume_requires_the_same_bounds(self):
        args = SimpleNamespace(lr_decay_start_step=None, lr_decay_end_step=16_500)
        lr_schedule.check_resume_lr_schedule({"lr_decay_end_step": 16_500}, args)
        with self.assertRaises(ValueError):
            lr_schedule.check_resume_lr_schedule({}, args)
        reference = SimpleNamespace(lr_decay_start_step=None, lr_decay_end_step=None)
        lr_schedule.check_resume_lr_schedule({}, reference)  # old checkpoints

    def test_cli_defaults_and_values(self):
        with unittest.mock.patch.object(sys, "argv", ["train.py", "--data-dir", "x"]):
            args = parse_args()
        self.assertIsNone(args.lr_decay_start_step)
        self.assertIsNone(args.lr_decay_end_step)
        argv = ["train.py", "--data-dir", "x", "--lr-decay-start-step", "1000",
                "--lr-decay-end-step", "1500"]  # fmt: skip
        with unittest.mock.patch.object(sys, "argv", argv):
            args = parse_args()
        self.assertEqual(
            (args.lr_decay_start_step, args.lr_decay_end_step), (1000, 1500)
        )


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class TrainSmokeLrScheduleTests(unittest.TestCase):
    """End-to-end CPU smoke test of train.py with --lr-decay-start-step/-end-step.

    Uses architecture overrides (--n-layers 2 --d-ff 64 --ple-dim 4) and bypasses
    train.check_parameter_band ONLY inside this test so the full training,
    evaluation, mixture-switch, checkpoint, TargetTracker and resume paths execute
    well under one minute on CPU (parameter-band enforcement is tested separately
    in tests/test_arch_options.py).
    """

    def _run_train(self, argv: list[str]) -> None:
        buf = io.StringIO()
        with (
            unittest.mock.patch.object(sys, "argv", ["train.py", *argv]),
            unittest.mock.patch.object(train, "check_parameter_band", lambda _: None),
            contextlib.redirect_stdout(buf),
        ):
            train.main()

    def test_shortened_lr_decay_end_to_end_and_resume(self):
        # 18 updates -> stage1=12, mix_start=6, decay=6, tokens_per_step=32, warmup=1.
        # Move LR decay to updates 4 -> 16 (before total_steps=18, multiple of eval=4)
        # while keeping mixture switches at reference updates 6 and 12.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "smoke"
            smoke_args = make_smoke_data.write_smoke_data(
                data_dir, micro_batch=1, grad_accum=4, seq_len=8, updates=18, seed=0
            )
            tokens_per_step = 1 * 4 * 8
            base_args = [
                "--data-dir",
                str(data_dir),
                *smoke_args,
                "--n-layers",
                "2",
                "--d-ff",
                "64",
                "--ple-dim",
                "4",
                "--attention-pattern",
                "GL",
                "--device",
                "cpu",
                "--dtype",
                "fp32",
                "--attn",
                "sdpa",
                "--loss-backend",
                "chunked",
                "--ce-chunk-size",
                "8",
                "--sampled-softmax",
                "off",
                "--no-compile",
                "--lr",
                "6e-4",
                "--muon-lr",
                "1.6e-3",
                "--log-interval",
                "1",
                "--eval-interval",
                "4",
                "--eval-sequences",
                "2",
                "--save-interval",
                "0",
                "--seed",
                "1337",
            ]

            # 1. Full shortened run: decay 4 -> 16, unreachable target CE.
            out_full = root / "run_full"
            self._run_train(
                [
                    *base_args,
                    "--out-dir",
                    str(out_full),
                    "--lr-decay-start-step",
                    "4",
                    "--lr-decay-end-step",
                    "16",
                    "--target-val-loss",
                    "0.01",
                ]
            )

            records = _read_jsonl(out_full / "metrics.jsonl")
            train_rows = {r["step"]: r for r in records if r["event"] == "train"}
            val_rows = {r["step"]: r for r in records if r["event"] == "validation"}
            complete = [r for r in records if r["event"] == "complete"]
            stopped = [r for r in records if r["event"] == "stopped_early"]

            # Stops at exactly update 16 with scheduled validation and complete event.
            self.assertEqual(sorted(train_rows), list(range(1, 17)))
            self.assertEqual(sorted(val_rows), [4, 8, 12, 16])
            self.assertEqual(len(complete), 1)
            self.assertEqual(stopped, [])
            self.assertEqual(complete[0]["step"], 16)
            self.assertEqual(complete[0]["tokens"], 16 * tokens_per_step)
            final_ckpt = torch.load(
                out_full / "final_l3_mix.pt", map_location="cpu", weights_only=False
            )
            self.assertEqual(final_ckpt["step"], 15)

            # LR matches the independent piecewise schedule and hits 0 at update 16.
            for step_1b, row in train_rows.items():
                factor = expected_factor(step_1b - 1, start=4, end=16, warmup=1)
                self.assertAlmostEqual(row["lr"], 6e-4 * factor, places=12)
                self.assertAlmostEqual(row["muon_lr"], 1.6e-3 * factor, places=12)
            self.assertEqual(train_rows[16]["lr"], 0.0)
            self.assertEqual(train_rows[16]["muon_lr"], 0.0)

            # Mixture boundaries stay at the reference updates (6 and 12), not LR start=4.
            for step_1b in range(1, 7):
                self.assertEqual(train_rows[step_1b]["stage"], "stable-L2")
            for step_1b in range(7, 13):
                self.assertEqual(train_rows[step_1b]["stage"], "stable-l3_mix_75")
            for step_1b in range(13, 17):
                self.assertEqual(train_rows[step_1b]["stage"], "decay-l3_mix_50")
            self.assertTrue((out_full / "mix_start.pt").is_file())
            self.assertTrue((out_full / "stage1_end.pt").is_file())

            # TargetTracker not-reached record agrees with completed_steps and evals.
            target_res = json.loads((out_full / "target_result.json").read_text())
            self.assertFalse(target_res["reached"])
            self.assertFalse(target_res["stopped_early"])
            self.assertEqual(target_res["total_tokens"], 16 * tokens_per_step)
            self.assertEqual(target_res["last_eval"]["step"], 16)
            self.assertAlmostEqual(
                target_res["best_eval"]["loss"],
                min(r["loss"] for r in val_rows.values()),
                places=12,
            )

            # 2. Resume from mix_start.pt (step 6) with identical bounds is bit-identical.
            out_resume = root / "run_resume"
            self._run_train(
                [
                    *base_args,
                    "--out-dir",
                    str(out_resume),
                    "--lr-decay-start-step",
                    "4",
                    "--lr-decay-end-step",
                    "16",
                    "--resume",
                    str(out_full / "mix_start.pt"),
                ]
            )
            res_records = _read_jsonl(out_resume / "metrics.jsonl")
            res_train = {r["step"]: r for r in res_records if r["event"] == "train"}
            res_val = {r["step"]: r for r in res_records if r["event"] == "validation"}
            res_complete = [r for r in res_records if r["event"] == "complete"]
            self.assertEqual(sorted(res_train), list(range(7, 17)))
            self.assertEqual(sorted(res_val), [8, 12, 16])
            self.assertEqual(res_complete[0]["step"], 16)
            self.assertEqual(res_complete[0]["tokens"], 16 * tokens_per_step)
            for step_1b in range(7, 17):
                for key in ("loss", "lr", "muon_lr", "grad_norm", "stage"):
                    self.assertEqual(
                        res_train[step_1b][key],
                        train_rows[step_1b][key],
                        f"step {step_1b} {key}",
                    )
            for step_1b in (8, 12, 16):
                self.assertEqual(res_val[step_1b]["loss"], val_rows[step_1b]["loss"])

            # 3. Resume with different LR decay bounds (or different AdamW --lr) is rejected.
            for bad_args in (
                ["--lr-decay-start-step", "4", "--lr-decay-end-step", "12"],
                ["--lr-decay-start-step", "5", "--lr-decay-end-step", "16"],
                [
                    "--lr-decay-start-step",
                    "4",
                    "--lr-decay-end-step",
                    "16",
                    "--lr",
                    "9e-4",
                ],
            ):
                with (
                    self.subTest(bad_args=bad_args),
                    self.assertRaises(ValueError),
                ):
                    self._run_train(
                        [
                            *base_args,
                            "--out-dir",
                            str(root / f"run_bad_{len(bad_args)}_{bad_args[-1]}"),
                            "--resume",
                            str(out_full / "mix_start.pt"),
                            *bad_args,
                        ]
                    )

            # 4. Target reached + --stop-on-target stops immediately at step 8 with checkpoint.
            out_hit = root / "run_hit"
            self._run_train(
                [
                    *base_args,
                    "--out-dir",
                    str(out_hit),
                    "--lr-decay-start-step",
                    "4",
                    "--lr-decay-end-step",
                    "16",
                    "--resume",
                    str(out_full / "mix_start.pt"),
                    "--target-val-loss",
                    "100.0",
                    "--stop-on-target",
                ]
            )
            hit_records = _read_jsonl(out_hit / "metrics.jsonl")
            hit_train = {r["step"]: r for r in hit_records if r["event"] == "train"}
            self.assertEqual(sorted(hit_train), [7, 8])
            hit_res = json.loads((out_hit / "target_result.json").read_text())
            self.assertTrue(hit_res["reached"])
            self.assertEqual(hit_res["qualifying_eval"]["step"], 8)
            self.assertEqual(hit_res["qualifying_eval"]["tokens"], 8 * tokens_per_step)
            self.assertTrue((out_hit / "target_reached.pt").is_file())


if __name__ == "__main__":
    unittest.main()
