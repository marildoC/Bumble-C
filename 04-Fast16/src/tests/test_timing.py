"""CPU checks for Track C timers, target crossing, and target checkpointing."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import timing


class FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.t = initial

    def __call__(self) -> float:
        return self.t


class TargetTrackerTests(unittest.TestCase):
    def test_disabled_tracker_is_a_noop(self):
        clock = FakeClock()
        tracker = timing.TargetTracker(None, clock=clock)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            result = tracker.record_validation(
                step=250,
                tokens=40_960_000,
                val_loss=2.9,
                perplexity=18.0,
                save_target_checkpoint=lambda p: p.write_bytes(b"ckpt"),
                out_dir=out_dir,
            )
            self.assertIsNone(result)
            self.assertFalse(tracker.should_stop())
            self.assertIsNone(
                tracker.write_not_reached(
                    out_dir, total_tokens=1000, stopped_early=False
                )
            )
            self.assertFalse((out_dir / "target_result.json").exists())

    def test_invalid_arguments_raise(self):
        with self.assertRaises(ValueError):
            timing.TargetTracker(None, stop_on_target=True)
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                timing.TargetTracker(bad)

    def test_first_crossing_syncs_before_stopping_clocks_and_saves_sha256(self):
        events = []
        clock = FakeClock(initial=100.0)

        def synced_clock():
            events.append(("clock", clock.t))
            return clock.t

        def sync():
            events.append(("sync", clock.t))
            clock.t += 2.0  # Simulate waiting for checkpoint / GPU sync.

        tracker = timing.TargetTracker(
            3.01, stop_on_target=True, launch_t=100.0, clock=synced_clock, sync=sync
        )
        clock.t = 115.0
        tracker.mark_training_start()

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            saved_paths = []

            def save_ckpt(path: Path) -> None:
                events.append(("save", clock.t))
                path.write_bytes(b"target-checkpoint-bytes")
                saved_paths.append(path)

            clock.t = 200.0
            first = tracker.record_validation(
                step=250,
                tokens=40_960_000,
                val_loss=3.20,
                perplexity=24.53,
                save_target_checkpoint=save_ckpt,
                out_dir=out_dir,
            )
            self.assertIsNone(first)
            self.assertEqual(saved_paths, [])

            clock.t = 300.0
            events.clear()
            reached = tracker.record_validation(
                step=500,
                tokens=81_920_000,
                val_loss=3.005,
                perplexity=20.19,
                save_target_checkpoint=save_ckpt,
                out_dir=out_dir,
                memory_stats=lambda: {"peak_allocated_gib": 15.2},
            )
            self.assertIsNotNone(reached)
            self.assertTrue(reached["reached"])
            self.assertEqual(reached["qualifying_eval"]["step"], 500)
            self.assertEqual(reached["preceding_eval"]["step"], 250)
            # save -> sync -> clock
            self.assertEqual([e[0] for e in events], ["save", "sync", "clock"])
            self.assertAlmostEqual(reached["primary_wall_s"], 202.0)
            self.assertAlmostEqual(reached["secondary_wall_s"], 187.0)
            self.assertEqual(
                reached["checkpoint_sha256"],
                timing.sha256_file(out_dir / "target_reached.pt"),
            )
            self.assertTrue(tracker.should_stop())

            # A subsequent validation must not overwrite the first crossing.
            clock.t = 400.0
            again = tracker.record_validation(
                step=750,
                tokens=122_880_000,
                val_loss=2.95,
                perplexity=19.1,
                save_target_checkpoint=save_ckpt,
                out_dir=out_dir,
            )
            self.assertIsNone(again)
            self.assertEqual(len(saved_paths), 1)
            written = json.loads((out_dir / "target_result.json").read_text())
            self.assertEqual(written["qualifying_eval"]["step"], 500)

    def test_write_not_reached_records_best_eval(self):
        clock = FakeClock(initial=10.0)
        tracker = timing.TargetTracker(3.0, launch_t=10.0, clock=clock)
        clock.t = 15.0
        tracker.mark_training_start()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            tracker.record_validation(
                step=250,
                tokens=40_960_000,
                val_loss=3.40,
                perplexity=29.96,
                save_target_checkpoint=lambda p: None,
                out_dir=out_dir,
            )
            tracker.record_validation(
                step=500,
                tokens=81_920_000,
                val_loss=3.15,
                perplexity=23.34,
                save_target_checkpoint=lambda p: None,
                out_dir=out_dir,
            )
            clock.t = 50.0
            summary = tracker.write_not_reached(
                out_dir, total_tokens=81_920_000, stopped_early=True
            )
            self.assertFalse(summary["reached"])
            self.assertEqual(summary["best_eval"]["step"], 500)
            self.assertEqual(summary["last_eval"]["step"], 500)
            self.assertAlmostEqual(summary["primary_wall_s"], 40.0)
            self.assertAlmostEqual(summary["secondary_wall_s"], 35.0)
            self.assertTrue((out_dir / "target_result.json").exists())

    def test_note_memory_preserves_training_peak_across_log_resets(self):
        clock = FakeClock(initial=0.0)
        tracker = timing.TargetTracker(3.01, launch_t=0.0, clock=clock)
        tracker.mark_training_start()
        # Training window peaks at 19.73 allocated / 20.40 reserved before reset.
        tracker.note_memory({"peak_allocated_gib": 19.73, "peak_reserved_gib": 20.40})
        tracker.note_memory({"peak_allocated_gib": 19.20, "peak_reserved_gib": 20.55})
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            # Validation runs after reset_peak_memory_stats(), reporting only 3.2 GiB.
            reached = tracker.record_validation(
                step=250,
                tokens=40_960_000,
                val_loss=3.005,
                perplexity=20.19,
                save_target_checkpoint=lambda p: p.write_bytes(b"ckpt"),
                out_dir=out_dir,
                memory_stats=lambda: {
                    "peak_allocated_gib": 3.20,
                    "peak_reserved_gib": 20.10,
                },
            )
            self.assertAlmostEqual(reached["memory"]["peak_allocated_gib"], 19.73)
            self.assertAlmostEqual(reached["memory"]["peak_reserved_gib"], 20.55)


if __name__ == "__main__":
    unittest.main()
