"""No data downloads, GPU allocation, production updates or large checkpoints."""
from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from mtp72.recipe import BASE, CAP, TARGET, TOKENS, Plan
from tests._snapshots import ACCELERATED, snapshot


class StandaloneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(snapshot(ACCELERATED))

    def test_recorded_schedule_and_rate_boundaries(self):
        from train import scheduled_learning_rate

        plan = Plan()
        self.assertEqual(plan.describe()["vocabulary_by_first_update"], {1: 10240, 9501: 32768})
        groups = [{"initial_lr": peak} for peak in (0.0016, 0.0012)]
        for update, scale in [(1, 1 / 62), (62, 1), (6000, 1), (6001, 0.72),
                              (9500, 0.72), (9501, 0.72), (12250, 0)]:
            step = update - 1
            scheduled_learning_rate(SimpleNamespace(param_groups=groups), 0.0012,
                                    step, plan.updates, plan.switch, BASE["warmup_steps"],
                                    True, plan.multiplier(step))
            for group in groups:
                self.assertAlmostEqual(group["lr"], group["initial_lr"] * scale, places=16)

    def test_longer_horizon_preserves_sampler_and_data_boundaries(self):
        from mtp72.engine import active_stream
        from train import DecayMixtureLoader

        plan = Plan(16000)
        self.assertEqual(plan.describe()["vocabulary_by_first_update"],
                         {1: 10240, 10438: 14336, 13251: 32768})
        self.assertEqual(plan.candidates(10436), 10240)
        self.assertEqual(plan.candidates(10437), 14336)
        self.assertEqual(plan.candidates(13250), 0)
        mixed = DecayMixtureLoader(None, None, None)
        streams = (object(), mixed)
        self.assertIs(active_stream(streams, 9154), streams[0])
        self.assertIs(active_stream(streams, 9155), mixed)
        mixed.index = 380
        self.assertEqual(active_stream(streams, 9250).index, 380)
        self.assertEqual(active_stream(streams, 12817).pattern, mixed.cooldown_pattern)
        self.assertEqual(mixed.index, 0)
        self.assertEqual(Plan(CAP).updates * TOKENS, 2999910400)

    def test_invalid_budget_and_parent_rejected(self):
        for updates, tail in [(18311, 2750), (12250, 1), (9000, 3000)]:
            with self.assertRaises(ValueError):
                Plan(updates, tail)
        with self.assertRaises(ValueError):
            Plan(11000).validate_parent(9250)
        with self.assertRaises(ValueError):
            Plan(seed=7).validate_parent(6000)

    def test_unrecognized_parent_rejected_before_loading(self):
        from mtp72.state import historical_parent

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "milestone_9250.pt"
            path.write_bytes(b"wrong file")
            with patch("torch.load") as load, self.assertRaises(ValueError):
                historical_parent(path, Plan())
            load.assert_not_called()

    def test_target_is_first_qualifying_save_only(self):
        from mtp72.run import checkpoint_roles

        plan = Plan()
        self.assertNotIn("target", checkpoint_roles({}, plan, 9250, TARGET + 0.00001, True))
        self.assertIn("target", checkpoint_roles({}, plan, 9250, TARGET, True))
        self.assertNotIn("target", checkpoint_roles({}, plan, 9250, TARGET, False))
        index = {"target": {}, "best": {"ce": TARGET}}
        self.assertEqual(checkpoint_roles(index, plan, 12250, 3.0, True), ["final", "best"])
        self.assertEqual(checkpoint_roles(index, plan, 9500, None, True), ["before_cooldown"])

    def test_failed_write_preserves_committed_checkpoint(self):
        from mtp72.state import publish, read

        def fail(path):
            path.write_bytes(b"partial")
            raise OSError("interrupted")

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            saved = publish(out, {}, ["target"], 250, 3.0, lambda p: p.write_bytes(b"first"))
            with self.assertRaises(OSError):
                publish(out, saved, [], 500, 3.1, fail)
            self.assertEqual(read(out / "checkpoints.json"), saved)
            updated = publish(out, saved, [], 500, 3.1, lambda p: p.write_bytes(b"new"))
            self.assertEqual((out / updated["target"]["file"]).read_bytes(), b"first")
            self.assertEqual((out / updated["latest"]["file"]).read_bytes(), b"new")

    def test_simulated_restart_carries_schedule_and_charges_replay(self):
        from mtp72.state import publish, resume, source_hashes
        from mtp72.run import replay_bound

        plan = Plan(16000)
        config = dict(plan=asdict(plan), run_id="a", sources=source_hashes(), corpus={})
        state = dict(step=9499, schedule=plan.schedule(), track_c={"run_id": "a"},
                     args={"seed": plan.seed})
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "run.json").write_text(json.dumps(config))
            session = out / "segments/a"
            session.mkdir(parents=True)
            (session / "issued.bin").write_bytes(b"x" * 253)
            self.assertEqual(replay_bound(out, 9250, 9500), 3 * TOKENS)
            saved = publish(out, {}, [], 9500, 3.2, lambda p: torch.save(state, p))
            self.assertEqual(resume(out, {}), (config, state, saved))
            with self.assertRaises(ValueError):
                resume(out, {"changed": True})
            (out / saved["latest"]["file"]).write_bytes(b"torn")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                resume(out, {})

    def test_driver_backward_without_updating_weights(self):
        from future_supervision import FutureSupervisionModel
        from mtp72 import engine
        from range_execution import make_scaler
        from sampled_softmax import CandidateBuilder
        from train import DecayMixtureLoader
        from tests._snapshots import tiny_decoder

        class Batch:
            def next_batch(self, return_cpu_targets=False):
                x = torch.tensor([[0, 3, 5, 6, 3, 4], [4, 2, 1, 3, 4, 5]])
                y = x.roll(-1, 1)
                return (x, y, y.numpy().flatten()) if return_cpu_targets else (x, y)

        sample = Batch()
        job = engine.Engine.__new__(engine.Engine)
        job.streams = (sample, DecayMixtureLoader(sample, sample, sample), sample, sample,
                       CandidateBuilder(32, candidate_counts=(16,)))
        job.args = SimpleNamespace(compile_mode=None, lr=0.0012, grad_clip=1.0,
                                   grad_accum=4, log_interval=10)
        job.device = torch.device("cpu")
        job.raw = tiny_decoder(FutureSupervisionModel)
        original = [p.detach().clone() for p in job.raw.parameters()]
        job.optimizer = torch.optim.SGD(job.raw.parameters(), lr=0.0012)
        job.scaler = make_scaler("cpu", torch.bfloat16, "fp16")
        job.compile()
        with (patch.object(job.optimizer, "step") as blocked,
              patch.object(engine, "TOKENS", 48), patch("torch.cuda.synchronize")):
            for step, width in [(0, 16), (6000, 16), (9500, 0)]:
                job.done = step
                with patch.object(Plan, "candidates", return_value=width):
                    metrics = job.update(Plan())
                self.assertGreater(metrics["grad_norm"], 0)
                self.assertGreater(metrics["loss"], 0)
                self.assertEqual(metrics["candidate_min"], width or 32768)
            self.assertEqual(blocked.call_count, 3)
        for saved, current in zip(original, job.raw.parameters()):
            self.assertTrue(torch.equal(saved, current))

    def test_control_loop_without_a_model_or_optimizer(self):
        from mtp72.run import run
        from mtp72.state import read

        class Simulation:
            args = SimpleNamespace(log_interval=10)
            done = 12248

            def compile(self):
                pass

            def update(self, plan):
                self.done += 1
                return dict(grad_norm=0.1, loss=3.0)

            def validate(self, monitor):
                monitor.health = dict(projection_rms=1.0, feature_share=0.1, late_gate_ratios=[1.0])
                return TARGET

            def save(self, path, plan, counters):
                path.write_bytes(b"synthetic")

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp)
            config = dict(run_id="a", parent={"update": 12248})
            with patch("torch.cuda.get_device_name", return_value="simulation"):
                run(Simulation(), Plan(), config, {}, out, time.monotonic(), {})
            index = read(out / "checkpoints.json")
            self.assertEqual(set(index), {"latest", "final", "best", "target"})
            self.assertEqual(index["target"]["update"], 12250)
            self.assertEqual(len(list(out.glob("*.pt"))), 1)
