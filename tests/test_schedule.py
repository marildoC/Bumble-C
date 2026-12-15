"""The post-6,000 learning rates, vocabulary switch and recovery guarantees."""
import copy
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from tests._snapshots import ACCELERATED, snapshot


class ScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(snapshot(ACCELERATED))

    def test_rates_and_vocabulary_for_both_horizons(self):
        import cooldown
        from sampled_softmax import pr360_candidate_count
        from train import scheduled_learning_rate

        for elapsed, switch in ((15245, 9250), (15244, 9500)):
            with self.subTest(switch=switch):
                plan = {}
                decision = cooldown.choose(elapsed, 1.57, 4.6, True)
                end, start = cooldown.configure(plan, decision)
                self.assertEqual((start, end), (switch, switch + 2750))
                self.assertEqual(plan["vocabulary_transitions"], [(0, 10240), (switch, 0)])
                groups = [{"initial_lr": peak} for peak in (0.0016, 0.0012)]
                opt = SimpleNamespace(param_groups=groups)
                for update in range(6001, end + 1):
                    step = update - 1
                    scheduled_learning_rate(
                        opt, 0.0012, step, end, start, 62, True, plan["lr_multiplier"]
                    )
                    decay = 1 - math.sqrt(max(0, step - switch) / 2749)
                    self.assertAlmostEqual(groups[0]["lr"], 0.001152 * decay, places=16)
                    self.assertAlmostEqual(groups[1]["lr"], 0.000864 * decay, places=16)
                    count = pr360_candidate_count(step, 18310, 32768, full_start_step=start)
                    self.assertEqual(count, 10240 if update <= switch else 0)

    def test_resume_rejects_changed_cooldown(self):
        import cooldown
        import track_c

        plan = dict(joint_study=cooldown.ARM, inherited_process_seconds=cooldown.PAID,
                    cooldown_shape="1-sqrt(progress)", clock_limit_seconds=track_c.MTP_RUNTIME)
        choice = cooldown.choose(15244, 1.57, 4.6, True)
        cooldown.configure(plan, choice)
        cooldown.validate_resume(plan, 9500, choice)
        for change in ({"lr_multiplier": 1.0}, {"full_head_start": 9250},
                       {"optimization_steps": 12000}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                cooldown.validate_resume(plan | change, 9500, choice)

    @unittest.skipUnless(os.name == "posix", "checkpoint publication uses POSIX links and fsync")
    def test_interrupted_save_preserves_previous_checkpoint(self):
        import cooldown

        def interrupted(path):
            path.write_bytes(b"partial")
            raise OSError("interrupted")

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            milestone = out / "milestone_6250.pt"
            latest = out / "latest.pt"
            cooldown.publish(out, [milestone.name, latest.name], lambda p: p.write_bytes(b"old"), "s")
            with self.assertRaisesRegex(OSError, "interrupted"):
                cooldown.publish(out, [latest.name], interrupted, "s")
            self.assertEqual(latest.read_bytes(), b"old")
            cooldown.publish(out, [latest.name], lambda p: p.write_bytes(b"new"), "s")
            self.assertEqual(latest.read_bytes(), b"new")
            self.assertEqual(milestone.read_bytes(), b"old")

    @torch.no_grad()
    def check_optimizer_resume(self, device):
        from muon import MuonAdamW
        from train import apply_learning_rate

        def optimizer(module):
            return MuonAdamW(module, lr=0.0012, muon_lr=0.0016, weight_decay=0.1,
                             betas=(0.9, 0.95), normuon=True)

        # Fixed gradients exercise both optimizer groups without a data loader.
        torch.manual_seed(1337)
        net = nn.Sequential(nn.Embedding(128, 64), nn.Linear(64, 128), nn.RMSNorm(128)).to(device)
        opt = optimizer(net)
        for parameter in net.parameters():
            parameter.grad = torch.randn_like(parameter)
        opt.step()
        restored_net = copy.deepcopy(net)
        restored = optimizer(restored_net)
        restored.load_state_dict(copy.deepcopy(opt.state_dict()))
        for p, q in zip(net.parameters(), restored_net.parameters()):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        for current in (opt, restored):
            apply_learning_rate(current, 0.0012, 0.72)
            current.step()
        for p, q in zip(net.parameters(), restored_net.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=0)

    def test_optimizer_resume_on_cpu(self):
        self.check_optimizer_resume("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_optimizer_resume_on_cuda(self):
        self.check_optimizer_resume("cuda")
