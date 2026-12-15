"""Numerical checks for the range-scaled MLP and the shared vocabulary head."""
import unittest

import torch
import torch.nn.functional as F

from tests._snapshots import ACCELERATED, snapshot, tiny_decoder


def squared_relu(x, a, b):
    return (x @ a.T).relu().square() @ b.T


def mlp_and_gradients(fn, x, w1, w2, upstream):
    inputs = [tensor.detach().requires_grad_() for tensor in (x, w1, w2)]
    output = fn(*inputs)
    return output.detach(), *torch.autograd.grad(output, inputs, upstream)


class AccelerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(snapshot(ACCELERATED))

    def check_fp16_square(self, device):
        from range_mlp import fast_mlp

        # 512 squared overflows FP16, but the projected result fits.
        x = torch.tensor([[512.0, -4.0]], device=device, dtype=torch.float16)
        a = torch.eye(2, device=device)
        b = torch.tensor([[1 / 128, 1.0], [1 / 256, 1.0]], device=device)
        dy = torch.full_like(x, 1 / 256)
        actual = mlp_and_gradients(fast_mlp, x, a, b, dy)
        expected = mlp_and_gradients(squared_relu, x.float(), a, b, dy.float())
        for value, ref in zip(actual, expected):
            torch.testing.assert_close(value.float(), ref)

    def test_fp16_square_and_gradients_match_fp32(self):
        self.check_fp16_square("cpu")

    def test_fp16_decoder_through_both_objective_changes(self):
        import future_supervision as fs
        from range_execution import BACKWARD_SCALE, RangeScaledTrainingModel

        model = tiny_decoder(fs.FutureSupervisionModel)
        runner = RangeScaledTrainingModel(model, mode=None, profile="fp16")
        x = torch.randint(0, 32, (2, 8))
        y = torch.randint(0, 16, (2, 8))
        sampled = dict(sampled_candidates=torch.arange(16), sampled_targets=y.flatten())
        alpha = torch.from_numpy(fs.coefficients(y.numpy(), 0.5, 0.25)[0])
        for update, options in ((1, dict(sampled, future_coefficients=alpha)),
                                (3000, sampled), (9501, {})):
            with self.subTest(update=update):
                model.zero_grad(set_to_none=True)
                runner.prepare_update(full=not options)
                result = runner(x, y, **options)
                loss = result[0] if update == 1 else result
                self.assertTrue(torch.isfinite(loss))
                (loss * (BACKWARD_SCALE / 4)).backward()
                for name, parameter in model.named_parameters():
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                self.assertGreater(model.token_embedding.weight.grad.norm().item(), 0)

    def test_scaled_mlp_matches_fp32_and_preserves_power_of_two_scaling(self):
        from range_mlp import range_scaled_mlp

        torch.manual_seed(31)
        x = torch.randn(7, 5).bfloat16()
        w1, w2 = torch.randn(16, 5), torch.randn(5, 16)
        dy = torch.randn_like(x)

        actual = mlp_and_gradients(range_scaled_mlp, x, w1, w2, dy)
        expected = mlp_and_gradients(
            squared_relu, x.float(), w1.bfloat16().float(), w2.bfloat16().float(), dy.float()
        )
        for value, ref in zip(actual, expected):
            self.assertLess(float((value.float() - ref).norm() / ref.norm()), 0.008)

        # ReLU squared is quadratic in x. Its input derivative is linear in x.
        scaled = mlp_and_gradients(range_scaled_mlp, x * 2**15, w1, w2, dy * 2**-45)
        for value, base, power in zip(scaled, actual, (30, -30, -15, -15)):
            torch.testing.assert_close(value, base * 2**power, atol=0, rtol=0)

    def test_small_gradient_survives_accumulation_into_master_weights(self):
        from range_mlp import range_scaled_mlp

        x = torch.tensor([[1.0], [1.0], [0.0]], dtype=torch.bfloat16)
        dy = torch.tensor([[1.0], [2**-12], [0.0]], dtype=torch.bfloat16)
        w = torch.ones(1, 1)
        _, _, dw1, dw2 = mlp_and_gradients(range_scaled_mlp, x, w, w, dy)
        self.assertEqual(dw2.dtype, torch.float32)
        self.assertEqual(dw2.item(), 1 + 2**-12)
        self.assertEqual(dw1.item(), 2 + 2**-11)

    def check_head(self, device):
        import future_supervision as fs
        from range_execution import tied_loss

        torch.manual_seed(43)
        labels = torch.tensor([[8, 8, 3, 2, 4, 1, 6], [1, 4, 4, 2, 3, 8, 6]], device=device)
        ids = labels.cpu().numpy().copy()
        ids[ids == 4] = fs.BOS
        alpha = torch.from_numpy(fs.coefficients(ids, 0.5, 0.25)[0]).to(device)
        hidden = torch.randn(2, 7, 8, device=device).bfloat16().requires_grad_()
        master = (torch.randn(388, 8, device=device) / 3).requires_grad_()
        # Both vocabulary widths force the implementation to split sequence rows.
        for sampled, mass in ((True, alpha), (True, None), (False, None)):
            with self.subTest(sampled=sampled, mtp=mass is not None):
                weights = master[::2] if sampled else master
                y = labels if sampled else 2 * labels
                loss, hard = tied_loss(hidden, weights, y.flatten() if sampled else y, mass)
                words = weights.detach().bfloat16()
                h = hidden.detach().flatten(0, 1)
                logits = (h @ words.T).float()
                targets = F.one_hot(y, len(words)).float()
                if mass is not None:
                    a, b = mass.unsqueeze(-1)
                    targets = ((1 - a - b) * targets + a * targets.roll(-1, 1)
                               + b * targets.roll(-2, 1))
                targets = targets.flatten(0, 1)
                torch.testing.assert_close(hard, F.cross_entropy(logits, y.flatten()))
                torch.testing.assert_close(loss, F.cross_entropy(logits, targets))
                self.assertFalse(hard.requires_grad)

                # Analytic softmax derivative, rounded once at the BF16 boundary.
                dz = ((logits.softmax(1) - targets) / len(targets)).bfloat16()
                dh, dw = torch.autograd.grad(loss / 4, (hidden, master))
                dh_ref = ((dz @ words) / 4).view_as(hidden)
                dw_ref = dz.float().T @ h.float() / 4
                if sampled:
                    self.assertEqual(dw[1::2].count_nonzero().item(), 0)
                    dw = dw[::2]
                for actual, ref in ((dh, dh_ref), (dw, dw_ref)):
                    error = (actual.float() - ref.float()).norm() / ref.float().norm()
                    self.assertLess(float(error), 0.006)

    def test_sampled_and_full_head_on_cpu(self):
        self.check_head("cpu")

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(
        including_emulation=False), "requires native BF16 CUDA")
    def test_fp16_square_and_vocabulary_head_on_cuda(self):
        import range_execution

        if range_execution.triton is None:
            self.skipTest("requires Triton")
        with range_execution.decoder_math():
            self.check_fp16_square("cuda")
            self.check_head("cuda")
