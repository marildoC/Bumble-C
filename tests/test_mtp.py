"""Use explicit weighted cross-entropy as a reference for both MTP snapshots."""
import unittest

import torch

from tests._snapshots import ACCELERATED, ORIGINAL, snapshot, tiny_decoder


def reference_loss(logits, labels, global_ids, bos):
    """Directly average the eligible targets at each position, then average positions."""
    logp = logits.log_softmax(-1)
    batch, length = labels.shape
    terms = []
    for row in range(batch):
        for i in range(length):
            loss = -logp[row, i, labels[row, i]]
            total = 1.0
            for offset, weight in ((1, 0.5), (2, 0.25)):
                j = i + offset
                # The last label is outside this input row. Only its primary loss counts.
                if j >= length - 1 or bos in global_ids[row, i:j + 1]:
                    break
                loss = loss - weight * logp[row, i, labels[row, j]]
                total += weight
            terms.append(loss / total)
    return torch.stack(terms).mean()


class MTPChecks:
    def setUp(self):
        self.enterContext(snapshot(self.folder))
        import future_supervision

        self.fs = future_supervision

    def test_auxiliary_weights_fade_in_order(self):
        weights = self.fs.future_weights
        self.assertEqual(weights(1), (0.5, 0.25))
        self.assertEqual(weights(1500), (0.5, 0.0))
        self.assertEqual(weights(1501), (0.5, 0.0))
        self.assertEqual(weights(3000), (0.0, 0.0))
        self.assertEqual(weights(6000), (0.0, 0.0))

    def test_sparse_loss_and_gradients_respect_document_and_row_boundaries(self):
        torch.manual_seed(7)
        candidates = torch.tensor([0, 2, 3, 7, 9, self.fs.BOS])
        positions = torch.tensor([[2, 2, 1, 5, 4, 3, 2, 1], [1, 4, 4, 2, 0, 3, 5, 1]])
        for length in (1, 2, 8):
            with self.subTest(length=length):
                labels = positions[:, :length]
                ids = candidates[labels].numpy()
                alpha, _ = self.fs.coefficients(ids, 0.5, 0.25)
                hidden = torch.randn(2, length, 7, dtype=torch.float64, requires_grad=True)
                weight = torch.randn(6, 7, dtype=torch.float64, requires_grad=True)
                logits = hidden @ weight.T
                hard = -logits.log_softmax(-1).gather(-1, labels[..., None]).mean()
                actual = hard + self.fs.sparse_correction(
                    hidden, weight, labels, torch.from_numpy(alpha)
                )
                expected = reference_loss(logits, labels, ids, self.fs.BOS)
                torch.testing.assert_close(actual, expected, rtol=2e-7, atol=2e-7)
                inputs = (hidden, weight)
                actual_grads = torch.autograd.grad(actual, inputs, retain_graph=True)
                expected_grads = torch.autograd.grad(expected, inputs)
                torch.testing.assert_close(actual_grads, expected_grads, rtol=3e-7, atol=3e-8)

    def test_decoder_gradients_and_ordinary_evaluation(self):
        from model import MiniPLE

        model = tiny_decoder(self.fs.FutureSupervisionModel)
        reference = MiniPLE(model.cfg)
        reference.load_state_dict(model.state_dict(), strict=True)
        x = torch.tensor([[0, 2, 3, 3, 4, 0], [3, 4, 5, 0, 2, 4]])
        y = torch.tensor([[2, 3, 3, 4, 0, 1], [4, 5, 0, 2, 4, 3]])
        candidates = torch.tensor([5, 4, 3, 2, 1, 0, 14, 31])
        labels = 5 - y
        alpha = torch.from_numpy(self.fs.coefficients(y.numpy(), 0.5, 0.25)[0])
        logits = reference(x, return_logits=True)["logits"]
        expected = reference_loss(logits[..., candidates], labels, y.numpy(), self.fs.BOS)
        actual, _ = model(x, y, sampled_candidates=candidates,
                          sampled_targets=labels.flatten(), future_coefficients=alpha)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        expected.backward()
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter.grad, reference.get_parameter(name).grad,
                                       rtol=4e-4, atol=2e-5, msg=name)

        full, hard = model(x, y, future_coefficients=alpha)
        torch.testing.assert_close(full, reference_loss(logits, y, y.numpy(), self.fs.BOS))
        torch.testing.assert_close(hard, reference(x, y))
        model.eval()
        reference.eval()
        torch.testing.assert_close(model(x, y), reference(x, y))
        with self.assertRaises(ValueError):
            model(x, y, future_coefficients=alpha)


class OriginalMTPTests(MTPChecks, unittest.TestCase):
    folder = ORIGINAL


class AcceleratedMTPTests(MTPChecks, unittest.TestCase):
    folder = ACCELERATED
