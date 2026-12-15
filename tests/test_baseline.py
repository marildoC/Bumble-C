"""Next-token prediction with the published baseline decoder."""
import unittest

import torch
import torch.nn.functional as F

from tests._snapshots import BASELINE, snapshot, tiny_decoder


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(snapshot(BASELINE))
        from model import MiniPLE

        self.model = tiny_decoder(MiniPLE).eval()
        tokens = torch.tensor([[2, 8, 3, 5, 3, 8, 4], [4, 3, 2, 8, 5, 3, 2]])
        self.x, self.y = tokens[:, :-1], tokens[:, 1:]

    def test_chunked_loss_matches_next_token_cross_entropy(self):
        logits = self.model(self.x, return_logits=True)["logits"]
        self.assertEqual(logits.shape, (2, 6, 32))
        expected = F.cross_entropy(logits.flatten(0, 1), self.y.flatten())
        torch.testing.assert_close(self.model(self.x, self.y), expected)

    def test_sampled_loss_uses_candidate_positions(self):
        candidates = torch.tensor([8, 2, 5, 4, 3, 19])
        positions = (self.y[..., None] == candidates).long().argmax(-1)
        logits = self.model(self.x, return_logits=True)["logits"]
        expected = F.cross_entropy(logits[..., candidates].flatten(0, 1), positions.flatten())
        actual = self.model(self.x, self.y, sampled_candidates=candidates,
                            sampled_targets=positions.flatten())
        torch.testing.assert_close(actual, expected)

    def test_future_tokens_cannot_change_prefix_logits(self):
        changed = self.x.clone()
        changed[:, 3:] = 17
        before = self.model(self.x, return_logits=True)["logits"]
        after = self.model(changed, return_logits=True)["logits"]
        torch.testing.assert_close(before[:, :3], after[:, :3], rtol=0, atol=0)
        self.assertFalse(torch.equal(before[:, 3:], after[:, 3:]))
