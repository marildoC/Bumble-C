"""Checks for #5: Muon with tall matrices merged into their transpose's bucket."""

import copy
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW, orthogonalize


def tiny_model():
    torch.manual_seed(0)
    cfg = MiniPLEConfig(
        vocab_size=32, max_seq_len=8, n_layers=2, d_model=8, d_ff=16, n_heads=2,
        n_kv_heads=1, head_dim=4, local_window=4, attention_pattern="GL",
        ple_dim=4, attn_backend="sdpa", loss_backend="chunked", ce_chunk_size=5,
    )  # fmt: skip
    return MiniPLE(cfg)


def optimizer(model, merge):
    return MuonAdamW(
        model, lr=1e-3, muon_lr=2e-2, weight_decay=0.1, betas=(0.9, 0.95),
        merge_transposed=merge,
    )  # fmt: skip


def set_gradients(model, seed):
    generator = torch.Generator().manual_seed(seed)
    for p in model.parameters():
        p.grad = torch.randn(p.shape, generator=generator)


class MergedBucketTests(unittest.TestCase):
    def test_newton_schulz_commutes_with_transposition(self):
        # The premise: orthogonalize(X.T) == orthogonalize(X).T exactly.
        x = torch.randn(3, 16, 8)
        self.assertTrue(torch.equal(orthogonalize(x.mT, 5), orthogonalize(x, 5).mT))

    def test_merged_buckets_give_the_same_updates(self):
        reference = tiny_model()
        merged = copy.deepcopy(reference)
        opts = [optimizer(reference, False), optimizer(merged, True)]
        for step in range(3):
            for model, opt in zip((reference, merged), opts):
                set_gradients(model, seed=step)
                opt.step()
        for (name, a), b in zip(reference.named_parameters(), merged.parameters()):
            torch.testing.assert_close(b, a, rtol=1e-6, atol=1e-7, msg=name)

    def test_fewer_buckets_each_of_one_shape(self):
        model = tiny_model()
        self.assertLess(
            len(optimizer(model, True)._buckets), len(optimizer(model, False)._buckets)
        )
        for bucket in optimizer(model, True)._buckets:
            shapes = set()
            for p, start, rows, transposed in bucket:
                view = p.narrow(0, start, rows)
                shapes.add(tuple((view.mT if transposed else view).shape))
            self.assertEqual(len(shapes), 1, shapes)

    def test_checkpoints_move_between_modes(self):
        # The optimizer state keeps each parameter's layout, so a checkpoint from
        # one mode resumes in the other and continues with the same updates.
        model = tiny_model()
        opt = optimizer(model, False)
        set_gradients(model, seed=0)
        opt.step()
        state = copy.deepcopy(opt.state_dict())
        weights = copy.deepcopy(model.state_dict())
        results = []
        for merge in (False, True):
            model.load_state_dict(weights)
            resumed = optimizer(model, merge)
            resumed.load_state_dict(copy.deepcopy(state))
            set_gradients(model, seed=1)
            resumed.step()
            results.append({n: p.detach().clone() for n, p in model.named_parameters()})
        for name, value in results[0].items():
            torch.testing.assert_close(results[1][name], value, rtol=1e-6, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
