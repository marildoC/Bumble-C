"""Checks for A5: the sink gradient reuses FlashAttention's backward row sum.

CPU: FlashAttention is replaced by a small, independent implementation of the
FA2 forward/backward contract (out + LSE; backward from dO, O and the given LSE,
returning rowsum(dO * O) padded to a multiple of 128, as flash-attn 2.8.3 does).
The sink adapter is then compared with the separate SDPA sink path, with the
flag on and off. CUDA: the same comparison with the real FlashAttention.
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import attention_sinks

FLASH_CUDA = torch.cuda.is_available() and attention_sinks.FLASH_ATTN_AVAILABLE


def scores_and_mask(q, k, scale, window_left):
    """[B, H, T, T] scores of [B, T, H, D] queries and GQA keys, causal + window."""
    repeat = q.shape[2] // k.shape[2]
    keys = k.repeat_interleave(repeat, dim=2)
    scores = torch.einsum("bihd,bjhd->bhij", q, keys) * scale
    t = q.shape[1]
    i = torch.arange(t, device=q.device)[:, None]
    j = torch.arange(t, device=q.device)[None, :]
    mask = j <= i
    if window_left >= 0:
        mask &= (i - j) <= window_left
    return scores, mask


def fake_flash_forward(q, k, v, dropout_p, scale, causal, window_left, *rest):
    scores, mask = scores_and_mask(q, k, scale, window_left)
    scores = scores.masked_fill(~mask, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)  # [B, H, T]
    probs = torch.exp(scores - lse[..., None])
    values = v.repeat_interleave(q.shape[2] // v.shape[2], dim=2)
    out = torch.einsum("bhij,bjhd->bihd", probs, values)
    return out, lse, None, torch.zeros(2, dtype=torch.int64)


def fake_flash_backward(
    dout, q, k, v, out, lse, dq, dk, dv, dropout_p, scale, causal, window_left, *rest,
    **kwargs,
):  # fmt: skip
    """FA2 backward: P from the given LSE, D = rowsum(dO * O), dS = P * (dP - D)."""
    scores, mask = scores_and_mask(q, k, scale, window_left)
    probs = torch.exp(scores - lse[..., None]).masked_fill(~mask, 0.0)
    repeat = q.shape[2] // k.shape[2]
    keys = k.repeat_interleave(repeat, dim=2)
    values = v.repeat_interleave(repeat, dim=2)
    rowsum = (dout.float() * out.float()).sum(-1).transpose(1, 2)  # [B, H, T]
    d_probs = torch.einsum("bihd,bjhd->bhij", dout, values)
    d_scores = probs * (d_probs - rowsum[..., None])
    dq.copy_(torch.einsum("bhij,bjhd->bihd", d_scores, keys) * scale)
    dk_full = torch.einsum("bhij,bihd->bjhd", d_scores, q) * scale
    dv_full = torch.einsum("bhij,bihd->bjhd", probs, dout)
    b, t, hkv, d = k.shape
    dk.copy_(dk_full.reshape(b, t, hkv, repeat, d).sum(3))
    dv.copy_(dv_full.reshape(b, t, hkv, repeat, d).sum(3))
    padded = -(-t // 128) * 128
    softmax_d = torch.full((b, q.shape[2], padded), float("nan"))
    if dropout_p == 0.0:  # with dropout the stub returns garbage on purpose
        softmax_d[..., :t] = rowsum
    return softmax_d


def sdpa_reference(q, k, v, sink, window_left):
    """The independent SDPA sink path ([B, H, T, D] layout, expanded KV heads)."""
    repeat = q.shape[2] // k.shape[2]
    qs = q.transpose(1, 2)
    ks = k.transpose(1, 2).repeat_interleave(repeat, dim=1)
    vs = v.transpose(1, 2).repeat_interleave(repeat, dim=1)
    _, mask = scores_and_mask(q, k, 1.0, window_left)
    out = attention_sinks.sdpa_attention_with_sink(qs, ks, vs, sink, mask=mask)
    return out.transpose(1, 2)


def sdpa_fn(window_left, cast=None):
    """The SDPA sink path as a function of (q, k, v, sink)."""

    def run(q, k, v, sink):
        if cast is not None:
            q, k, v = q.to(cast), k.to(cast), v.to(cast)
        return sdpa_reference(q, k, v, sink, window_left)

    return run


def flash_fn(use_flash_rowsum, window_left, dropout_p=0.0):
    """The FlashAttention sink adapter as a function of (q, k, v, sink)."""

    def run(q, k, v, sink):
        return attention_sinks.flash_attention_with_sink(
            q, k, v, sink, dropout_p, window_left, use_flash_rowsum
        )

    return run


NAMES = ("out", "dq", "dk", "dv", "dsink")


def inputs(head_dim, seed=0, t=5):
    generator = torch.Generator().manual_seed(seed)
    shape = (2, t, 4, head_dim)
    kv_shape = (2, t, 2, head_dim)
    q = torch.randn(shape, generator=generator)
    k = torch.randn(kv_shape, generator=generator)
    v = torch.randn(kv_shape, generator=generator)
    sink = torch.randn(4, generator=generator)
    grad = torch.randn(shape, generator=generator)
    return q, k, v, sink, grad


def gradients(fn, q, k, v, sink, grad):
    leaves = [x.clone().requires_grad_(True) for x in (q, k, v, sink)]
    out = fn(*leaves)
    out.backward(grad)
    return [out.detach()] + [x.grad for x in leaves]


class FlashSinkCpuTests(unittest.TestCase):
    def setUp(self):
        stubs = (
            patch.object(attention_sinks, "_wrapped_flash_attn_forward", fake_flash_forward),
            patch.object(attention_sinks, "_wrapped_flash_attn_backward", fake_flash_backward),
        )  # fmt: skip
        for stub in stubs:
            stub.start()
            self.addCleanup(stub.stop)

    def test_matches_the_sdpa_sink_path_with_flag_on_and_off(self):
        # head_dim 8: no padding; head_dim 6: padded to 8 inside the adapter.
        for head_dim in (8, 6):
            for window_left in (-1, 2):
                q, k, v, sink, grad = inputs(head_dim)
                expected = gradients(sdpa_fn(window_left), q, k, v, sink, grad)
                for flag in (False, True):
                    actual = gradients(flash_fn(flag, window_left), q, k, v, sink, grad)
                    for name, a, e in zip(NAMES, actual, expected):
                        with self.subTest(d=head_dim, w=window_left, flag=flag, x=name):
                            torch.testing.assert_close(a, e, rtol=1e-4, atol=1e-5)

    def test_flag_changes_only_the_source_of_the_row_sum(self):
        q, k, v, sink, grad = inputs(8, seed=1, t=130)  # padded to 256 by the stub
        off = gradients(flash_fn(False, -1), q, k, v, sink, grad)
        on = gradients(flash_fn(True, -1), q, k, v, sink, grad)
        for a, b in zip(off[:4], on[:4]):
            self.assertTrue(torch.equal(a, b))  # out, dq, dk, dv untouched
        torch.testing.assert_close(on[4], off[4], rtol=1e-6, atol=1e-7)
        self.assertTrue(torch.isfinite(on[4]).all())  # NaN padding never read

    def test_dropout_keeps_the_recomputed_row_sum(self):
        q, k, v, sink, grad = inputs(8, seed=2)
        # The stub returns an all-NaN row sum when dropout > 0; the flag must not use it.
        on = gradients(flash_fn(True, -1, dropout_p=0.1), q, k, v, sink, grad)
        off = gradients(flash_fn(False, -1, dropout_p=0.1), q, k, v, sink, grad)
        self.assertTrue(torch.isfinite(on[4]).all())
        self.assertTrue(torch.equal(on[4], off[4]))

    def test_config_values(self):
        from model import MiniPLEConfig

        with self.assertRaises(ValueError):
            MiniPLEConfig(attn_sink_rowsum="cached").validate()
        self.assertEqual(MiniPLEConfig().attn_sink_rowsum, "recompute")


@unittest.skipUnless(FLASH_CUDA, "needs CUDA and flash-attn")
class FlashSinkCudaTests(unittest.TestCase):
    def test_real_flash_attention_against_sdpa_with_flag_on_and_off(self):
        torch.manual_seed(3)
        for window_left in (-1, 255):
            shape, kv_shape = (2, 512, 8, 64), (2, 512, 2, 64)
            q = torch.randn(shape, device="cuda").bfloat16()
            k = torch.randn(kv_shape, device="cuda").bfloat16()
            v = torch.randn(kv_shape, device="cuda").bfloat16()
            sink = torch.randn(8, device="cuda")
            grad = torch.randn(shape, device="cuda").bfloat16()
            expected = gradients(
                sdpa_fn(window_left, cast=torch.float32), q, k, v, sink, grad.float()
            )
            results = {}
            for flag in (False, True):
                results[flag] = gradients(
                    flash_fn(flag, window_left), q, k, v, sink, grad
                )
                for name, a, e in zip(NAMES, results[flag], expected):
                    with self.subTest(window=window_left, flag=flag, name=name):
                        # BF16 inputs and outputs: ~3 significant digits.
                        torch.testing.assert_close(
                            a.float(), e.float(), rtol=2e-2, atol=2e-2
                        )
            # The flag only changes where dsink's row sum comes from. The forward
            # is deterministic, so out must be bit-identical. FlashAttention-2's
            # backward (deterministic=False, as in attention_sinks.py) accumulates
            # dq with atomics, so q/k/v gradients may differ between any two calls
            # by BF16 rounding of a reordered FP32 sum: at most ~1 BF16 ulp.
            self.assertTrue(torch.equal(results[False][0], results[True][0]), "out")
            for name, a, b in zip(NAMES[1:4], results[False][1:4], results[True][1:4]):
                with self.subTest(
                    window=window_left, name=name, check="flag on vs off"
                ):
                    torch.testing.assert_close(
                        b.float(), a.float(), rtol=2**-7, atol=1e-4
                    )
            torch.testing.assert_close(
                results[True][4], results[False][4], rtol=1e-5, atol=1e-6
            )


if __name__ == "__main__":
    unittest.main()
