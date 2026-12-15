"""Track C N2a: one-pass forward for N1 (``--norm-backend fused_fwd``).

N1 (fused_norm.py) returns ``s = x + delta`` and ``y = rms_norm(s, w)`` from plain
ops so that Inductor fuses the forward. Under A11 Inductor emits two kernels for
it: the norm kernel reads x and delta and writes only y, and a separate add
reads them again to write s (``triton_poi_fused_add_17``, 11.2 ms/update). The
following residual add then re-reads x and delta instead of s
(``triton_poi_fused_add_18`` adds three tensors, 14.5 ms/update; trace of ledger
row 77, RTX 3090 at 350 W).

Here one Triton kernel reads x and delta once and writes s and y; the backward
is N1's one-pass backward, unchanged. The forward rounds s to the activation
dtype before normalizing it, as the eager reference block does (Inductor's
fused N1 forward normalized the unrounded FP32 sum), then computes
``y = s * rsqrt(mean(s**2) + eps) * w`` in FP32 and rounds once. Outside CUDA
the op runs the plain ops, which the CPU tests use.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fused_norm import _AddRMSNorm

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only environments: the plain ops are used
    triton = None
    tl = None

BACKEND = "fused_fwd"
KERNEL_DTYPES = (torch.float16, torch.bfloat16)
AUTOTUNE_CONFIGS = (
    {"BLOCK_M": 1, "num_warps": 4},
    {"BLOCK_M": 2, "num_warps": 4},
    {"BLOCK_M": 4, "num_warps": 4},
    {"BLOCK_M": 4, "num_warps": 8},
    {"BLOCK_M": 8, "num_warps": 8},
)


def add_rms_norm_forward_reference(x, delta, w, eps):
    """``(s, rms_norm(s, w))`` with ``s = x + delta``: the reference ops."""
    s = x + delta
    return s, F.rms_norm(s, (s.shape[-1],), w, eps)


if triton is not None:

    @triton.jit
    def _add_rms_norm_forward_kernel(
        x_ptr,
        d_ptr,
        w_ptr,
        s_ptr,
        y_ptr,
        M,
        N,
        eps,
        stride_x,
        stride_d,
        stride_s,
        stride_y,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.arange(0, BLOCK_N)
        mask = (rows[:, None] < M) & (cols[None, :] < N)
        x = tl.load(
            x_ptr + rows[:, None] * stride_x + cols[None, :], mask=mask, other=0.0
        )
        d = tl.load(
            d_ptr + rows[:, None] * stride_d + cols[None, :], mask=mask, other=0.0
        )
        s = (x.to(tl.float32) + d.to(tl.float32)).to(s_ptr.dtype.element_ty)
        tl.store(s_ptr + rows[:, None] * stride_s + cols[None, :], s, mask=mask)
        sf = s.to(tl.float32)
        r = tl.rsqrt(tl.sum(sf * sf, axis=1) / N + eps)
        w = tl.load(w_ptr + cols, mask=cols < N, other=0.0).to(tl.float32)
        y = sf * r[:, None] * w[None, :]
        y_ptrs = y_ptr + rows[:, None] * stride_y + cols[None, :]
        tl.store(y_ptrs, y.to(y_ptr.dtype.element_ty), mask=mask)

    _add_rms_norm_forward_autotuned = triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": c["BLOCK_M"]}, num_warps=c["num_warps"])
            for c in AUTOTUNE_CONFIGS
        ],
        key=["M", "N"],
    )(_add_rms_norm_forward_kernel)


def launch_add_rms_norm_forward(x, delta, w, eps, s, y, kernel=None, **meta):
    """Fill ``s`` and ``y`` from 2-D ``x`` and ``delta`` (unit column stride)."""
    m, n = x.shape

    def grid(meta_args):
        return (triton.cdiv(m, meta_args["BLOCK_M"]),)

    kernel = _add_rms_norm_forward_autotuned if kernel is None else kernel
    kernel[grid](
        x, delta, w, s, y, m, n, eps,
        x.stride(0), delta.stride(0), s.stride(0), y.stride(0),
        BLOCK_N=triton.next_power_of_2(n), **meta,
    )  # fmt: skip
    return s, y


@torch.library.triton_op("miniple::add_rms_norm_forward", mutates_args=())
def add_rms_norm_forward(
    x: torch.Tensor, delta: torch.Tensor, w: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(x + delta, rms_norm(x + delta, w))`` from one pass over x and delta (CUDA)."""
    usable = (
        triton is not None
        and x.is_cuda
        and x.dtype in KERNEL_DTYPES
        and delta.dtype == x.dtype
        and x.stride(-1) == 1
        and delta.stride(-1) == 1
    )
    if not usable:
        return add_rms_norm_forward_reference(x, delta, w, eps)
    n = x.shape[-1]
    x2, d2 = x.reshape(-1, n), delta.reshape(-1, n)
    s = torch.empty(x2.shape, device=x.device, dtype=x.dtype)
    y = torch.empty_like(s)
    kernel = torch.library.wrap_triton(_add_rms_norm_forward_autotuned)
    launch_add_rms_norm_forward(x2, d2, w, eps, s, y, kernel=kernel)
    return s.view(x.shape), y.view(x.shape)


class _AddRMSNormOnePass(_AddRMSNorm):
    """N1 with the one-pass forward; the backward is N1's (inherited)."""

    @staticmethod
    def forward(ctx, x, delta, w, eps):
        s, y = add_rms_norm_forward(x, delta, w, eps)
        ctx.save_for_backward(s, w)
        ctx.eps = eps
        return s, y


def add_rms_norm_one_pass(
    x: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """(x + delta, rms_norm(x + delta, weight)): one-pass forward and backward."""
    if x.dtype != delta.dtype:
        raise ValueError("x and delta must have the same dtype (the residual stream's)")
    return _AddRMSNormOnePass.apply(x, delta, weight, eps)
