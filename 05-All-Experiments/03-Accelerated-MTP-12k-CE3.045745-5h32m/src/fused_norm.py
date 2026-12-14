"""Track C N1 (plan 03): residual add + RMSNorm whose backward does one pass.

In the reference block, the MLP's input is ``s = x + attn_out`` and the MLP
normalizes it. Inductor fuses the forward (add + norm) into one kernel. Its
backward needs two: a row kernel for ``ds`` (plus the residual gradient), then a
column reduction that re-reads ``s`` and the incoming gradient for the weight
gradient (``triton_red_fused__to_copy_mul_sum_2``, 0.208 ms per call on the A10G;
ledger rows 34, 65).

``add_rms_norm`` keeps the forward as plain ops, so Inductor still fuses it, and
replaces the backward with one Triton pass. Each program normalizes a block of
rows again (recomputing ``rstd`` from ``s``), writes ``ds + ds_residual`` and
keeps a partial weight-gradient sum, reduced at the end over programs.

Math (FP32 inside the kernel), with ``r = (mean(s**2) + eps) ** -0.5``,
``xhat = s * r`` and ``g = dy * w``::

    ds = r * (g - xhat * mean(g * xhat)) + ds_residual
    dw = sum over rows of dy * xhat

Outside CUDA the backward runs the same formula with torch ops, which the CPU
tests compare with autograd of the reference ops.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only environments: the torch backward is used
    triton = None
    tl = None

KERNEL_DTYPES = (torch.bfloat16, torch.float16)
DEFAULT_PROGRAMS = 320  # 4 per SM on 80 SMs; each program sums its rows' dw


def add_rms_norm_backward_reference(dy, ds_res, s, w, eps):
    """(ds_total, dw) of ``y = rms_norm(s, w)`` plus the residual gradient."""
    s32 = s.float()
    r = torch.rsqrt(s32.square().mean(-1, keepdim=True) + eps)
    xhat = s32 * r
    g = dy.float() * w.float()
    ds = r * (g - xhat * (g * xhat).mean(-1, keepdim=True)) + ds_res.float()
    dw = (dy.float() * xhat).sum(0)
    return ds.to(s.dtype), dw.to(w.dtype)


if triton is not None:

    @triton.jit
    def _add_rms_norm_backward_kernel(
        dy_ptr,
        dres_ptr,
        s_ptr,
        w_ptr,
        ds_ptr,
        dw_partial_ptr,
        M,
        N,
        eps,
        rows_per_program,
        stride_dy,
        stride_dres,
        stride_s,
        stride_ds,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dw = tl.zeros((BLOCK_N,), dtype=tl.float32)
        row_start = pid * rows_per_program
        row_end = tl.minimum(row_start + rows_per_program, M)
        for row in range(row_start, row_end):
            s = tl.load(s_ptr + row * stride_s + cols, mask=mask, other=0.0)
            s = s.to(tl.float32)
            dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0)
            dy = dy.to(tl.float32)
            dres = tl.load(dres_ptr + row * stride_dres + cols, mask=mask, other=0.0)
            r = 1.0 / tl.sqrt(tl.sum(s * s, axis=0) / N + eps)
            xhat = s * r
            g = dy * w
            ds = r * (g - xhat * (tl.sum(g * xhat, axis=0) / N)) + dres.to(tl.float32)
            tl.store(ds_ptr + row * stride_ds + cols, ds, mask=mask)
            dw += dy * xhat
        tl.store(dw_partial_ptr + pid * N + cols, dw, mask=mask)


def launch_add_rms_norm_backward(dy, ds_res, s, w, eps, programs=DEFAULT_PROGRAMS):
    """(ds_total, dw) with the Triton kernel for 2-D ``dy``, ``ds_res``, ``s``."""
    m, n = s.shape
    programs = max(1, min(programs, m))
    rows = triton.cdiv(m, programs)
    ds = torch.empty_like(s)
    partial = torch.empty((programs, n), device=s.device, dtype=torch.float32)
    _add_rms_norm_backward_kernel[(programs,)](
        dy,
        ds_res,
        s,
        w,
        ds,
        partial,
        m,
        n,
        eps,
        rows,
        dy.stride(0),
        ds_res.stride(0),
        s.stride(0),
        ds.stride(0),
        BLOCK_N=triton.next_power_of_2(n),
    )
    return ds, partial.sum(0).to(w.dtype)


@torch.library.custom_op("miniple::add_rms_norm_backward", mutates_args=())
def add_rms_norm_backward(
    dy: torch.Tensor,
    ds_res: torch.Tensor,
    s: torch.Tensor,
    w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One-pass backward of ``rms_norm(s, w)`` plus the residual gradient."""
    usable = (
        triton is not None
        and s.is_cuda
        and s.dtype in KERNEL_DTYPES
        and s.stride(-1) == 1
        and dy.stride(-1) == 1
        and ds_res.stride(-1) == 1
    )
    if not usable:
        return add_rms_norm_backward_reference(dy, ds_res, s, w, eps)
    return launch_add_rms_norm_backward(dy, ds_res, s, w, eps)


@add_rms_norm_backward.register_fake
def _(dy, ds_res, s, w, eps):
    return torch.empty_like(s), torch.empty_like(w)


class _AddRMSNorm(torch.autograd.Function):
    """``s = x + delta; y = rms_norm(s, w)`` returning (s, y)."""

    @staticmethod
    def forward(ctx, x, delta, w, eps):
        s = x + delta
        y = F.rms_norm(s, (s.shape[-1],), w, eps)
        ctx.save_for_backward(s, w)
        ctx.eps = eps
        return s, y

    @staticmethod
    def backward(ctx, ds_out, dy):
        s, w = ctx.saved_tensors
        n = s.shape[-1]
        if ds_out is None:
            ds_out = torch.zeros_like(s)
        if dy is None:
            dy = torch.zeros_like(s)
        ds, dw = add_rms_norm_backward(
            dy.reshape(-1, n).contiguous(),
            ds_out.reshape(-1, n).contiguous(),
            s.reshape(-1, n),
            w,
            ctx.eps,
        )
        ds = ds.view(s.shape)
        return ds, ds, dw, None


def add_rms_norm(
    x: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """(x + delta, rms_norm(x + delta, weight)) with the one-pass backward."""
    if x.dtype != delta.dtype:
        raise ValueError("x and delta must have the same dtype (the residual stream's)")
    return _AddRMSNorm.apply(x, delta, weight, eps)
