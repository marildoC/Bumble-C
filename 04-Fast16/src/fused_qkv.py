"""Track C #4: the fused q/k/v projection's backward without the gradient ``cat``.

The model projects ``h`` with one ``qkv_proj`` and splits the result into q, k
and v. Autograd's backward of that split concatenates dq, dk and dv into one
[tokens, 768] buffer (the ``triton_poi_fused_cat_*`` kernels, ≈ 23 ms per update
on the A10G; ledger rows 34, 65), which the dx and dW GEMMs then read.

Here a Function returns q, k and v as views of the projection output, and its
backward never builds that buffer:

* ``dh = dq @ Wq + dk @ Wk + dv @ Wv`` in one Triton GEMM that reads the three
  gradients in turn along K (one output write, the same K order as the cat);
* ``dW`` as three GEMMs written straight into the row slices of one output.

Only the GEMMs' summation order can differ from the reference. Outside CUDA (and
for FP32 inputs) the op runs the reference composition, which the CPU tests use.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only environments: the reference fallback is used
    triton = None
    tl = None

KERNEL_DTYPES = (torch.bfloat16, torch.float16)
# dh = dqkv @ W: [40,960 x 768] @ [768 x 640], the shape of the reference's
# Inductor template for this GEMM (triton_tem_fused_mm_19 in the A10G trace).
DX_AUTOTUNE_CONFIGS = (
    {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "num_stages": 3, "num_warps": 4},
    {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "num_stages": 3, "num_warps": 4},
    {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "num_stages": 3, "num_warps": 4},
    {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "num_stages": 3, "num_warps": 4},
)


def qkv_backward_reference(dq, dk, dv, h, w):
    """(dh, dW) with the reference ops: concatenate, then two GEMMs."""
    dqkv = torch.cat([dq, dk, dv], dim=-1)
    return dqkv @ w, dqkv.t() @ h


if triton is not None:

    @triton.jit
    def _accumulate_source(
        acc,
        a_ptr,
        stride_am,
        stride_ak,
        w_ptr,
        stride_wk,
        stride_wn,
        offs_m,
        offs_n,
        M,
        N,
        K,
        BLOCK_K: tl.constexpr,
    ):
        """acc += A[offs_m, :K] @ W[:K, offs_n] for one of the three sources."""
        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        w_ptrs = w_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn
        for k in range(tl.cdiv(K, BLOCK_K)):
            k_left = K - k * BLOCK_K
            a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < k_left)
            w_mask = (offs_k[:, None] < k_left) & (offs_n[None, :] < N)
            a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            w = tl.load(w_ptrs, mask=w_mask, other=0.0)
            acc = tl.dot(a, w, acc)
            a_ptrs += BLOCK_K * stride_ak
            w_ptrs += BLOCK_K * stride_wk
        return acc

    @triton.jit
    def _qkv_dx_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        w_ptr,
        c_ptr,
        M,
        N,
        KQ,
        KK,
        KV,
        stride_qm,
        stride_qk,
        stride_km,
        stride_kk,
        stride_vm,
        stride_vk,
        stride_wk,
        stride_wn,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """C = [dq | dk | dv] @ W, reading the three blocks of K from three tensors."""
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc = _accumulate_source(
            acc, q_ptr, stride_qm, stride_qk, w_ptr, stride_wk, stride_wn,
            offs_m, offs_n, M, N, KQ, BLOCK_K,
        )  # fmt: skip
        acc = _accumulate_source(
            acc, k_ptr, stride_km, stride_kk, w_ptr + KQ * stride_wk, stride_wk,
            stride_wn, offs_m, offs_n, M, N, KK, BLOCK_K,
        )  # fmt: skip
        acc = _accumulate_source(
            acc, v_ptr, stride_vm, stride_vk, w_ptr + (KQ + KK) * stride_wk,
            stride_wk, stride_wn, offs_m, offs_n, M, N, KV, BLOCK_K,
        )  # fmt: skip
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=mask)

    _qkv_dx_autotuned = triton.autotune(
        configs=[
            triton.Config(
                {k: c[k] for k in ("BLOCK_M", "BLOCK_N", "BLOCK_K")} | {"GROUP_M": 8},
                num_stages=c["num_stages"],
                num_warps=c["num_warps"],
            )
            for c in DX_AUTOTUNE_CONFIGS
        ],
        key=["M", "N", "KQ", "KK", "KV"],
    )(_qkv_dx_kernel)


def launch_qkv_dx(dq, dk, dv, w, out, kernel=None, **meta):
    """out = [dq | dk | dv] @ w for 2-D inputs (the widths of dq, dk, dv split w's rows)."""
    m, kq = dq.shape
    kk, kv = dk.shape[1], dv.shape[1]
    n = w.shape[1]

    def grid(args):
        return (triton.cdiv(m, args["BLOCK_M"]) * triton.cdiv(n, args["BLOCK_N"]),)

    kernel = _qkv_dx_autotuned if kernel is None else kernel
    kernel[grid](
        dq,
        dk,
        dv,
        w,
        out,
        m,
        n,
        kq,
        kk,
        kv,
        dq.stride(0),
        dq.stride(1),
        dk.stride(0),
        dk.stride(1),
        dv.stride(0),
        dv.stride(1),
        w.stride(0),
        w.stride(1),
        out.stride(0),
        out.stride(1),
        **meta,
    )
    return out


def use_kernel(*tensors: torch.Tensor) -> bool:
    first = tensors[0]
    return (
        triton is not None
        and first.is_cuda
        and first.dtype in KERNEL_DTYPES
        and all(t.dtype == first.dtype for t in tensors)
    )


@torch.library.custom_op("miniple::qkv_proj_backward", mutates_args=())
def qkv_proj_backward(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    h: torch.Tensor,
    w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(dh, dW) of ``qkv = h @ w.T`` split into q, k, v, without concatenating."""
    if not use_kernel(dq, dk, dv, h, w):
        return qkv_backward_reference(dq, dk, dv, h, w)
    dh = torch.empty((h.shape[0], w.shape[1]), device=h.device, dtype=h.dtype)
    launch_qkv_dx(dq, dk, dv, w, dh)
    dw = torch.empty_like(w)
    start = 0
    for grad in (dq, dk, dv):
        width = grad.shape[1]
        torch.mm(grad.t(), h, out=dw[start : start + width])
        start += width
    return dh, dw


@qkv_proj_backward.register_fake
def _(dq, dk, dv, h, w):
    return h.new_empty((h.shape[0], w.shape[1])), torch.empty_like(w)


class _QKVProjection(torch.autograd.Function):
    """``F.linear(h, w).split(widths)`` with the concatenation-free backward."""

    @staticmethod
    def forward(ctx, h, w, widths):
        ctx.save_for_backward(h, w)
        return F.linear(h, w).split(widths, dim=-1)

    @staticmethod
    def backward(ctx, dq, dk, dv):
        h, w = ctx.saved_tensors
        width = h.shape[-1]
        grads = [g.reshape(-1, g.shape[-1]) for g in (dq, dk, dv)]
        dh, dw = qkv_proj_backward(*grads, h.reshape(-1, width), w)
        return dh.view(h.shape), dw, None


def qkv_projection(
    h: torch.Tensor, weight: torch.Tensor, widths: tuple[int, int, int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """q, k, v = ``qkv_proj(h).split(widths)``, with the fused backward.

    Under autocast, ``h`` and the weight are cast outside the Function, as autocast
    casts them for the linear; their gradients then go through the same casts.
    """
    device_type = h.device.type
    if torch.is_autocast_enabled(device_type):
        dtype = torch.get_autocast_dtype(device_type)
        h = h.to(dtype)
        weight = weight.to(dtype)
    return _QKVProjection.apply(h, weight, tuple(widths))
