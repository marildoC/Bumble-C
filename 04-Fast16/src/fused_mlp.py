"""Track C A7a: ReLU² MLP backward with the activation gradient in the GEMM epilogue.

The MLP computes ``y = fc2(relu(h)**2)`` with ``h = fc1(norm(x))``. The reference
backward writes ``da = dy @ W2`` to memory and then runs a separate pointwise
kernel ``dh = where(h <= 0, 0, da * 2 * relu(h))``. Here one Triton GEMM computes
``da`` and applies that expression in its epilogue, so ``da`` never reaches
memory (plan 02, section 3).

Rounding is the reference's: ``da`` is rounded to the output dtype (as a BF16
GEMM output would be), then ``da * 2 * h`` is computed in FP32 and rounded once
(``*2`` is exact). Only the GEMM's summation order differs.

The forward runs the reference ops and saves the same tensors, so Inductor keeps
fusing ReLU² into the fc1 epilogue. Outside CUDA (and for FP32 inputs) the op
falls back to the reference composition, which the CPU tests use.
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

# Best Inductor templates for this layout in the A10G autotuning (run 8); they
# include the RTX 3090 reference winner (BM128 BN64 BK32, 3 stages, 4 warps) and
# fit the 101,376-byte shared memory of sm_86.
AUTOTUNE_CONFIGS = (
    {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "num_stages": 3, "num_warps": 4},
    {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "num_stages": 3, "num_warps": 4},
    {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "num_stages": 2, "num_warps": 4},
    {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "num_stages": 3, "num_warps": 4},
    {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "num_stages": 3, "num_warps": 4},
)


def relu2_grad_reference(dy: torch.Tensor, w2: torch.Tensor, h: torch.Tensor):
    """``dh`` for ``y = relu(h)**2 @ w2.T`` with the reference ops and roundings."""
    da = dy @ w2
    return torch.where(h <= 0, 0.0, da * (2 * h))


if triton is not None:

    @triton.jit
    def _relu2_grad_mm_kernel(
        a_ptr,
        b_ptr,
        h_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_hm,
        stride_hn,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        # Grouped tile order: GROUP_M row blocks share the same B columns in L2.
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
        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(tl.cdiv(K, BLOCK_K)):
            k_left = K - k * BLOCK_K
            a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < k_left)
            b_mask = (offs_k[:, None] < k_left) & (offs_n[None, :] < N)
            a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            b = tl.load(b_ptrs, mask=b_mask, other=0.0)
            acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        h_ptrs = h_ptr + offs_m[:, None] * stride_hm + offs_n[None, :] * stride_hn
        h = tl.load(h_ptrs, mask=mask, other=0.0).to(tl.float32)
        # Round da like the reference GEMM output, then one rounding of da*2*h.
        da = acc.to(c_ptr.dtype.element_ty).to(tl.float32)
        # threshold_backward: h <= 0 gives 0; NaN h keeps the (NaN) product.
        dh = tl.where(h <= 0.0, 0.0, da * (2.0 * h))
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, dh.to(c_ptr.dtype.element_ty), mask=mask)

    _relu2_grad_mm_autotuned = triton.autotune(
        configs=[
            triton.Config(
                {k: c[k] for k in ("BLOCK_M", "BLOCK_N", "BLOCK_K")} | {"GROUP_M": 8},
                num_stages=c["num_stages"],
                num_warps=c["num_warps"],
            )
            for c in AUTOTUNE_CONFIGS
        ],
        key=["M", "N", "K"],
    )(_relu2_grad_mm_kernel)


# Weight-gradient GEMM with K = tokens (40,960): the Inductor template that wins
# this shape on the A10G and the RTX 3090 is BM128 BN64 BK32 (ledger row 25).
WGRAD_AUTOTUNE_CONFIGS = (
    {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "num_stages": 3, "num_warps": 4},
    {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "num_stages": 3, "num_warps": 4},
    {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "num_stages": 3, "num_warps": 4},
    {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "num_stages": 3, "num_warps": 4},
    {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "num_stages": 3, "num_warps": 4},
)

if triton is not None:

    @triton.jit
    def _relu2_wgrad_mm_kernel(
        dy_ptr,
        h_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_dyk,
        stride_dym,
        stride_hk,
        stride_hn,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """C[M, N] = dy[K, M]^T @ bf16(relu(h[K, N])**2): dW2 without a saved ``a``.

        The prologue rounds ``relu(h)**2`` to the input dtype exactly as the
        reference stores ``a``, so only the GEMM's summation order differs.
        """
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
        offs_k = tl.arange(0, BLOCK_K)
        # dy^T tile [BLOCK_M, BLOCK_K]: element (m, k) is dy[k, m].
        a_ptrs = dy_ptr + offs_m[:, None] * stride_dym + offs_k[None, :] * stride_dyk
        b_ptrs = h_ptr + offs_k[:, None] * stride_hk + offs_n[None, :] * stride_hn
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(tl.cdiv(K, BLOCK_K)):
            k_left = K - k * BLOCK_K
            a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < k_left)
            b_mask = (offs_k[:, None] < k_left) & (offs_n[None, :] < N)
            a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            h = tl.load(b_ptrs, mask=b_mask, other=0.0)
            relu = tl.maximum(h.to(tl.float32), 0.0)
            b = (relu * relu).to(h.dtype)  # the reference's stored a = relu(h)**2
            acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K * stride_dyk
            b_ptrs += BLOCK_K * stride_hk
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=mask)

    _relu2_wgrad_mm_autotuned = triton.autotune(
        configs=[
            triton.Config(
                {k: c[k] for k in ("BLOCK_M", "BLOCK_N", "BLOCK_K")} | {"GROUP_M": 8},
                num_stages=c["num_stages"],
                num_warps=c["num_warps"],
            )
            for c in WGRAD_AUTOTUNE_CONFIGS
        ],
        key=["M", "N", "K"],
    )(_relu2_wgrad_mm_kernel)


def launch_relu2_wgrad_mm(dy, h, out, kernel=None, **meta):
    """Launch dW2 = dy^T @ relu(h)**2 for 2-D ``dy`` [K, M] and ``h`` [K, N]."""
    k, m = dy.shape
    n = h.shape[1]

    def grid(args):
        return (triton.cdiv(m, args["BLOCK_M"]) * triton.cdiv(n, args["BLOCK_N"]),)

    kernel = _relu2_wgrad_mm_autotuned if kernel is None else kernel
    kernel[grid](
        dy,
        h,
        out,
        m,
        n,
        k,
        dy.stride(0),
        dy.stride(1),
        h.stride(0),
        h.stride(1),
        out.stride(0),
        out.stride(1),
        **meta,
    )
    return out


def relu2_wgrad_reference(dy: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """``dy.T @ relu(h)**2`` with the reference ops (``a`` rounded to h's dtype)."""
    return dy.t() @ F.relu(h).square()


def launch_relu2_grad_mm(dy, w2, h, out, kernel=None, **meta):
    """Launch the kernel (autotuned by default) for 2-D ``dy``, ``w2``, ``h``."""
    m, k = dy.shape
    n = w2.shape[1]

    def grid(args):
        return (triton.cdiv(m, args["BLOCK_M"]) * triton.cdiv(n, args["BLOCK_N"]),)

    kernel = _relu2_grad_mm_autotuned if kernel is None else kernel
    kernel[grid](
        dy,
        w2,
        h,
        out,
        m,
        n,
        k,
        dy.stride(0),
        dy.stride(1),
        w2.stride(0),
        w2.stride(1),
        h.stride(0),
        h.stride(1),
        out.stride(0),
        out.stride(1),
        **meta,
    )
    return out


def use_kernel(dy: torch.Tensor, w2: torch.Tensor, h: torch.Tensor) -> bool:
    return (
        triton is not None
        and dy.is_cuda
        and dy.dtype in KERNEL_DTYPES
        and dy.dtype == w2.dtype == h.dtype
    )


@torch.library.triton_op("miniple::relu2_grad_mm", mutates_args=())
def relu2_grad_mm(dy: torch.Tensor, w2: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """``where(h <= 0, 0, (dy @ w2) * 2h)`` with ``da`` kept on chip (CUDA)."""
    if not use_kernel(dy, w2, h):
        return relu2_grad_reference(dy, w2, h)
    out = torch.empty((dy.shape[0], w2.shape[1]), device=dy.device, dtype=dy.dtype)
    kernel = torch.library.wrap_triton(_relu2_grad_mm_autotuned)
    return launch_relu2_grad_mm(dy, w2, h, out, kernel=kernel)


@torch.library.triton_op("miniple::relu2_wgrad_mm", mutates_args=())
def relu2_wgrad_mm(dy: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """``dy.T @ relu(h)**2`` with ``relu(h)**2`` computed while loading ``h`` (CUDA)."""
    usable = (
        triton is not None
        and dy.is_cuda
        and dy.dtype in KERNEL_DTYPES
        and dy.dtype == h.dtype
    )
    if not usable:
        return relu2_wgrad_reference(dy, h)
    out = torch.empty((dy.shape[1], h.shape[1]), device=dy.device, dtype=dy.dtype)
    kernel = torch.library.wrap_triton(_relu2_wgrad_mm_autotuned)
    return launch_relu2_wgrad_mm(dy, h, out, kernel=kernel)


class _ReLU2Linear(torch.autograd.Function):
    """``y = F.linear(relu(h)**2, w2)`` with the fused activation gradient."""

    @staticmethod
    def forward(ctx, h, w2):
        a = F.relu(h).square()
        ctx.save_for_backward(h, a, w2)
        return F.linear(a, w2)

    @staticmethod
    def backward(ctx, dy):
        h, a, w2 = ctx.saved_tensors
        dy2 = dy.reshape(-1, dy.shape[-1])
        grad_w2 = dy2.t().mm(a.reshape(-1, a.shape[-1]))
        grad_h = relu2_grad_mm(dy2, w2, h.reshape(-1, h.shape[-1]))
        return grad_h.view(h.shape), grad_w2


class _ReLU2LinearSaveH(torch.autograd.Function):
    """A7b-lite: as ``_ReLU2Linear`` but saves only ``h``, never ``a = relu(h)**2``.

    Inductor sometimes drops the saved ``a`` and rebuilds it with a separate
    full-size kernel before the dW2 GEMM (ledger rows 62, 64). Here the backward
    never needs ``a``: dW2 recomputes it while loading ``h``.
    """

    @staticmethod
    def forward(ctx, h, w2):
        ctx.save_for_backward(h, w2)
        return F.linear(F.relu(h).square(), w2)

    @staticmethod
    def backward(ctx, dy):
        h, w2 = ctx.saved_tensors
        dy2 = dy.reshape(-1, dy.shape[-1])
        h2 = h.reshape(-1, h.shape[-1])
        grad_w2 = relu2_wgrad_mm(dy2, h2)
        grad_h = relu2_grad_mm(dy2, w2, h2)
        return grad_h.view(h.shape), grad_w2


def relu2_linear(
    h: torch.Tensor, weight: torch.Tensor, save_h_only: bool = False
) -> torch.Tensor:
    """``fc2(relu(h)**2)`` for ``weight = fc2.weight``, with the fused backward.

    Under autocast the weight is cast outside the Function, as autocast casts it
    for ``fc2``; its FP32 gradient then goes through the same cast backward.

    The Function gets ``h`` flattened to 2-D ([tokens, d_ff]). With the model's
    3-D ``h`` Inductor saves only ``h`` and recomputes ``relu(h)**2`` in the
    backward with an extra full-size pass (about 1 ms per call on the A10G;
    ledger row 62); with a 2-D ``h`` it saves both, like the reference MLP.
    ``save_h_only`` (``mlp_backend="fused_prologue"``, A7b-lite) saves only ``h``
    and recomputes ``relu(h)**2`` inside the dW2 GEMM instead.
    """
    device_type = h.device.type
    if torch.is_autocast_enabled(device_type):
        weight = weight.to(torch.get_autocast_dtype(device_type))
    flat = h.reshape(-1, h.shape[-1])
    function = _ReLU2LinearSaveH if save_h_only else _ReLU2Linear
    y = function.apply(flat, weight)
    return y.view(*h.shape[:-1], y.shape[-1])
