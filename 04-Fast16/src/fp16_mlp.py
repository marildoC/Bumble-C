"""Track C M1: fused ReLU² MLP with FP16 accumulation (``--mlp-backend fused_fp16acc``).

Under A11 (``--dtype fp16 --fp16-accum``) Inductor runs the MLP GEMMs as cuBLAS
FP16-accumulating kernels (ATEN backend), so ReLU² cannot sit in a Triton
template epilogue any more. The forward writes ``h = x @ W1.T`` and a separate
kernel writes ``a = relu(h)**2`` (42.9 ms/update); the backward writes
``da = dy @ W2`` and a separate kernel computes ``dh`` (64.0 ms/update; trace
of ledger row 77, RTX 3090 at 350 W).

This module moves both elementwise passes into the epilogues of two Triton
GEMMs that accumulate in FP16, like the cuBLAS kernels they replace
(``tl.dot(..., out_dtype=tl.float16)``):

- forward: ``h = x @ W1.T``; the epilogue stores ``h`` and ``a = relu(h)**2``;
- backward: ``da = dy @ W2``; the epilogue stores
  ``dh = where(h <= 0, 0, da * 2h)``, so ``da`` never reaches memory.

``y = a @ W2.T``, ``dW2 = dy.T @ a``, ``dW1 = dh.T @ x`` and ``dx = dh @ W1``
stay cuBLAS calls (FP16 accumulation under ``--fp16-accum``), so the weight
gradients with K = 40,960 keep cuBLAS's accumulation.

Rounding points are the reference's: ``h`` and ``da`` are FP16 GEMM outputs;
``a`` and ``dh`` are computed in FP32 from them and rounded once. Only the
summation order of the two K = 640 GEMMs changes. BF16 inputs use an FP32
accumulator (tensor cores have no BF16 accumulator). Outside CUDA the ops run
the reference composition, which the CPU tests use.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fused_mlp import relu2_grad_reference

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only environments: the reference fallback is used
    triton = None
    tl = None

BACKEND = "fused_fp16acc"
# Backends with FP16-accumulating Triton GEMMs: M1 and M1-E (fp16_mlp_even.py).
A11_BACKENDS = (BACKEND, "fused_fp16acc_even")
KERNEL_DTYPES = (torch.float16, torch.bfloat16)

# FP16 accumulators take half the registers of FP32 ones, so larger tiles fit.
# The list includes cuBLAS's choice for these shapes (256x128, BK 32, 3 stages:
# ampere_h16816gemm_256x128_ldg8_stages_32x3 in the row 77 trace). Configs that
# exceed the 101,376-byte shared memory of sm_86 are skipped by the autotuner.
AUTOTUNE_CONFIGS = (
    {"BLOCK_M": 256, "BLOCK_N": 128, "BLOCK_K": 32, "num_stages": 3, "num_warps": 8},
    {"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 32, "num_stages": 3, "num_warps": 8},
    {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "num_stages": 4, "num_warps": 4},
    {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "num_stages": 2, "num_warps": 4},
    {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "num_stages": 3, "num_warps": 8},
    {"BLOCK_M": 64, "BLOCK_N": 256, "BLOCK_K": 32, "num_stages": 4, "num_warps": 4},
)


def fc1_relu2_reference(x: torch.Tensor, w1: torch.Tensor):
    """``(h, relu(h)**2)`` for ``h = x @ w1.T`` with the reference ops."""
    h = x @ w1.t()
    return h, F.relu(h).square()


def use_kernel(*tensors: torch.Tensor) -> bool:
    first = tensors[0]
    return (
        triton is not None
        and first.is_cuda
        and first.dtype in KERNEL_DTYPES
        and all(t.dtype == first.dtype for t in tensors)
    )


if triton is not None:

    @triton.jit
    def _relu2_gemm_kernel(
        a_ptr,
        b_ptr,
        h_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BACKWARD: tl.constexpr,
        FP16_ACC: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """C = A[M, K] @ B[K, N] with a ReLU² epilogue.

        Forward (BACKWARD=False): store h = C to h_ptr and relu(h)**2 to out_ptr.
        Backward (BACKWARD=True): C is da; read h and store
        where(h <= 0, 0, da * 2h) to out_ptr. h and out share the strides
        (stride_cm, stride_cn).
        """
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

        # Rows and columns past M and N wrap around for the loads (their
        # results are never stored), so only K needs a load mask.
        offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
        offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
        if FP16_ACC:
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float16)
        else:
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(tl.cdiv(K, BLOCK_K)):
            k_left = K - k * BLOCK_K
            a = tl.load(a_ptrs, mask=offs_k[None, :] < k_left, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k[:, None] < k_left, other=0.0)
            if FP16_ACC:
                acc = tl.dot(a, b, acc, out_dtype=tl.float16)
            else:
                acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        offsets = offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        if BACKWARD:
            h = tl.load(h_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            # Round da like the reference GEMM output, then one rounding of da*2h.
            da = acc.to(out_ptr.dtype.element_ty).to(tl.float32)
            # threshold_backward: h <= 0 gives 0; NaN h keeps the (NaN) product.
            dh = tl.where(h <= 0.0, 0.0, da * (2.0 * h))
            tl.store(out_ptr + offsets, dh.to(out_ptr.dtype.element_ty), mask=mask)
        else:
            h = acc.to(h_ptr.dtype.element_ty)  # the GEMM output rounding
            hf = h.to(tl.float32)
            relu = tl.where(hf < 0.0, 0.0, hf)  # keeps NaN, like torch.relu
            tl.store(h_ptr + offsets, h, mask=mask)
            a_out = (relu * relu).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + offsets, a_out, mask=mask)

    _relu2_gemm_autotuned = triton.autotune(
        configs=[
            triton.Config(
                {k: c[k] for k in ("BLOCK_M", "BLOCK_N", "BLOCK_K")} | {"GROUP_M": 8},
                num_stages=c["num_stages"],
                num_warps=c["num_warps"],
            )
            for c in AUTOTUNE_CONFIGS
        ],
        key=["M", "N", "K", "BACKWARD", "FP16_ACC"],
    )(_relu2_gemm_kernel)


def _launch(a, b, b_strides, n, h, out, backward, kernel, meta):
    """``C = a @ B`` into the ReLU² epilogue; ``B[k, n]`` is read at ``b_strides``."""
    if h.stride() != out.stride():
        raise ValueError("h and out must have the same strides")
    m, k = a.shape

    def grid(meta_args):
        return (
            triton.cdiv(m, meta_args["BLOCK_M"]) * triton.cdiv(n, meta_args["BLOCK_N"]),
        )

    kernel = _relu2_gemm_autotuned if kernel is None else kernel
    kernel[grid](
        a, b, h, out, m, n, k,
        a.stride(0), a.stride(1), b_strides[0], b_strides[1], out.stride(0), out.stride(1),
        BACKWARD=backward, FP16_ACC=a.dtype == torch.float16, **meta,
    )  # fmt: skip


def launch_fc1_relu2(x, w1, h, a, kernel=None, **meta):
    """Fill ``h`` and ``a`` [M, N] from 2-D ``x`` [M, K] and ``w1`` [N, K]."""
    # B = w1.T: element (k, n) is w1[n, k].
    strides = (w1.stride(1), w1.stride(0))
    _launch(x, w1, strides, w1.shape[0], h, a, False, kernel, meta)
    return h, a


def launch_relu2_grad(dy, w2, h, out, kernel=None, **meta):
    """Fill ``out`` [M, N] from 2-D ``dy`` [M, K], ``w2`` [K, N] and ``h`` [M, N]."""
    strides = (w2.stride(0), w2.stride(1))
    _launch(dy, w2, strides, w2.shape[1], h, out, True, kernel, meta)
    return out


@torch.library.triton_op("miniple::fc1_relu2_fp16acc", mutates_args=())
def fc1_relu2(x: torch.Tensor, w1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(h, relu(h)**2)`` for ``h = x @ w1.T``, from one GEMM (CUDA)."""
    if not use_kernel(x, w1):
        return fc1_relu2_reference(x, w1)
    h = torch.empty((x.shape[0], w1.shape[0]), device=x.device, dtype=x.dtype)
    a = torch.empty_like(h)
    kernel = torch.library.wrap_triton(_relu2_gemm_autotuned)
    return launch_fc1_relu2(x, w1, h, a, kernel=kernel)


@torch.library.triton_op("miniple::relu2_grad_fp16acc", mutates_args=())
def relu2_grad(dy: torch.Tensor, w2: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """``where(h <= 0, 0, (dy @ w2) * 2h)`` with ``da`` kept on chip (CUDA)."""
    if not use_kernel(dy, w2, h):
        return relu2_grad_reference(dy, w2, h)
    out = torch.empty((dy.shape[0], w2.shape[1]), device=dy.device, dtype=dy.dtype)
    kernel = torch.library.wrap_triton(_relu2_gemm_autotuned)
    return launch_relu2_grad(dy, w2, h.contiguous(), out, kernel=kernel)


class _ReLU2MLP(torch.autograd.Function):
    """``y = relu(x @ w1.T)**2 @ w2.T`` on 2-D ``x``; saves x, h and a like the reference."""

    @staticmethod
    def forward(ctx, x, w1, w2):
        h, a = fc1_relu2(x, w1)
        ctx.save_for_backward(x, w1, w2, h, a)
        return a.mm(w2.t())

    @staticmethod
    def backward(ctx, dy):
        x, w1, w2, h, a = ctx.saved_tensors
        grad_w2 = dy.t().mm(a)
        dh = relu2_grad(dy, w2, h)
        grad_w1 = dh.t().mm(x)
        grad_x = dh.mm(w1)
        return grad_x, grad_w1, grad_w2


def relu2_mlp(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    """``fc2(relu(fc1(x))**2)`` for ``w1 = fc1.weight``, ``w2 = fc2.weight``.

    Under autocast the input and weights are cast outside the Function, as
    autocast casts them for ``fc1`` and ``fc2``; the FP32 weight gradients then
    go through the same cast backward. The Function sees ``x`` flattened to 2-D.
    """
    device_type = x.device.type
    if torch.is_autocast_enabled(device_type):
        dtype = torch.get_autocast_dtype(device_type)
        x, w1, w2 = x.to(dtype), w1.to(dtype), w2.to(dtype)
    y = _ReLU2MLP.apply(x.reshape(-1, x.shape[-1]), w1, w2)
    return y.view(*x.shape[:-1], y.shape[-1])


def validate_mlp_backend(
    backend: str, dtype: torch.dtype, fp16_accum: bool, fp16_accum_mode: str
) -> None:
    """``A11_BACKENDS`` only with A11: ``--dtype fp16 --fp16-accum`` (mode all).

    Its Triton GEMMs accumulate in FP16 in forward and backward, which matches
    the cuBLAS GEMMs only when FP16 accumulation is on everywhere.
    """
    if backend not in A11_BACKENDS:
        return
    if dtype != torch.float16 or not fp16_accum or fp16_accum_mode != "all":
        raise ValueError(
            f"--mlp-backend {backend} requires --dtype fp16 --fp16-accum "
            "(with --fp16-accum-mode all)"
        )
