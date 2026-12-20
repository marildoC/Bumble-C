"""GEMMs at the MLP shapes with different input dtypes and accumulators (Track C).

Question (ledger row 66): on GA102 GeForce parts (RTX 3090) FP16 inputs with an
FP16 accumulator run at twice the tensor-core rate of BF16/FP16 with an FP32
accumulator. Is that true on the development GPU too, how much faster are the
model's own GEMM shapes, and how much accumulation error does it add?

The shapes are the six MLP GEMMs of one microbatch (fc1/da and fc2/dx share
their shapes, so four distinct ones; the weight gradients have K = rows), plus a
square 4096 control. For every shape and mode, ``error_stats`` compares the
result with an FP64 product of the same rounded inputs, so it measures the
accumulation error only, not the input rounding.

Modes: cuBLAS through ``torch.mm`` (FP16 accumulation via
``torch.backends.cuda.matmul.allow_fp16_accumulation``, when this torch has it)
and a plain Triton GEMM with an FP32 or FP16 accumulator (``tl.dot`` with
``out_dtype``). The model's GEMMs are Inductor Triton templates, which always
accumulate in FP32, so the Triton modes are the relevant ones for the model.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only environments: only the helpers are used
    triton = None
    tl = None

# (input dtype, accumulator, backend)
MODES = {
    "bf16_fp32acc_cublas": (torch.bfloat16, "fp32", "cublas"),
    "fp16_fp32acc_cublas": (torch.float16, "fp32", "cublas"),
    "fp16_fp16acc_cublas": (torch.float16, "fp16", "cublas"),
    "bf16_fp32acc_triton": (torch.bfloat16, "fp32", "triton"),
    "fp16_fp32acc_triton": (torch.float16, "fp32", "triton"),
    "fp16_fp16acc_triton": (torch.float16, "fp16", "triton"),
    "fp16_fp16acc_p4_triton": (torch.float16, "fp16_p4", "triton"),
    "fp16_fp16acc_p8_triton": (torch.float16, "fp16_p8", "triton"),
}


def gemm_shapes(rows: int, d_model: int, d_ff: int) -> dict[str, tuple]:
    """(M, K, N, A transposed) per shape for C[M, N] = A[M, K] @ B[K, N].

    The weight gradients read the activation transposed (A = X.T), as in the
    backward; "square4096" is a layout-neutral control.
    """
    return {
        "fc1_da": (rows, d_model, d_ff, False),
        "fc2_dx": (rows, d_ff, d_model, False),
        "dW2": (d_model, rows, d_ff, True),
        "dW1": (d_ff, rows, d_model, True),
        "square4096": (4096, 4096, 4096, False),
    }


def available_modes(has_cublas_fp16_acc: bool, has_triton: bool) -> list[str]:
    """Modes this environment can run, in the order of ``MODES``."""
    result = []
    for name, (_, acc, backend) in MODES.items():
        if backend == "triton" and not has_triton:
            continue
        if backend == "cublas" and acc == "fp16" and not has_cublas_fp16_acc:
            continue
        result.append(name)
    return result


def error_stats(out: torch.Tensor, ref: torch.Tensor) -> dict:
    """Error of ``out`` against an FP64 ``ref`` of the same rounded inputs."""
    out64 = out.double()
    diff = out64 - ref
    ref_norm = ref.norm().item()
    ref_max = ref.abs().max().item()
    return {
        "rel_fro": diff.norm().item() / ref_norm if ref_norm else float("nan"),
        "max_abs": diff.abs().max().item(),
        "max_abs_over_ref_max": diff.abs().max().item() / ref_max
        if ref_max
        else float("nan"),
        "ref_max_abs": ref_max,
        "out_max_abs": out64.abs().max().item(),
        "nonfinite": int((~torch.isfinite(out64)).sum().item()),
    }


def make_inputs(m: int, k: int, n: int, transposed: bool, device, seed: int):
    """FP32 A[M, K] (a transposed view if ``transposed``) and B[K, N].

    A ~ N(0, 1) and B ~ N(0, 1/K), so the outputs are O(1), like a projection of
    normalized activations.
    """
    generator = torch.Generator(device=device).manual_seed(seed)
    if transposed:
        a = torch.randn(k, m, device=device, generator=generator).t()
    else:
        a = torch.randn(m, k, device=device, generator=generator)
    b = torch.randn(k, n, device=device, generator=generator) / k**0.5
    return a, b


if triton is not None:
    CONFIGS = [
        triton.Config(
            {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": 8},
            num_stages=stages,
            num_warps=warps,
        )
        for bm, bn, bk, stages, warps in (
            (128, 128, 32, 3, 4),
            (128, 64, 32, 3, 4),
            (64, 128, 32, 3, 4),
            (128, 128, 64, 3, 8),
        )
    ]

    @triton.autotune(configs=CONFIGS, key=["M", "N", "K", "FP16_ACC", "PROMOTE_EVERY"])
    @triton.jit
    def _mm_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        FP16_ACC: tl.constexpr,
        PROMOTE_EVERY: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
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
        if FP16_ACC and PROMOTE_EVERY > 0:
            acc16 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float16)
            acc32 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        elif FP16_ACC:
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float16)
        else:
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(tl.cdiv(K, BLOCK_K)):
            k_left = K - k * BLOCK_K
            a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < k_left)
            b_mask = (offs_k[:, None] < k_left) & (offs_n[None, :] < N)
            a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            b = tl.load(b_ptrs, mask=b_mask, other=0.0)
            if FP16_ACC and PROMOTE_EVERY > 0:
                acc16 = tl.dot(a, b, acc16, out_dtype=tl.float16)
                if (k + 1) % PROMOTE_EVERY == 0:
                    acc32 += acc16.to(tl.float32)
                    acc16 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float16)
            elif FP16_ACC:
                acc = tl.dot(a, b, acc, out_dtype=tl.float16)
            else:
                acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
        if FP16_ACC and PROMOTE_EVERY > 0:
            acc = acc32 + acc16.to(tl.float32)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=mask)


def triton_mm(
    a: torch.Tensor, b: torch.Tensor, fp16_acc: bool, promote_every: int = 0
) -> torch.Tensor:
    """C = A @ B with a plain Triton GEMM; the output has the inputs' dtype."""
    if triton is None:
        raise RuntimeError("Triton is not installed")
    if promote_every < 0:
        raise ValueError("promote_every must be non-negative")
    if promote_every > 0 and not fp16_acc:
        raise ValueError("periodic FP32 promotion requires fp16_acc=True")
    if fp16_acc and a.dtype != torch.float16:
        raise ValueError("an FP16 accumulator needs FP16 inputs")
    m, k = a.shape
    n = b.shape[1]
    c = torch.empty((m, n), device=a.device, dtype=a.dtype)

    def grid(meta):
        return (triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),)

    _mm_kernel[grid](
        a,
        b,
        c,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        FP16_ACC=fp16_acc,
        PROMOTE_EVERY=promote_every,
    )
    return c


def cublas_mm(a: torch.Tensor, b: torch.Tensor, fp16_acc: bool) -> torch.Tensor:
    """``torch.mm``, with cuBLAS FP16 accumulation only for this call."""
    matmul = torch.backends.cuda.matmul
    if not fp16_acc:
        return torch.mm(a, b)
    previous = matmul.allow_fp16_accumulation
    matmul.allow_fp16_accumulation = True
    try:
        return torch.mm(a, b)
    finally:
        matmul.allow_fp16_accumulation = previous


def run_mode(mode: str, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    _, acc, backend = MODES[mode]
    if backend == "triton":
        if acc == "fp16_p4":
            return triton_mm(a, b, fp16_acc=True, promote_every=4)
        if acc == "fp16_p8":
            return triton_mm(a, b, fp16_acc=True, promote_every=8)
        return triton_mm(a, b, fp16_acc=acc == "fp16")
    return cublas_mm(a, b, fp16_acc=acc == "fp16")
