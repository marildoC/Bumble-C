"""Track C A11: opt-in FP16 GEMM accumulation context for RTX 3090 (sm_86).

On GeForce Ampere (RTX 3090), ``--dtype fp16`` with
``torch.backends.cuda.matmul.allow_fp16_accumulation = True`` unlocks the
full-rate 142.4 TFLOP/s FP16->FP16 tensor-core path (measured 1.86x-2.24x over
BF16 across all MLP GEMM shapes in ``rtx3090_cal01/g0_gemm_precision``).
Inductor is steered toward ``ATEN`` GEMMs so ``max-autotune`` picks cuBLAS
FP16-accum kernels instead of FP32-accum Triton templates. Validation runs with
FP16 accumulation temporarily disabled so evaluation stays FP32-accumulated.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

import torch

FP16_ACCUM_MODES = ("all", "forward")


def validate_fp16_accum(
    enabled: bool,
    dtype: torch.dtype,
    device: torch.device,
    *,
    mode: str = "all",
) -> None:
    """Validate that ``--fp16-accum`` is paired with ``--dtype fp16`` and supported."""
    if mode not in FP16_ACCUM_MODES:
        raise ValueError(
            f"--fp16-accum-mode must be one of {FP16_ACCUM_MODES}, got {mode!r}"
        )
    if not enabled:
        return
    if dtype != torch.float16:
        raise ValueError("--fp16-accum requires --dtype fp16")
    if device.type == "cuda" and not hasattr(
        torch.backends.cuda.matmul, "allow_fp16_accumulation"
    ):
        raise RuntimeError(
            "PyTorch build does not expose "
            "torch.backends.cuda.matmul.allow_fp16_accumulation"
        )


@contextlib.contextmanager
def fp16_accumulation_context(
    enabled: bool,
    *,
    gemm_backends: str | None = "ATEN",
    matmul_backend=None,
    inductor_config=None,
) -> Iterator[None]:
    """Enable cuBLAS FP16 accumulation (and ATEN GEMMs) while ``enabled`` is True."""
    if not enabled:
        yield
        return
    matmul = torch.backends.cuda.matmul if matmul_backend is None else matmul_backend
    inductor = inductor_config
    if inductor is None and gemm_backends is not None:
        from torch._inductor import config as inductor_cfg

        inductor = inductor_cfg

    has_fp16_acc = hasattr(matmul, "allow_fp16_accumulation")
    prev_fp16_acc = getattr(matmul, "allow_fp16_accumulation", None)
    has_gemm_backends = inductor is not None and hasattr(
        inductor, "max_autotune_gemm_backends"
    )
    prev_gemm_backends = (
        getattr(inductor, "max_autotune_gemm_backends", None)
        if has_gemm_backends
        else None
    )
    try:
        if has_fp16_acc:
            matmul.allow_fp16_accumulation = True
        if has_gemm_backends and gemm_backends is not None:
            inductor.max_autotune_gemm_backends = gemm_backends
        yield
    finally:
        if has_fp16_acc:
            matmul.allow_fp16_accumulation = prev_fp16_acc
        if has_gemm_backends:
            inductor.max_autotune_gemm_backends = prev_gemm_backends


@contextlib.contextmanager
def fp16_accumulation_disabled(*, matmul_backend=None) -> Iterator[None]:
    """Temporarily disable FP16 accumulation (used around validation)."""
    matmul = torch.backends.cuda.matmul if matmul_backend is None else matmul_backend
    if not hasattr(matmul, "allow_fp16_accumulation"):
        yield
        return
    prev = matmul.allow_fp16_accumulation
    try:
        matmul.allow_fp16_accumulation = False
        yield
    finally:
        matmul.allow_fp16_accumulation = prev


@contextlib.contextmanager
def fp16_accumulation_disabled_for_mixed_dtypes(
    weight_dtype: torch.dtype,
    hidden_dtype: torch.dtype,
    *,
    matmul_backend=None,
) -> Iterator[None]:
    """Disable FP16 accumulation when Liger mixes FP32 weights with FP16 hidden."""
    if weight_dtype == torch.float32 and hidden_dtype == torch.float16:
        with fp16_accumulation_disabled(matmul_backend=matmul_backend):
            yield
        return
    yield
