"""Track C M1-E: M1 with an unmasked fast path and a two-config tile list.

``--mlp-backend fused_fp16acc_even`` (ledger row 85). The math, the rounding
points and the saved tensors are M1's (``fp16_mlp.py``):

- forward: ``h = x @ W1.T`` (FP16 accumulator, rounded once to FP16); the
  epilogue stores ``h`` and ``a = relu(h)**2`` (FP32, rounded once);
- backward: ``da = dy @ W2`` (FP16 accumulator, rounded once to FP16); the
  epilogue stores ``dh = where(h <= 0, 0, da * 2h)`` (FP32, rounded once).

Two systems changes against M1, both loss-neutral
(``experiments/07_step2c/M1_TILES.md``):

1. **EVEN fast path.** When M, N and K are multiples of the block sizes (always
   true at the real shape: 40,960 x 3,072 x 640), the kernel drops the ``% M`` /
   ``% N`` wrap-around and every load and store mask. The tile and K-loop
   order are unchanged, so each output element sees the same sequence of
   ``tl.dot`` accumulations as M1 with the same config: same summation order,
   same roundings. Offline sm_86 compilation: 12% (forward) and 14% (backward)
   fewer SASS instructions, backward registers 190 -> 167. Other shapes run
   the masked path, which compiles to M1's code.
2. **Two configs instead of six.** In the model Inductor picks BM128 BN128 BK32,
   4 stages, 4 warps for both M1 GEMMs (row 83 trace), also the fastest fixed
   config of the row 84 sweep. The list keeps it and adds the same tile with
   3 stages: 32 KiB of shared memory instead of 48 KiB, so with the EVEN
   register counts three CTAs fit on an SM instead of two. Fewer configs also
   mean less compilation and benchmarking in the first update.

``PLAIN`` is a diagnostic epilogue for the microbenchmark only (store the
rounded GEMM output, no ReLU²): it times the Triton main loop alone against
cuBLAS. The training path never sets it.

Outside CUDA the ops run the reference composition, like M1.
"""

from __future__ import annotations

import torch

from fp16_mlp import fc1_relu2_reference, use_kernel
from fused_mlp import relu2_grad_reference

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only environments: the reference fallback is used
    triton = None
    tl = None

BACKEND = "fused_fp16acc_even"

# Both configs share the block sizes, so EVEN can be decided before tuning.
BLOCKS = {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}
CONFIGS = (
    {**BLOCKS, "num_stages": 4, "num_warps": 4},  # M1's choice in the model
    {**BLOCKS, "num_stages": 3, "num_warps": 4},  # 3 CTAs per SM with EVEN
)


def is_even(m: int, n: int, k: int, blocks: dict) -> bool:
    """True when every tile is full, so the kernel needs no masks."""
    return (
        m % blocks["BLOCK_M"] == 0
        and n % blocks["BLOCK_N"] == 0
        and k % blocks["BLOCK_K"] == 0
    )


if triton is not None:

    @triton.jit
    def _relu2_gemm_even_kernel(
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
        EVEN: tl.constexpr,
        PLAIN: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """C = A[M, K] @ B[K, N] with M1's ReLU² epilogues.

        Forward (BACKWARD=False): store h = C to h_ptr and relu(h)**2 to out_ptr.
        Backward (BACKWARD=True): C is da; read h and store
        where(h <= 0, 0, da * 2h) to out_ptr. PLAIN (diagnostic): store the
        rounded C to out_ptr only. EVEN: every tile is full (no masks).
        """
        # Grouped tile order as in M1. GROUP_M = 1 is row-major (N fastest);
        # GROUP_M >= cdiv(M, BLOCK_M) is column-major (M fastest).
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
        if EVEN:
            offs_am = offs_m
            offs_bn = offs_n
        else:  # M1: rows and columns past M and N wrap around for the loads
            offs_am = offs_m % M
            offs_bn = offs_n % N
        a_ptrs = a_ptr + offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
        if FP16_ACC:
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float16)
        else:
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(tl.cdiv(K, BLOCK_K)):
            if EVEN:
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs)
            else:
                k_left = K - k * BLOCK_K
                a = tl.load(a_ptrs, mask=offs_k[None, :] < k_left, other=0.0)
                b = tl.load(b_ptrs, mask=offs_k[:, None] < k_left, other=0.0)
            if FP16_ACC:
                acc = tl.dot(a, b, acc, out_dtype=tl.float16)
            else:
                acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        offsets = offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        c = acc.to(out_ptr.dtype.element_ty)  # the GEMM output rounding
        if PLAIN:
            if EVEN:
                tl.store(out_ptr + offsets, c)
            else:
                tl.store(out_ptr + offsets, c, mask=mask)
        elif BACKWARD:
            if EVEN:
                h = tl.load(h_ptr + offsets).to(tl.float32)
            else:
                h = tl.load(h_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            # threshold_backward: h <= 0 gives 0; NaN h keeps the (NaN) product.
            dh = tl.where(h <= 0.0, 0.0, c.to(tl.float32) * (2.0 * h))
            dh = dh.to(out_ptr.dtype.element_ty)
            if EVEN:
                tl.store(out_ptr + offsets, dh)
            else:
                tl.store(out_ptr + offsets, dh, mask=mask)
        else:
            hf = c.to(tl.float32)
            relu = tl.where(hf < 0.0, 0.0, hf)  # keeps NaN, like torch.relu
            a_out = (relu * relu).to(out_ptr.dtype.element_ty)
            if EVEN:
                tl.store(h_ptr + offsets, c)
                tl.store(out_ptr + offsets, a_out)
            else:
                tl.store(h_ptr + offsets, c, mask=mask)
                tl.store(out_ptr + offsets, a_out, mask=mask)

    _relu2_gemm_even_autotuned = triton.autotune(
        configs=[
            triton.Config(
                {k: c[k] for k in BLOCKS},
                num_stages=c["num_stages"],
                num_warps=c["num_warps"],
            )
            for c in CONFIGS
        ],
        key=["M", "N", "K", "BACKWARD", "FP16_ACC", "EVEN"],
    )(_relu2_gemm_even_kernel)


def launch(a, b, b_strides, n, h, out, *, backward, plain, even, kernel, meta):
    """``C = a @ B`` into an epilogue; ``B[k, n]`` is read at ``b_strides``.

    ``kernel`` is the autotuner (``meta`` empty) or ``_relu2_gemm_even_kernel``
    with block sizes and launch options in ``meta`` (fixed-config launches).
    """
    if h.stride() != out.stride():
        raise ValueError("h and out must have the same strides")
    m, k = a.shape

    def grid(meta_args):
        return (
            triton.cdiv(m, meta_args["BLOCK_M"]) * triton.cdiv(n, meta_args["BLOCK_N"]),
        )

    kernel[grid](
        a, b, h, out, m, n, k,
        a.stride(0), a.stride(1), b_strides[0], b_strides[1], out.stride(0), out.stride(1),
        BACKWARD=backward, FP16_ACC=a.dtype == torch.float16, EVEN=even, PLAIN=plain,
        **meta,
    )  # fmt: skip


def launch_fc1_relu2(x, w1, h, a, *, even, kernel, plain=False, **meta):
    """Fill ``h`` and ``a`` [M, N] from 2-D ``x`` [M, K] and ``w1`` [N, K].

    With ``plain`` only ``a`` is written, with the rounded GEMM output.
    """
    strides = (w1.stride(1), w1.stride(0))  # B = w1.T
    launch(
        x, w1, strides, w1.shape[0], h, a,
        backward=False, plain=plain, even=even, kernel=kernel, meta=meta,
    )  # fmt: skip
    return h, a


def launch_relu2_grad(dy, w2, h, out, *, even, kernel, plain=False, **meta):
    """Fill ``out`` [M, N] from 2-D ``dy`` [M, K], ``w2`` [K, N] and ``h`` [M, N]."""
    strides = (w2.stride(0), w2.stride(1))
    launch(
        dy, w2, strides, w2.shape[1], h, out,
        backward=True, plain=plain, even=even, kernel=kernel, meta=meta,
    )  # fmt: skip
    return out


@torch.library.triton_op("miniple::fc1_relu2_fp16acc_even", mutates_args=())
def fc1_relu2(x: torch.Tensor, w1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(h, relu(h)**2)`` for ``h = x @ w1.T``, from one GEMM (CUDA)."""
    if not use_kernel(x, w1):
        return fc1_relu2_reference(x, w1)
    m, k = x.shape
    n = w1.shape[0]
    h = torch.empty((m, n), device=x.device, dtype=x.dtype)
    a = torch.empty_like(h)
    kernel = torch.library.wrap_triton(_relu2_gemm_even_autotuned)
    even = is_even(m, n, k, BLOCKS)
    return launch_fc1_relu2(x, w1, h, a, even=even, kernel=kernel)


@torch.library.triton_op("miniple::relu2_grad_fp16acc_even", mutates_args=())
def relu2_grad(dy: torch.Tensor, w2: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """``where(h <= 0, 0, (dy @ w2) * 2h)`` with ``da`` kept on chip (CUDA)."""
    if not use_kernel(dy, w2, h):
        return relu2_grad_reference(dy, w2, h)
    m, k = dy.shape
    n = w2.shape[1]
    out = torch.empty((m, n), device=dy.device, dtype=dy.dtype)
    kernel = torch.library.wrap_triton(_relu2_gemm_even_autotuned)
    even = is_even(m, n, k, BLOCKS)
    # h is the saved forward output, already contiguous: no copy in practice.
    return launch_relu2_grad(dy, w2, h.contiguous(), out, even=even, kernel=kernel)


class _ReLU2MLPEven(torch.autograd.Function):
    """M1's Function with the EVEN ops; saves x, h and a like the reference."""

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
    """``fc2(relu(fc1(x))**2)``; autocast and flattening as ``fp16_mlp.relu2_mlp``."""
    device_type = x.device.type
    if torch.is_autocast_enabled(device_type):
        dtype = torch.get_autocast_dtype(device_type)
        x, w1, w2 = x.to(dtype), w1.to(dtype), w2.to(dtype)
    y = _ReLU2MLPEven.apply(x.reshape(-1, x.shape[-1]), w1, w2)
    return y.view(*x.shape[:-1], y.shape[-1])
