"""Bias-free ReLU-squared MLP with local scaling or a protected FP16 decoder.

The fused GEMM epilogues are adapted from Federico's M1, revision 71b8f19.
The production layer carries BF16 activations and FP32 master gradients.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

def relu2_grad_reference(dy, w2, h):
    da = dy @ w2
    return torch.where(h <= 0, 0.0, da * (2 * h))


try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only environments: the reference fallback is used
    triton = None
    tl = None

KERNEL_DTYPES = (torch.float16, torch.bfloat16)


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
        EVEN: tl.constexpr,
        BACKWARD: tl.constexpr,
        FP16_ACC: tl.constexpr,
        SCALE_SQUARE: tl.constexpr,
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
        # Federico M1-E. All production shapes are aligned.
        offs_am = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        if not EVEN:
            offs_am = offs_am % M
            offs_bn = offs_bn % N
        offs_k = tl.arange(0, BLOCK_K)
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

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = None if EVEN else (offs_m[:, None] < M) & (offs_n[None, :] < N)
        offsets = offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        if BACKWARD:
            h = tl.load(h_ptr + offsets, mask=mask).to(tl.float32)
            # Round da like the reference GEMM output, then one rounding of da*2h.
            da = acc.to(out_ptr.dtype.element_ty).to(tl.float32)
            # threshold_backward: h <= 0 gives 0; NaN h keeps the (NaN) product.
            dh = tl.where(h <= 0.0, 0.0, da * (2.0 * h))
            dh_out = dh.to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + offsets, dh_out, mask=mask)
        else:
            h = acc.to(h_ptr.dtype.element_ty)  # the GEMM output rounding
            hf = h.to(tl.float32)
            relu = tl.where(hf < 0.0, 0.0, hf)  # keeps NaN, like torch.relu
            tl.store(h_ptr + offsets, h, mask=mask)
            square = relu * relu
            if SCALE_SQUARE:
                square *= 0.0625
            a_out = square.to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + offsets, a_out, mask=mask)

def _launch(a, b, b_strides, n, h, out, backward, kernel, scale_square=False):
    """``C = a @ B`` into the ReLU² epilogue; ``B[k, n]`` is read at ``b_strides``."""
    if h.stride() != out.stride():
        raise ValueError("h and out must have the same strides")
    m, k = a.shape

    def grid(meta_args):
        return (
            triton.cdiv(m, meta_args["BLOCK_M"]) * triton.cdiv(n, meta_args["BLOCK_N"]),
        )

    kernel = _relu2_gemm_kernel if kernel is None else kernel
    kernel[grid](
        a, b, h, out, m, n, k,
        a.stride(0), a.stride(1), b_strides[0], b_strides[1], out.stride(0), out.stride(1),
        EVEN=m % 128 == 0 and n % 128 == 0 and k % 32 == 0,
        BACKWARD=backward, SCALE_SQUARE=scale_square, FP16_ACC=a.dtype == torch.float16,
        BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=4,
    )  # fmt: skip


def launch_fc1_relu2(x, w1, h, a, kernel=None, scale_square=False):
    """Fill ``h`` and ``a`` [M, N] from 2-D ``x`` [M, K] and ``w1`` [N, K]."""
    # B = w1.T: element (k, n) is w1[n, k].
    strides = (w1.stride(1), w1.stride(0))
    _launch(x, w1, strides, w1.shape[0], h, a, False, kernel, scale_square)
    return h, a


def launch_relu2_grad(dy, w2, h, out, kernel=None):
    """Fill ``out`` [M, N] from 2-D ``dy`` [M, K], ``w2`` [K, N] and ``h`` [M, N]."""
    strides = (w2.stride(0), w2.stride(1))
    _launch(dy, w2, strides, w2.shape[1], h, out, True, kernel)
    return out


@torch.library.triton_op("miniple::fc1_relu2_fp16acc", mutates_args=())
def fc1_relu2(x: torch.Tensor, w1: torch.Tensor, scale_square: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """``(h, relu(h)**2)`` for ``h = x @ w1.T``, from one GEMM (CUDA)."""
    if not use_kernel(x, w1):
        if scale_square:
            h = x @ w1.T
            return h, (h.float().relu().square() * .0625).to(h.dtype)
        return fc1_relu2_reference(x, w1)
    h = torch.empty((x.shape[0], w1.shape[0]), device=x.device, dtype=x.dtype)
    a = torch.empty_like(h)
    kernel = torch.library.wrap_triton(_relu2_gemm_kernel)
    return launch_fc1_relu2(x, w1, h, a, kernel=kernel, scale_square=scale_square)


@torch.library.triton_op("miniple::relu2_grad_fp16acc", mutates_args=())
def relu2_grad(dy: torch.Tensor, w2: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """``where(h <= 0, 0, (dy @ w2) * 2h)`` with ``da`` kept on chip (CUDA)."""
    if not use_kernel(dy, w2, h):
        return relu2_grad_reference(dy, w2, h)
    out = torch.empty((dy.shape[0], w2.shape[1]), device=dy.device, dtype=dy.dtype)
    kernel = torch.library.wrap_triton(_relu2_gemm_kernel)
    return launch_relu2_grad(dy, w2, h.contiguous(), out, kernel=kernel)


def _exponent(peak: torch.Tensor, envelope_log2: int) -> torch.Tensor:
    """Smallest e with peak <= 2**e * envelope. Zero gets the neutral exponent."""
    mantissa, exponent = torch.frexp(peak)
    return torch.where(peak == 0, 0, exponent - (mantissa == 0.5).int() - envelope_log2)


def _shift(value: torch.Tensor, exponent: torch.Tensor) -> torch.Tensor:
    # Construct two finite powers. Forming a scale squared first can overflow,
    # even when the scaled answer is finite (or exactly zero). BF16 packing
    # needs at most 136 bits of shift. Restored FP16 factors outside +/-252
    # already over/underflow FP32 unless they are exactly zero.
    first = exponent.clamp(-126, 126)
    second = (exponent - first).clamp(-126, 126)
    return (value.float() * torch.exp2(first.float())) * torch.exp2(second.float())


def _pack_rows(value: torch.Tensor, envelope_log2: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    exponent = _exponent(value.abs().amax(dim=1, keepdim=True).float(), envelope_log2)
    return _shift(value, -exponent).half(), exponent


def _pack_matrix(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # The parent projects with BF16 weights. A common binary exponent keeps
    # both the row and column norm reductions in range, even before packing.
    w = weight.to(torch.bfloat16)
    peak_exponent = _exponent(w.abs().amax().float(), 0)
    unit = _shift(w, -peak_exponent)
    magnitude = unit.abs()
    bound = torch.maximum(magnitude.sum(0).amax(), magnitude.sum(1).amax())
    exponent = _exponent(bound, 3)
    return _shift(unit, -exponent).half(), peak_exponent + exponent


@torch.library.custom_op("miniple::wide_weight_sum", mutates_args=())
def wide_weight_sum(gradient: torch.Tensor, activation: torch.Tensor) -> torch.Tensor:
    """Sum over tokens into FP32. Keep BF16 operands and FP32 output on CUDA."""
    if gradient.is_cuda:
        return torch.mm(gradient.T, activation, out_dtype=torch.float32)
    return gradient.float().T @ activation.float()


@wide_weight_sum.register_fake
def _(gradient, activation):
    # The pinned 2.8 meta_mm overload cannot trace out_dtype on its own.
    return gradient.new_empty((gradient.size(1), activation.size(1)), dtype=torch.float32)


class _RangeScaledMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w1, w2):
        with torch.autocast(x.device.type, enabled=False):
            x = x.bfloat16()
            packed_x, ex = _pack_rows(x)
            first_weight, e1 = _pack_matrix(w1)
            second_weight, e2 = _pack_matrix(w2)
            h, activation = fc1_relu2(packed_x, first_weight)
            h_exponent = ex + e1
            out = activation @ second_weight.T
            # Reconstruct the deterministically rounded square from h in
            # backward. Saving both large intermediate tensors costs 240 MiB
            # per production block for a microbatch of 40,960 rows.
            ctx.save_for_backward(x, first_weight, second_weight, h, h_exponent, e1, e2)
            return _shift(out, 2 * h_exponent + e2).bfloat16()

    @staticmethod
    def backward(ctx, dy):
        x, first_weight, second_weight, h, h_exponent, e1, e2 = ctx.saved_tensors
        with torch.autocast(x.device.type, enabled=False):
            dy = dy.bfloat16()
            g, eg = _pack_rows(dy)
            dh = relu2_grad(g, second_weight, h)
            dh_exponent = eg + e2 + h_exponent
            dx = _shift(dh @ first_weight, dh_exponent + e1).bfloat16()
            activation = h.float().relu().square().half()
            dw2 = wide_weight_sum(dy, _shift(activation, 2 * h_exponent).bfloat16())
            dw1 = wide_weight_sum(_shift(dh, dh_exponent).bfloat16(), x)
        return dx, dw1, dw2


def range_scaled_mlp(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    # Pass FP32 master weights into the custom Function. Casting outside would
    # round each 40,960-term weight gradient before accumulation across micros.
    y = _RangeScaledMLP.apply(x.reshape(-1, x.size(-1)), w1, w2)
    return y.reshape_as(x)


def pack_layer(w1, w2, gamma):
    """Reusable detached coordinates. The optimizer still owns the original FP32 inputs."""
    w1, w2 = w1.bfloat16().float(), w2.bfloat16().float()
    # RMSNorm bounds each row before rounding. Reserve 2% for BF16 rounding.
    ex = _exponent(gamma.abs().amax() * (1.02 * gamma.numel()**.5), 1)
    # Normalize first, so even the squared norm cannot overflow.
    e1 = _exponent(w1.abs().amax(), 0)
    a = _shift(w1, -e1)
    ea = torch.maximum(_exponent(a.square().sum(1).amax().sqrt(), 2),
                       _exponent(a.abs().sum(0).amax(), 8))
    e2 = _exponent(w2.abs().amax(), 0)
    b = _shift(w2, -e2)
    eb = torch.maximum(_exponent(b.abs().sum(0).amax(), 2),
                       _exponent(b.abs().sum(1).amax(), 8))
    return _shift(a, -ea).half(), _shift(b, -eb).half(), ex, e1 + ea, e2 + eb


class _PhasedMLP(torch.autograd.Function):
    """Local scaled products in the sampled phase. All long weight sums stay wide."""
    @staticmethod
    def forward(ctx, x, master1, master2, a, b, ex, e1, e2):
        with torch.autocast(x.device.type, enabled=False):
            xp = _shift(x.bfloat16(), -ex).half().contiguous()
            h, u = fc1_relu2(xp, a)
            ctx.save_for_backward(xp, a, b, h, ex, e1, e2)
            return _shift(u @ b.T, 2 * (ex + e1) + e2).bfloat16()

    @staticmethod
    def backward(ctx, dy):
        x, a, b, h, ex, e1, e2 = ctx.saved_tensors
        with torch.autocast(x.device.type, enabled=False):
            # In exact arithmetic |h| <= 2*4, |g @ b| <= 4, |d| <= 64.
            # Both d @ a and relu(h)^2 @ b.T have bound 64*256.
            # Each token gets its own gradient exponent, even at tiny norms.
            dy = dy.bfloat16()
            g, eg = _pack_rows(dy, 0)
            d = relu2_grad(g, b, h)
            dx = _shift(d @ a, eg + e2 + ex + 2 * e1).bfloat16()
            # Accumulate 40,960-token weight sums in FP32. Only the
            # token-specific exponent must go inside the reduction.
            dw1 = wide_weight_sum(_shift(d, eg).bfloat16(), x.bfloat16())
            dw2 = wide_weight_sum(dy, h.float().relu().square().half().bfloat16())
            dw1 = _shift(dw1, e2 + 2 * ex + e1)
            dw2 = _shift(dw2, 2 * (ex + e1))
        return dx, dw1, dw2, None, None, None, None, None


def phased_mlp(x, w1, w2, packed):
    return _PhasedMLP.apply(x.reshape(-1, x.size(-1)), w1, w2, *packed).view_as(x)


class _FastMLP(torch.autograd.Function):
    """FP16 matrix products with an extended square and FP32 master gradients.

    Save h and u=relu(h)^2/16. Scaling before conversion extends the positive
    square range to 1,048,064. The analytic VJP uses the original (unscaled)
    second weight and h. Only dW2 must undo the factor after its reduction.
    """

    @staticmethod
    def forward(ctx, x, w1, w2):
        with torch.autocast(x.device.type, enabled=False):
            a, b = w1.half(), w2.half()
            x = x.half().contiguous()
            h, u = fc1_relu2(x, a, True)
            ctx.save_for_backward(x, a, b, h, u)
            return u @ (b * 16.).T

    @staticmethod
    def backward(ctx, dy):
        x, a, b, h, u = ctx.saved_tensors
        with torch.autocast(x.device.type, enabled=False):
            dy = dy.contiguous()
            dw2 = (dy.T @ u).float() * 16.
            d = relu2_grad(dy, b, h)
            dw1 = (d.T @ x).float()
            dx = d @ a
        return dx, dw1, dw2


def fast_mlp(x, w1, w2):
    return _FastMLP.apply(x.reshape(-1, x.size(-1)), w1, w2).view_as(x)
