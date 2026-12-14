"""Single-decoder execution and shared BF16 multi-target head on the RTX 3090."""
from contextlib import contextmanager

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = tl = None


# Four mean losses enter the decoder at gain 16,384. Keep that scale
# fixed across resumes. A nonfinite norm is rejected before either optimizer.
BACKWARD_SCALE = 65536.


def make_scaler(device_type, dtype, profile):
    if profile == "fp16":
        return torch.amp.GradScaler(device_type, init_scale=BACKWARD_SCALE, growth_interval=2**30)
    return torch.amp.GradScaler(device_type, enabled=dtype == torch.float16)


@contextmanager
def decoder_math():
    """Limit fast FP16 accumulation to training, away from validation and NorMuon."""
    from torch._inductor import config
    matmul = torch.backends.cuda.matmul
    previous = (matmul.allow_fp16_accumulation, matmul.allow_fp16_reduced_precision_reduction,
                matmul.allow_bf16_reduced_precision_reduction)
    try:
        matmul.allow_fp16_accumulation = True
        matmul.allow_fp16_reduced_precision_reduction = False
        matmul.allow_bf16_reduced_precision_reduction = False
        with config.patch(max_autotune_gemm_backends="ATEN"):
            yield
    finally:
        (matmul.allow_fp16_accumulation, matmul.allow_fp16_reduced_precision_reduction,
         matmul.allow_bf16_reduced_precision_reduction) = previous


if triton is not None:
    @triton.jit
    def _target_ce(logits, labels, alpha, loss, hard, start, n, width: tl.constexpr,
                   seq: tl.constexpr, SOFT: tl.constexpr, BLOCK: tl.constexpr):
        local = tl.program_id(0)
        row = start + local
        col = tl.arange(0, BLOCK)
        base = logits + local * width
        z = tl.load(base + col, mask=col < width, other=-float("inf")).to(tl.float32)
        y = tl.load(labels + row)
        zy = tl.load(base + y).to(tl.float32)
        m = tl.max(z, 0)
        ez = tl.exp(z - m)
        denom = tl.sum(ez, 0)
        native = (m - zy) + tl.log(denom)
        q = (col == y).to(tl.float32)
        total = native
        if SOFT:
            # Masks/normalized weights were constructed from GLOBAL labels before vocabulary remapping.
            # Clamp suffix addresses to this row even when their weight is zero.
            last = row - row % seq + seq - 1
            y2 = tl.load(labels + tl.minimum(row + 1, last))
            y3 = tl.load(labels + tl.minimum(row + 2, last))
            a2 = tl.load(alpha + row)
            a3 = tl.load(alpha + n + row)
            z2 = tl.load(base + y2).to(tl.float32)
            z3 = tl.load(base + y3).to(tl.float32)
            total += a2 * (zy - z2) + a3 * (zy - z3)
            q = (1. - a2 - a3) * q + a2 * (col == y2) + a3 * (col == y3)
        tl.store(hard + row, native)
        tl.store(loss + row, total)
        tl.store(base + col, (ez / denom - q) / n, mask=col < width)


def _cpu_chunk(logits, labels, alpha, losses, hard, start, seq):
    """Portable implementation of the same BF16 gradient staging and global row indexing."""
    z = logits.float()
    row = torch.arange(start, start + len(z), device=z.device)
    y = labels[row, None]
    zy = z.gather(1, y).squeeze(1)
    native = z.logsumexp(1) - zy
    target_loss = native
    gradient = z.softmax(1)
    gradient.scatter_add_(1, y, -torch.ones_like(zy[:, None]))
    if alpha is not None:
        row_end = row - row % seq + seq - 1
        for offset, coefficients in enumerate(alpha.view(2, -1), start=1):
            future_y = labels[torch.minimum(row + offset, row_end), None]
            mass = coefficients[row]
            target_loss = target_loss + mass * (zy - z.gather(1, future_y).squeeze(1))
            gradient.scatter_add_(1, y, mass[:, None])
            gradient.scatter_add_(1, future_y, -mass[:, None])
    hard[start:start + len(z)].copy_(native)
    losses[start:start + len(z)].copy_(target_loss)
    logits.copy_(gradient / labels.numel())


class _TiedCE(torch.autograd.Function):
    """Accumulate the two adjoints from one distribution over the original per-microbatch vocabulary."""
    @staticmethod
    def forward(ctx, hidden, weight, labels, alpha):
        batch, seq, dim = hidden.shape
        n = batch * seq
        width = weight.size(0)
        if hidden.dtype != torch.bfloat16 or weight.dtype != torch.float32:
            raise ValueError("The head requires BF16 activations and FP32 master weights")
        if labels.shape not in ((n,), (batch, seq)) or (alpha is not None and alpha.shape != (2, batch, seq)):
            raise ValueError("Labels and future coefficients must match the decoder rows")
        hw = hidden.reshape(n, dim).contiguous()
        target = labels.reshape(-1).contiguous()
        if alpha is not None:
            alpha = alpha.contiguous()
        words = weight.bfloat16()
        nchunks = (width + 8 * dim - 1) // (8 * dim)
        rows_per_chunk = (n + nchunks - 1) // nchunks
        chunk = min(n, 1 << (rows_per_chunk - 1).bit_length())
        work = hidden.new_empty((chunk, width))
        losses = weight.new_empty(n)
        hard = torch.empty_like(losses)
        dh = torch.empty_like(hw)
        dw = torch.zeros_like(weight)
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            h = hw[start:end]
            z = work[:end - start]
            torch.mm(h, words.T, out=z)
            if hidden.is_cuda:
                _target_ce[(end-start,)](z, target, alpha if alpha is not None else target,
                                         losses, hard, start, n, width, seq, alpha is not None,
                                         triton.next_power_of_2(width), num_warps=32)
                torch.addmm(dw, z.T, h, out_dtype=torch.float32, out=dw)
            else:
                _cpu_chunk(z, target, alpha, losses, hard, start, seq)
                dw.addmm_(z.float().T, h.float())
            torch.mm(z, words, out=dh[start:end])
        ctx.save_for_backward(dh.reshape_as(hidden), dw)
        native = hard.mean()
        ctx.mark_non_differentiable(native)
        return losses.mean(), native

    @staticmethod
    def backward(ctx, upstream, _unused):
        dh, dw = ctx.saved_tensors
        return dh * upstream, dw * upstream, None, None


def tied_loss(hidden, weight, labels, alpha=None):
    # The caller may be inside the ordinary training autocast region. Mixed
    # FP32-output cuBLAS accumulations must run under their own dtype policy.
    with torch.autocast(hidden.device.type, enabled=False):
        if not hidden.is_cuda:
            return _TiedCE.apply(hidden, weight, labels, alpha)
        matmul = torch.backends.cuda.matmul
        previous = matmul.allow_fp16_accumulation
        try:
            matmul.allow_fp16_accumulation = False
            return _TiedCE.apply(hidden, weight, labels, alpha)
        finally:
            matmul.allow_fp16_accumulation = previous


class RangeScaledTrainingModel:
    """Compile the decoder independently of vocabulary width and target schedule."""
    def __init__(self, raw, mode, profile="wide"):
        from range_mlp import pack_layer
        if profile not in ("wide", "phased", "continuous", "fp16"):
            raise ValueError(f"Unknown accelerator: {profile}")
        self.pack = self.versions = None
        self.full = False
        self.exact = None
        self.fast = profile == "fp16"
        if profile == "phased":
            # Use the original training compiler and Liger head in cooldown.
            # No accelerator math flags or packed operands cross this boundary.
            self.exact = torch.compile(raw, mode=mode, dynamic=False) if mode is not None else raw
        if profile in ("phased", "continuous"):
            self.pack = (torch.compile(pack_layer, fullgraph=True, dynamic=False)
                         if mode is not None else pack_layer)
        self.raw = raw
        device_type = raw.token_embedding.weight.device.type
        if device_type == "cuda" and (triton is None or raw.cfg.attn_backend != "flash"):
            raise ValueError("The CUDA range-scaled decoder requires Triton and FlashAttention")
        for block in raw.blocks:
            block.range_scaled_training = True
            block.packed_mlp = None
            block.fast_mlp = self.fast

        dtype = torch.float16 if self.fast else torch.bfloat16

        def decode(tokens):
            with torch.autocast(device_type, dtype=dtype):
                return raw._decoder(tokens)

        self.decoder = (torch.compile(decode, mode=mode, dynamic=False, fullgraph=True)
                        if mode is not None else decode)

    def _weight_versions(self):
        return tuple(p._version for block in self.raw.blocks for p in block.mlp.parameters())

    @torch.no_grad()
    def prepare_update(self, *, full):
        # These are detached compute operands, never registered parameters or
        # checkpoint state. The custom adjoint returns gradients to the masters.
        if self.pack is not None:
            self.full = full = full and self.exact is not None
            for block in self.raw.blocks:
                block.range_scaled_training = not full
                if full:
                    block.packed_mlp = None
                    continue
                m = block.mlp
                # Materialize the parent's BF16 matrices once. Inductor may
                # otherwise elide an adjacent FP32 -> BF16 -> FP32 cast.
                block.packed_mlp = self.pack(m.fc1.weight.bfloat16(), m.fc2.weight.bfloat16(), m.norm.weight)
            self.versions = None if full else self._weight_versions()

    def __call__(self, input_ids, targets, sampled_candidates=None, sampled_targets=None,
                 future_coefficients=None):
        if not self.raw.training or not torch.is_grad_enabled():
            raise ValueError("Use the raw model for evaluation or inference")
        if self.full:
            if sampled_candidates is not None or sampled_targets is not None or future_coefficients is not None:
                raise ValueError("Cooldown requires ordinary full-vocabulary targets")
            return self.exact(input_ids, targets)
        if self.pack is not None and self.versions != self._weight_versions():
            raise RuntimeError("Missing or stale MLP coordinates. Call prepare_update() first")
        # AOT must enter outside autocast so the MLP's FP16-local and BF16-wide
        # operations retain their declared backward dtypes.
        with torch.autocast(input_ids.device.type, enabled=False):
            # Keep dH wide until the scaled upstream multiplier is applied.
            # The cast back to the FP16 decoder belongs *after* that gain.
            hidden = self.decoder(input_ids).bfloat16()
        weights = self.raw.token_embedding.weight
        if sampled_candidates is not None:
            if sampled_targets is None:
                raise ValueError("Sampled vocabulary requires remapped targets")
            weights = weights.index_select(0, sampled_candidates)
            targets = sampled_targets
        loss, hard = tied_loss(hidden, weights, targets, future_coefficients)
        return loss if future_coefficients is None else (loss, hard)
