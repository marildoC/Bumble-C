"""Track C A11: FP16-safe Liger fused linear+CE head (``--liger-fp16-mode``).

Liger computes the head gradients inside its forward and stores them in the
logits dtype. GradScaler's scale only reaches them later, when Liger's backward
multiplies the stored gradients by ``grad_output``. With ``reduction="mean"``
the stored logits gradient is ``(softmax - onehot) / N``; with N = 40,960
tokens per microbatch, every probability below about 1.2e-3 rounds to zero in
FP16, so non-target tokens are never pushed down (ledger rows 77-78).

Modes (training only; validation always uses the reference call):

- ``default``: the reference Liger call, unchanged.
- ``sum``: Liger with ``reduction="sum"``; the FP32 loss is divided by the
  token count afterwards. The stored gradient is ``softmax - onehot`` (no
  underflow) and the loss is the same token mean.
- ``bf16``: run the head in BF16, like the BF16 reference: FP16 hidden states
  and FP16 weights are cast to BF16; FP32 weights stay FP32.
"""

from __future__ import annotations

import torch

LIGER_FP16_MODES = ("default", "sum", "bf16")
IGNORE_INDEX = -100


def validate_liger_fp16_mode(mode: str, dtype: torch.dtype) -> None:
    """Allow a non-default mode only with ``--dtype fp16``."""
    if mode not in LIGER_FP16_MODES:
        raise ValueError(
            f"--liger-fp16-mode must be one of {LIGER_FP16_MODES}, got {mode!r}"
        )
    if mode != "default" and dtype != torch.float16:
        raise ValueError("--liger-fp16-mode sum/bf16 requires --dtype fp16")


def liger_head_loss(
    liger_fn,
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    mode: str,
    chunk_mem_const: int,
) -> torch.Tensor:
    """Mean token CE through ``liger_fn`` without FP16 underflow of its gradients.

    ``liger_fn`` has the signature of
    ``liger_kernel.transformers.functional.liger_fused_linear_cross_entropy``.
    """
    if mode == "sum":
        loss_sum = liger_fn(
            hidden,
            weight,
            targets,
            reduction="sum",
            chunk_mem_const=chunk_mem_const,
        )
        return loss_sum / targets.ne(IGNORE_INDEX).sum()
    if mode == "bf16":
        hidden_bf16 = hidden.to(torch.bfloat16)
        if weight.dtype == torch.float16:
            weight = weight.to(torch.bfloat16)
        with torch.autocast(device_type=hidden.device.type, dtype=torch.bfloat16):
            return liger_fn(
                hidden_bf16, weight, targets, chunk_mem_const=chunk_mem_const
            )
    raise ValueError(f"liger_head_loss does not handle mode {mode!r}")
