"""Track C: autocast dtype of the scheduled validations (``--eval-dtype``).

The reference trains and validates in BF16; its target CE (3.0082439556717873)
is a BF16 measurement. A ``--dtype fp16`` run validates in FP16 by default,
which reads about 4e-4 lower than BF16 on the same weights (ledger row 80, CPU
measurement on the reference checkpoint). ``--eval-dtype bf16`` keeps the
validation numerics of the reference whatever the training dtype.
"""

from __future__ import annotations

import torch

EVAL_DTYPES = ("train", "bf16", "fp16", "fp32")
_NAMED = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def resolve_eval_dtype(spec: str, train_dtype: torch.dtype) -> torch.dtype:
    """``train`` (default) reuses the training dtype; otherwise the named dtype."""
    if spec == "train":
        return train_dtype
    if spec not in _NAMED:
        raise ValueError(f"--eval-dtype must be one of {EVAL_DTYPES}, got {spec!r}")
    return _NAMED[spec]
