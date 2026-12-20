"""Opt-in compiled decoder wrapper for full-batch validation.

Validation evaluates 128 sequences in batches of ``micro_batch`` (20, 20, ...,
8). Compiling ``model._decoder`` once for the full ``micro_batch`` shape avoids
eager decoder overhead on the 6 full batches while routing any partial tail
batch eagerly so Dynamo never recompiles for the remainder shape.
"""

from __future__ import annotations

import torch


class CompiledEvaluator:
    """Callable with the ``MiniPLE.forward`` eval signature."""

    def __init__(
        self,
        model,
        full_batch_size: int,
        *,
        mode: str = "default",
        backend: str = "inductor",
        compile_fn=torch.compile,
    ) -> None:
        if int(full_batch_size) <= 0:
            raise ValueError("full_batch_size must be positive")
        self.model = model
        self.full_batch_size = int(full_batch_size)
        self.decoder = compile_fn(
            model._decoder, mode=mode, backend=backend, dynamic=False
        )
        self.compiled_batches = 0
        self.eager_batches = 0

    @property
    def training(self) -> bool:
        return self.model.training

    def eval(self):
        self.model.eval()
        return self

    def train(self, mode: bool = True):
        self.model.train(mode)
        return self

    def __call__(self, input_ids, targets=None):
        if input_ids.shape[0] == self.full_batch_size:
            self.compiled_batches += 1
            hidden = self.decoder(input_ids)
            return self.model(input_ids, targets, hidden=hidden)
        self.eager_batches += 1
        return self.model(input_ids, targets)
