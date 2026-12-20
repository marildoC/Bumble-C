"""Track C A1: compile the decoder alone and run the loss head eagerly.

Compiling the whole ``MiniPLE.forward`` puts the sampled-softmax candidate
gather inside the compiled frame, so every change of the softmax width
(10,240 -> 14,336 -> full vocabulary) recompiles the entire decoder. Here only
``MiniPLE._decoder`` is compiled. ``MiniPLE.forward`` then runs eagerly with the
precomputed ``hidden`` (reshape, candidate gather, cast and the Liger loss, which
is already excluded from Dynamo). The math is the same as ``MiniPLE.forward``.
"""

from __future__ import annotations

import torch


class SplitCompiledModel:
    """Callable with the ``MiniPLE.forward`` signature and a compiled decoder."""

    def __init__(self, model, mode=None, backend="inductor"):
        self.model = model
        self.decoder = torch.compile(
            model._decoder, mode=mode, backend=backend, dynamic=False
        )

    def __call__(
        self,
        input_ids,
        targets=None,
        return_logits=False,
        sampled_candidates=None,
        sampled_targets=None,
    ):
        hidden = self.decoder(input_ids)
        return self.model(
            input_ids,
            targets,
            return_logits,
            sampled_candidates,
            sampled_targets,
            hidden=hidden,
        )
