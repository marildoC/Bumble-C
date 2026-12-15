"""Track C A6: interleaved RoPE without ``stack``/``cat`` (same convention).

The reference rotates the pairs (0, 1), (2, 3), ... of the last dimension:

    y[2i]     = x[2i] * cos_i - x[2i+1] * sin_i
    y[2i + 1] = x[2i] * sin_i + x[2i+1] * cos_i

and assembles the result with ``torch.stack(...).flatten(-2)``, which costs a
separate ``cat`` kernel in the forward and slice/negate kernels in the backward.
The same rotation is one pointwise expression:

    y = x * cos2 + swap_pairs(x) * sin2,  cos2 = [c0, c0, c1, c1, ...],
                                          sin2 = [-s0, s0, -s1, s1, ...]

where ``swap_pairs(x)[d] = x[d ^ 1]``. This is still the interleaved RoPE (a
rotate-half formulation would be a different RoPE).
"""

from __future__ import annotations

import torch


def pair_tables(cos: torch.Tensor, sin: torch.Tensor):
    """Expand [T, D/2] cos/sin tables to the [T, D] interleaved ``cos2``/``sin2``."""
    cos2 = cos.repeat_interleave(2, dim=-1)
    sin2 = torch.stack((-sin, sin), dim=-1).flatten(-2)
    return cos2, sin2


def swap_pairs(x: torch.Tensor) -> torch.Tensor:
    """Swap the elements of each pair along the last dimension: x[..., d ^ 1]."""
    return x.unflatten(-1, (-1, 2)).flip(-1).flatten(-2)


def apply_rope_pairswap(
    x: torch.Tensor, cos2: torch.Tensor, sin2: torch.Tensor
) -> torch.Tensor:
    """Rotate ``x`` [B, T, H, D] with broadcastable ``cos2``/``sin2`` [1, T, 1, D]."""
    return x * cos2 + swap_pairs(x) * sin2
