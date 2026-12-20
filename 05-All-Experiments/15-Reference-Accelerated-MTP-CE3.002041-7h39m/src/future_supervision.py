"""Early, single-head multi-token supervision for the unchanged dense MiniPLE."""
import json
import math

import numpy as np
import torch
import torch.nn.functional as F

from model import MiniPLE
from validation_reference import sha256_file
from track_c import FUTURE_LIMIT_SECONDS as LIMIT_SECONDS

BOS = 32759
REFERENCE_END_CE = 3.101557359099388
REFERENCE_GRID = {5750: 3.340187929570675, 6000: 3.3301670402288437}
PANEL_SHA = "639f4b60cb3c390bab46eb276a87a166e4c5fa6d50558ca1825c18aaaa698d79"
GATE_SPLIT = "confirm_geometry"


def future_weights(update):
    """One-based update; endpoints of both linear ramps are inclusive."""
    if update < 1:
        raise ValueError("update must be positive")
    if update <= 1500:
        return 0.5, 0.25 * (1500 - update) / 1499
    return 0.5 * max(0, 3000 - update) / 1499, 0.0


def coefficients(targets, second, third):
    """targets are ordinary global shifted labels with their original [B,T] rows."""
    b, t = targets.shape
    valid = targets != BOS
    # y[-1] is the first raw token beyond the input row. Its ordinary NTP
    # label stays intact; earlier positions never borrow it as an auxiliary.
    valid[:, -1] = False
    pair = valid[:, :-1] & valid[:, 1:]
    triple = pair[:, :-1] & valid[:, 2:]
    weights = np.zeros((2, b, t), dtype=np.float32)
    weights[0, :, :-1] = second * pair
    weights[1, :, :-2] = third * triple
    weights /= 1.0 + weights.sum(axis=0)
    return weights, (int(pair.sum()) if second else 0, int(triple.sum()) if third else 0)


def to_device(array, device):
    value = torch.from_numpy(array)
    if device.type == "cuda":
        return value.pin_memory().to(device, non_blocking=True)
    return value.to(device)


def sparse_correction(hidden, weight, target_ids, alpha):
    """One lookup per label. Move horizon coefficients onto the label's own row.

    Each term is alpha[k,t] * h[t]·(W[y[t]] - W[y[t+k]]).
    input and weight derivatives include all shifts and repeated occurrences.
    """
    dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    h = hidden.to(dtype)
    words = F.embedding(target_ids.reshape(hidden.shape[:2]), weight.to(dtype))
    a2, a3 = alpha.to(dtype).unsqueeze(-1).unbind(0)
    from_two = F.pad((h * a2)[:, :-1], (0, 0, 1, 0))
    # pad then slice also supports a single-position row
    from_three = F.pad(h * a3, (0, 0, 2, 0))[:, :h.size(1)]
    credit = h * (a2 + a3) - from_two - from_three
    return (credit * words).sum() / target_ids.numel()


class FutureSupervisionModel(MiniPLE):
    """Identical parameters, checkpoint keys and inference. Extra argument is training only."""

    def forward(self, input_ids, targets=None, return_logits=False, sampled_candidates=None,
                sampled_targets=None, future_coefficients=None):
        if future_coefficients is None:
            return super().forward(input_ids, targets, return_logits, sampled_candidates, sampled_targets)
        if targets is None or not self.training:
            raise ValueError("Future labels are only used during supervised training")
        hidden = self._decoder(input_ids)
        weights = self.token_embedding.weight
        labels = targets
        if sampled_candidates is not None:
            if sampled_targets is None:
                raise ValueError("Missing sampled label positions")
            weights = weights.index_select(0, sampled_candidates)
            if hidden.dtype in (torch.bfloat16, torch.float16):
                weights = weights.to(hidden.dtype)
            labels = sampled_targets
        hard = self._linear_ce(hidden.reshape(-1, hidden.size(-1)), labels.reshape(-1), weight=weights)
        # Match the head's autocast weights before accumulating the sparse dots in FP32.
        correction = sparse_correction(hidden, weights.to(hidden.dtype), labels, future_coefficients)
        loss = hard + correction
        if return_logits:
            return {"loss": loss, "logits": F.linear(hidden, self.token_embedding.weight)}
        return loss, hard.detach()


def sampled_batch(model, loader, builder, requested, device, dtype, weights, record=None):
    """One ordinary loader advance and one unchanged candidate sweep for every microbatch."""
    x, y, cpu_y = loader.next_batch(return_cpu_targets=True)
    ids, positions, width = builder.build(requested, cpu_y)
    kwargs = {}
    if ids is not None:
        kwargs.update(sampled_candidates=to_device(ids, device),
                      sampled_targets=to_device(positions, device))
    counts = (0, 0)
    if any(weights):
        array, counts = coefficients(cpu_y.reshape(y.shape), *weights)
        kwargs["future_coefficients"] = to_device(array, device)
    if record is not None:
        record(x.numel(), counts)
    from train import autocast_context
    with autocast_context(device, dtype):
        result = model(x, y, **kwargs)
    loss, hard = result if any(weights) else (result, result.detach())
    return loss, width, counts, x.numel(), hard


def panel_offsets(path, data):
    if sha256_file(path) != PANEL_SHA:
        raise ValueError("Gate panel file differs from the preselected archive")
    panel = json.loads(path.read_text())
    split = panel["splits"][GATE_SPLIT]
    offsets = split["offsets"]
    if (panel["manifest_sha256"] != sha256_file(data / "track_c_manifest.json")
            or split["source"] != "val_l2.bin" or len(set(offsets)) != 256
            or min(offsets) < 128 * 2048):
        raise ValueError("Gate panel does not match the corpus or frozen exclusion")
    return offsets


@torch.no_grad()
def panel_ce(model, data, offsets, device, dtype):
    from train import autocast_context
    tokens = np.memmap(data / "val_l2.bin", mode="r", dtype=np.uint16)
    was_training = model.training
    losses = []
    model.eval()
    try:
        for i in range(0, len(offsets), 20):
            rows = offsets[i:i+20]
            block = np.stack([tokens[o:o+2049] for o in rows]).astype(np.int64)
            ids = to_device(block, device)
            with autocast_context(device, dtype):
                loss = model(ids[:, :-1].contiguous(), ids[:, 1:].contiguous())
            losses.append((len(rows), float(loss)))
    finally:
        model.train(was_training)
    return sum(n * v for n, v in losses) / len(offsets)


def learning_futile(ce5750, ce6000, panel, reference_panel):
    if not all(map(math.isfinite, (ce5750, ce6000, panel, reference_panel))):
        raise ValueError("Nonfinite evidence for the 6,000-update gate")
    return ce5750 > REFERENCE_GRID[5750] and ce6000 > REFERENCE_GRID[6000] and panel >= reference_panel
