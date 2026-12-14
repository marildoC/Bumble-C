"""Early, single-head multi-token supervision for the unchanged dense MiniPLE."""
import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from model import MiniPLE
from validation_reference import sha256_file
from track_c import FUTURE_LIMIT_SECONDS as LIMIT_SECONDS

BOS = 32759
REFERENCE_END_CE = 3.101557359099388
REFERENCE_GRID = {5750: 3.340187929570675, 6000: 3.3301670402288437}
PANEL_SHA = "639f4b60cb3c390bab46eb276a87a166e4c5fa6d50558ca1825c18aaaa698d79"
GATE_SPLIT = "confirm_geometry"
MASK_SEED = 237151
SIGN_SEED = 237152
SIGNED_FRACTION = 0.5
MTP_6000_SHA = "8eee43d660390e3d98422413c8d5b6d2587aeb25af5f14143ca3a73c327b23e1"
MTP_GRID = {5750: 3.3263362795114517, 6000: 3.3175341188907623}
MTP_PANEL_CE = 3.3320202715694904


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
                sampled_targets=None, future_coefficients=None, write_scales=None):
        if future_coefficients is None:
            if write_scales is not None:
                raise ValueError("Signed supervision requires future coefficients")
            return super().forward(input_ids, targets, return_logits, sampled_candidates, sampled_targets)
        if targets is None or not self.training:
            raise ValueError("Future labels are only used during supervised training")
        if write_scales is None:
            native = hidden = credit = self._decoder(input_ids)
        else:
            native, difference = self.complementary_states(input_ids)
            # The normalizer sees the rounded head input. The deterministic
            # target contrast uses the very same input plus eta times the write.
            hidden = (native + write_scales[0, ..., None] * difference).to(native.dtype)
            credit = hidden + write_scales[1, ..., None] * difference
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
        correction = sparse_correction(credit, weights.to(hidden.dtype), labels, future_coefficients)
        loss = hard + correction
        if return_logits:
            return {"loss": loss, "logits": F.linear(native, self.token_embedding.weight)}
        return loss, hard.detach()


class ComplementarySupervisionModel(FutureSupervisionModel):
    """Keep the native stream intact. The temporary field reads its actual FFN writes."""

    def __init__(self, cfg):
        super().__init__(cfg)
        generator = torch.Generator(device="cpu").manual_seed(MASK_SEED)
        masks = []
        for _ in range((cfg.n_layers + 1) // 2):
            mask = torch.ones(cfg.d_model, dtype=torch.int8)
            mask[torch.randperm(cfg.d_model, generator=generator)[:cfg.d_model // 2]] = -1
            masks.append(mask)
        # Recreated from the pinned seed, independent of model and sampler RNGs.
        self.register_buffer("write_masks", torch.stack(masks), persistent=False)

    @staticmethod
    def _block_write(block, x, ple, mask):
        x = x + block.attn(x, mask).to(x.dtype)
        write = block.mlp(x).to(x.dtype)
        x = x + write
        return x + block.ple(x, ple).to(x.dtype), write

    def complementary_states(self, input_ids):
        length = input_ids.shape[1]
        if length > self.cfg.max_seq_len:
            raise ValueError("Context exceeds model maximum")
        emb = self._cast_embedding_activation(self.token_embedding(input_ids))
        x = emb * math.sqrt(self.cfg.d_model)
        ples = self._build_ple(input_ids, emb).unbind(dim=2)
        mask = self.local_mask[:length, :length]
        acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        difference = torch.zeros_like(x, dtype=acc_dtype)
        for index, (block, ple) in enumerate(zip(self.blocks, ples)):
            if self.cfg.gradient_checkpointing and self.training:
                x, write = checkpoint(self._block_write, block, x, ple, mask, use_reentrant=False)
            else:
                x, write = self._block_write(block, x, ple, mask)
            if index % 2 == 0:
                first = write.to(acc_dtype)
            else:
                difference = difference + (first - write.to(acc_dtype)) * self.write_masks[index // 2]
        if len(self.blocks) % 2:
            difference = difference + first * self.write_masks[-1]
        native = self.final_norm(x).to(x.dtype)
        # Normalize both forecasts by the native pre-norm RMS, with gradients
        # through both that denominator and the one learned normalization gain.
        inv_rms = (x.to(acc_dtype).square().mean(-1, keepdim=True) + self.cfg.rms_eps).rsqrt()
        return native, difference * inv_rms * self.final_norm.weight


def complementary_scales(shape, weights, microbatch_index):
    """Random access by logical microbatch makes replay identical after recovery."""
    rng = np.random.Generator(np.random.Philox([SIGN_SEED, microbatch_index]))
    draws = rng.integers(0, 4, size=shape, dtype=np.int8)
    gain = sum(weights) / (1.0 + sum(weights))
    scales = np.empty((2, *shape), dtype=np.float32)
    scales[0] = ((draws == 3).astype(np.int8) - (draws == 0)) * gain
    scales[1].fill(SIGNED_FRACTION * gain)
    return scales


def sampled_batch(model, loader, builder, requested, device, dtype, weights, record=None,
                  signed_microbatch=None):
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
        if signed_microbatch is not None:
            kwargs["write_scales"] = to_device(complementary_scales(y.shape, weights, signed_microbatch), device)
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
