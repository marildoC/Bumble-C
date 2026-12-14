"""Training-only conditional predictions through the deployed decoder's historical values."""
import math

import numpy as np
import torch
import torch.nn.functional as F

from future_supervision import BOS, to_device

PARENT_SHA = "ebe36a40b41d52b911d8d5c440ac9c1954486d54bce5342c1b9c0d6e60d0276f"
PARENT_RUN = "025457b2dfb44d74b27e458a81670648"
PREFIX_SECONDS = 6701.791367989
LIMIT_SECONDS = 21600.0
INCUMBENT_SECONDS = 20808.320088586


def event_weight(update):
    if not 3000 < update < 6000:
        return 0.0
    return min((update - 3000) / 250, 1.0, (6000 - update) / 500)


def select_sites(targets, denominator, update, micro):
    """targets[t] is U. targets[t+1] is Y. Neither may cross the input row or BOS."""
    _, length = targets.shape
    valid = (targets[:, :-2] != BOS) & (targets[:, 1:-1] != BOS)
    rows, cols = np.nonzero(valid)
    rng = np.random.default_rng((1337, update, micro))
    count = min(targets.size // denominator, len(rows))
    indices = np.sort(rng.choice(len(rows), count, replace=False))
    rows, cols = rows[indices], cols[indices]
    sites = rows * length + cols
    # targets[t-1] is the token at t. A BOS at t cuts off the older slot.
    older = (cols > 0) & (targets[rows, np.maximum(cols-1, 0)] != BOS)
    unique, inverse = np.unique(targets[rows, cols], return_inverse=True)
    return sites, older, unique, inverse


def fixed_linear(x, layer):
    return F.linear(x, layer.weight.detach())


def fixed_norm(x, layer):
    return F.rms_norm(x, layer.normalized_shape, layer.weight.detach(), layer.eps)


def qkv(x, att):
    h = fixed_linear(fixed_norm(x, att.norm), att.qkv_proj)
    q, k, v = h.split((att.q_width, att.kv_width, att.kv_width), dim=-1)
    cfg = att.cfg
    q = fixed_norm(q.reshape(-1, cfg.n_heads, cfg.head_dim), att.q_norm).to(v.dtype)
    k = fixed_norm(k.reshape(-1, cfg.n_kv_heads, cfg.head_dim), att.k_norm).to(v.dtype)
    return q.reshape(-1, cfg.n_kv_heads, att.kv_repeat, cfg.head_dim), k, v.reshape_as(k)


def finish_block(x, att_out, ple, block):
    x = x + fixed_linear(att_out.flatten(1), block.attn.out_proj).to(x.dtype)
    mlp = block.mlp
    x = x + fixed_linear(F.relu(fixed_linear(fixed_norm(x, mlp.norm), mlp.fc1)).square(), mlp.fc2).to(x.dtype)
    inj = block.ple
    gate = F.gelu(fixed_linear(x, inj.gate), approximate="tanh")
    delta = fixed_linear(gate * fixed_norm(ple, inj.ple_norm), inj.out_proj)
    return x + fixed_norm(delta, inj.out_norm).to(x.dtype)


def accumulator(tensor):
    return tensor.double() if tensor.dtype == torch.float64 else tensor.float()


def singleton_block(x, ple, block):
    att = block.attn
    q, k, v = qkv(x, att)
    logits = (accumulator(q) * accumulator(k).unsqueeze(2)).sum(-1) / math.sqrt(q.size(-1))
    # One real key plus the learned zero-value sink. Canonical singleton position zero.
    mass = torch.sigmoid(logits - att.sink_logits.detach().reshape(q.shape[1:3]))
    return finish_block(x, (mass.unsqueeze(-1) * v.unsqueeze(2)).to(v.dtype), ple, block)


def relative_keys(keys, rope):
    if rope is None:
        return keys
    # Set U's position to zero. Historical slots are t-1 and t, at offsets -2 and -1.
    cos = rope.cos[1:3].flip(0).to(keys.dtype)[None, :, None, :]
    sin = -rope.sin[1:3].flip(0).to(keys.dtype)[None, :, None, :]
    even, odd = keys[..., ::2], keys[..., 1::2]
    return torch.stack((even*cos - odd*sin, even*sin + odd*cos), dim=-1).flatten(-2)


def read_block(x, ple, keys, values, older, block):
    att = block.attn
    q, self_k, self_v = qkv(x, att)
    keys = relative_keys(keys.detach(), att.rope)
    q_acc = accumulator(q)
    h_scores = (q_acc[:, None] * accumulator(keys).unsqueeze(3)).sum(-1) / math.sqrt(q.size(-1))
    first = h_scores[:, 0].masked_fill(~older[:, None, None], -torch.inf)
    self_score = (q_acc * accumulator(self_k).unsqueeze(2)).sum(-1) / math.sqrt(q.size(-1))
    sink = att.sink_logits.detach().reshape(q.shape[1:3]).expand_as(self_score)
    mass = torch.stack((first, h_scores[:, 1], self_score, sink), dim=-1).softmax(-1)
    output = (mass[..., 0, None] * values[:, 0, :, None]
              + mass[..., 1, None] * values[:, 1, :, None]
              + mass[..., 2, None] * self_v.unsqueeze(2))
    return finish_block(x, output.to(q.dtype), ple, block)


@torch.no_grad()
def encode_cues(model, cue_ids, cut):
    embedding = model._cast_embedding_activation(model.token_embedding(cue_ids[:, None]))
    ples = model._build_ple(cue_ids[:, None], embedding).squeeze(1)
    x = embedding.squeeze(1) * math.sqrt(model.cfg.d_model)
    for i in range(cut):
        x = singleton_block(x, ples[:, i], model.blocks[i])
    return x, ples[:, cut:].contiguous()


class UpdateCueCache:
    """Only cue identity enters these features. Its lifetime is one unchanged optimizer state."""
    def __init__(self, update, vocabulary):
        self.update = update
        self.slots = np.full(vocabulary, -1, dtype=np.int64)
        self.count = 0
        self.encoded = None

    def plan(self, cues, inverse, update):
        if self.update != update:
            raise ValueError("A cue cache cannot cross an optimizer step")
        fresh = cues[self.slots[cues] < 0]
        self.slots[fresh] = np.arange(self.count, self.count + len(fresh))
        self.count += len(fresh)
        return fresh, self.slots[cues][inverse]

    def extend(self, model, fresh, cut):
        if fresh.numel():
            new = encode_cues(model, fresh, cut)
            self.encoded = new if self.encoded is None else tuple(
                torch.cat((old, part), dim=0) for old, part in zip(self.encoded, new))
        return self.encoded


def conditional_hidden(model, history, sites, older, cue_ids, inverse, cache=None):
    cut = len(model.blocks) - len(history)
    encoded = encode_cues(model, cue_ids, cut) if cache is None else cache.extend(model, cue_ids, cut)
    x, upper_ples = (part.index_select(0, inverse) for part in encoded)
    indices = torch.stack((torch.where(older, sites-1, sites), sites), dim=1).flatten()
    for i, (k, v) in enumerate(history):
        shape = (sites.numel(), 2, k.size(-2), k.size(-1))
        keys = k.detach().flatten(0, 1).index_select(0, indices).reshape(shape)
        values = v.flatten(0, 1).index_select(0, indices).reshape(shape)
        x = read_block(x, upper_ples[:, i], keys, values, older, model.blocks[cut+i])
    return fixed_norm(x, model.final_norm).to(x.dtype)


class ValueTrainingForward:
    """One dense graph for the sampled, withdrawn and full-vocabulary phases."""
    def __init__(self, raw, mode=None):
        self.raw = raw
        def features(x):
            history = []
            hidden = raw._decoder(x, value_history=history)
            return hidden, tuple(history)
        self.features = torch.compile(features,mode=mode,dynamic=False) if mode else features

    def __call__(self, x, y, sampled_candidates=None, sampled_targets=None, return_value_history=False):
        hidden, history = self.features(x)
        weight = self.raw.token_embedding.weight
        labels = y
        if sampled_candidates is not None:
            weight = weight.index_select(0, sampled_candidates).to(hidden.dtype)
            labels = sampled_targets
        loss = self.raw._linear_ce(hidden.flatten(0,1), labels.reshape(-1), weight=weight)
        return (loss, history) if return_value_history else loss


def sampled_value_batch(model, raw, loader, builder, requested, device, dtype, denominator,
                        update, micro, weight, record=None, cache=None):
    from train import autocast_context
    x, y, cpu_y = loader.next_batch(return_cpu_targets=True)
    ids, positions, width = builder.build(requested, cpu_y)
    kwargs = {}
    labels = y.reshape(-1)
    if ids is not None:
        candidates = to_device(ids, device)
        labels = to_device(positions, device).reshape(-1)
        kwargs = dict(sampled_candidates=candidates, sampled_targets=labels)
    layout = select_sites(cpu_y.reshape(y.shape), denominator, update, micro) if weight else None
    n = len(layout[0]) if layout is not None else 0
    if n and cache is not None:
        sites, older, cues, inverse = layout
        fresh, lookup = cache.plan(cues, inverse, update)
        layout = (sites, older, fresh, lookup)
    unique = len(layout[2]) if n else 0
    if record:
        record(x.numel(), (n, unique))
    with autocast_context(device, dtype):
        if not n:
            hard = model(x, y, **kwargs)
            return hard, width, (n, unique), x.numel(), hard.detach()
        hard, history = model(x, y, return_value_history=True, **kwargs)
        sites, older, cues, inverse = (to_device(a, device) for a in layout)
        hidden = conditional_hidden(raw, history, sites, older, cues, inverse, cache)
        head = raw.token_embedding.weight.detach()
        if ids is not None:
            head = head.index_select(0, candidates).to(hidden.dtype)
        auxiliary = raw._linear_ce(hidden, labels.index_select(0, sites+1), weight=head)
        loss = hard + auxiliary * (weight * n / x.numel())
    return loss, width, (n, unique), x.numel(), hard.detach()

