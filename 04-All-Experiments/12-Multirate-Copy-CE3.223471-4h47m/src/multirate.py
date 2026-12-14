"""Causal token/pair/quartet decoder and exact, row-local vocabulary mixture."""
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from model import GQAAttention, MiniPLE, MiniPLEBlock, MiniPLEConfig, ReLU2MLP

MAP_SHA = "dfb5daad3aa725191fce3a4de9b58a9a7aa0950a44b6212356329a3cf13249b1"
PARAMETERS = 137_340_445


@dataclass
class MultirateConfig(MiniPLEConfig):
    architecture_version: int = 3
    attention_pattern: str = "LLLL" + "LG" * 5 + "LLLL"
    shortlist: int = 3072
    groups: int = 8
    prototypes: int = 4
    copy_dim: int = 64
    core_ff: int = 4608
    map_sha256: str = MAP_SHA

    def validate(self):
        # The inherited primitives use the same head and numerical constraints.
        base = MiniPLEConfig(**{k: getattr(self, k) for k in MiniPLEConfig.__dataclass_fields__})
        base.architecture_version = 2
        base.validate()
        if (self.architecture_version != 3 or self.n_layers != 18
                or self.attention_pattern != "LLLL" + "LG" * 5 + "LLLL"
                or not 0 < self.shortlist < self.vocab_size or self.groups < 1
                or (self.vocab_size-self.shortlist) % self.groups or self.prototypes < 1
                or self.core_ff < 1 or self.copy_dim < 1 or self.gradient_checkpointing):
            raise ValueError("Invalid multirate model configuration")


def vocabulary_order(cfg, tokenizer_path):
    size = cfg.vocab_size
    if tokenizer_path is None:
        tokenizer_path = Path(__file__).parent / "baselines/validation/tokenizer.json"
    tok = json.loads(Path(tokenizer_path).read_text())
    by_id = {i: word for word, i in tok["model"]["vocab"].items()}
    by_id.update({row["id"]: row["content"] for row in tok["added_tokens"]})
    if set(by_id) != set(range(size)):
        raise ValueError("Incomplete tokenizer vocabulary")
    order = list(range(cfg.shortlist)) + sorted(range(cfg.shortlist, size),
                                                key=lambda i: (by_id[i].encode("utf-8"), i))
    if hashlib.sha256(np.asarray(order, dtype="<u2").tobytes()).hexdigest() != cfg.map_sha256:
        raise ValueError("Multirate vocabulary permutation hash mismatch")
    return torch.tensor(order)


def accumulation(x):
    return x if x.dtype == torch.float64 else x.float()


def rms(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


class Merge(nn.Linear):
    def __init__(self, width):
        super().__init__(2*width, width, bias=False)

    def forward(self, x):
        n = x.size(1)//2
        return F.linear(rms(x[:, :2*n]).reshape(x.size(0), n, self.in_features), self.weight)


class Read(nn.Module):
    def __init__(self, width, head_dim, backend):
        super().__init__()
        self.d = head_dim
        self.backend = backend
        self.q = nn.Linear(width, 2*head_dim, bias=False)
        self.kv = nn.Linear(width, 2*head_dim, bias=False)
        self.out = nn.Linear(2*head_dim, width, bias=False)
        self.latest_scale = nn.Parameter(torch.tensor(.25))
        self.read_scale = nn.Parameter(torch.tensor(.25))

    def forward(self, low, high):
        b, t, _ = low.shape
        n = high.size(1)+1
        memory = F.pad(rms(high), (0, 0, 1, 0))
        # Query t sees the first floor((t+1)/2) complete writes plus the null.
        q = F.pad(self.q(rms(low)), (0, 0, 1, 2*n-t-1)).reshape(b, n, 4, self.d)
        k, v = self.kv(memory).reshape(b, n, 2, self.d).split(1, dim=2)
        if q.is_cuda and self.backend != "sdpa":
            from flash_attn import flash_attn_func
            a = flash_attn_func(q, k, v, causal=True)
        else:
            a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                               v.transpose(1, 2), is_causal=True).transpose(1, 2)
        a = a.reshape(b, 2*n, 2*self.d)[:, 1:1+t]
        latest = memory.repeat_interleave(2, dim=1)[:, 1:1+t]
        return low + self.latest_scale * latest + self.read_scale * self.out(a)


class ContextBlock(nn.Module):
    def __init__(self, cfg, local):
        super().__init__()
        self.attn = GQAAttention(cfg, is_local=local)
        self.mlp = ReLU2MLP(cfg)

    def forward(self, x, mask):
        x = x + self.attn(x, mask).to(x.dtype)
        return x + self.mlp(x).to(x.dtype)


class MultirateLM(nn.Module):
    def __init__(self, cfg, tokenizer_path=None):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        d = cfg.d_model
        bank_ids = vocabulary_order(cfg, tokenizer_path)
        # Reconstruct from the authenticated tokenizer on every load.
        self.register_buffer("bank_ids", bank_ids, persistent=False)
        inverse = bank_ids.argsort()
        self.register_buffer("id_to_bank", inverse, persistent=False)
        self.cpu_map = inverse.numpy().copy()
        self.tail_size = (cfg.vocab_size-cfg.shortlist)//cfg.groups
        self.token_embedding = nn.Embedding(cfg.vocab_size, d)
        self.ple_embedding = nn.Embedding(cfg.vocab_size, 4*cfg.ple_dim)
        self.ple_context_norm = nn.RMSNorm(d, eps=cfg.rms_eps)
        self.ple_context_proj = nn.Linear(d, 4*cfg.ple_dim, bias=False)
        self.fine = nn.ModuleList(MiniPLEBlock(cfg, True) for _ in range(4))
        self.pair = self._blocks(cfg, 2, "LLLL", cfg.d_ff)
        self.core = self._blocks(cfg, 4, "LG"*5, cfg.core_ff)
        self.merge = nn.ModuleList(Merge(d) for _ in range(2))
        self.read = nn.ModuleList(Read(d, cfg.head_dim, cfg.attn_backend) for _ in range(2))
        self.final_norm = nn.RMSNorm(d, eps=cfg.rms_eps)
        self.roots = nn.Embedding(cfg.groups*cfg.prototypes, d)
        self.group_bias = nn.Parameter(torch.full((cfg.groups,), math.log(
            cfg.shortlist/(cfg.groups*cfg.prototypes)*.30/.70)))
        self.copy_q = nn.Linear(d, cfg.copy_dim, bias=False)
        self.copy_item = nn.Linear(d, cfg.copy_dim, bias=False)
        self.copy_prev = nn.Linear(d, cfg.copy_dim, bias=False)
        self.gate_weight = nn.Parameter(torch.zeros(d))
        self.gate_bias = nn.Parameter(torch.tensor(math.log(.05/.95)))
        self.apply(MiniPLE._init_weights)
        with torch.no_grad():
            for block in [*self.fine, *self.pair, *self.core]:
                block.attn.out_proj.weight.zero_()
                block.mlp.fc2.weight.zero_()
            for merge in self.merge:
                eye = torch.eye(d, dtype=merge.weight.dtype)
                merge.weight.copy_(torch.cat((eye, 2*eye), dim=1)/math.sqrt(5))
        for rate in (1, 2, 4):
            t = torch.arange(cfg.max_seq_len//rate)
            distance = t[:, None]-t
            self.register_buffer(f"mask{rate}", (distance >= 0) & (
                distance < max(1, cfg.local_window//rate)), persistent=False)

    @staticmethod
    def _blocks(cfg, rate, pattern, ff):
        local = replace(cfg, local_window=max(1,cfg.local_window//rate), d_ff=ff)
        blocks = nn.ModuleList(ContextBlock(local, kind == "L") for kind in pattern)
        for block in blocks:
            rope = block.attn.rope
            if rope is not None:
                rope.cos = rope.cos[rate-1::rate].contiguous()
                rope.sin = rope.sin[rate-1::rate].contiguous()
        return blocks

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def active_inventory(self):
        """Streaming weight touches per newly consumed token, with stored KV reused."""
        def count(mod):
            return sum(p.numel() for p in mod.parameters())
        cfg = self.cfg
        native = (count(self.fine)+count(self.ple_context_proj)+count(self.ple_context_norm)
                  +count(self.final_norm)+4*cfg.ple_dim+count(self.copy_q)+count(self.copy_item)
                  +count(self.copy_prev)+self.gate_weight.numel()+1+count(self.roots)+cfg.groups)
        def read_query(r):
            return count(r.q)+count(r.out)+2
        native += read_query(self.read[0])
        pair = count(self.pair)+count(self.merge[0])+count(self.read[0].kv)+read_query(self.read[1])
        quartet = count(self.core)+count(self.merge[1])+count(self.read[1].kv)
        return {"convention": "cache K/V per completed state; add one tied input row if outside scored rows",
                "input_row_if_distinct": cfg.d_model,
                "phase_shortlist": [native+pair*(i%2)+quartet*(i==3)+cfg.shortlist*cfg.d_model
                                    for i in range(4)],
                "extra_tail_per_target": self.tail_size*cfg.d_model,
                "enumeration_output_rows": cfg.vocab_size}

    def encode(self, ids):
        b, t = ids.shape
        if not 0 < t <= self.cfg.max_seq_len:
            raise ValueError("Input length outside the causal context")
        bank = self.id_to_bank[ids]
        emb = MiniPLE._cast_embedding_activation(self.token_embedding(bank))
        x = emb * math.sqrt(self.cfg.d_model)
        ple = (self.ple_embedding(bank).to(emb.dtype) +
               self.ple_context_proj(self.ple_context_norm(emb))) / math.sqrt(2)
        pl = ple.reshape(b, t, 4, self.cfg.ple_dim).unbind(2)
        mask = self.mask1[:t, :t]
        for i in range(2):
            x = self.fine[i](x, pl[i], mask)
        p = self.merge[0](x)
        n = p.size(1)
        if n:
            pm = self.mask2[:n, :n]
            for i in range(2):
                p = self.pair[i](p, pm)
            c = self.merge[1](p)
            m = c.size(1)
            if m:
                for block in self.core:
                    c = block(c, self.mask4[:m, :m])
            p = self.read[1](p, c)
            for i in range(2, 4):
                p = self.pair[i](p, pm)
        x = self.read[0](x, p)
        for i in range(2, 4):
            x = self.fine[i](x, pl[i], mask)
        return self.final_norm(x).to(x.dtype)

    def features(self, ids):
        h = self.encode(ids)
        prev = F.pad(self.copy_prev(h)[:, :-1], (0, 0, 1, 0))
        k = (self.copy_item(h)+prev)/math.sqrt(2)
        gate = accumulation(F.linear(h, self.gate_weight[None]).squeeze(-1)) + self.gate_bias
        offset = torch.arange(1, ids.size(1)+1, device=ids.device, dtype=gate.dtype).log()
        return h, self.copy_q(h), k, gate-offset

    def root_logits(self, h):
        common = F.linear(h, self.token_embedding.weight[:self.cfg.shortlist])
        prot = accumulation(F.linear(h, self.roots.weight)).unflatten(-1, (self.cfg.groups, self.cfg.prototypes))
        groups = torch.logsumexp(prot, -1) + self.group_bias
        return torch.cat((accumulation(common), groups), -1).log_softmax(-1)

    def pack_targets(self, cpu_targets, device):
        bank = self.cpu_map[np.asarray(cpu_targets).reshape(-1)]
        group = (bank-self.cfg.shortlist)//self.tail_size
        def transfer(a):
            x = torch.from_numpy(a)
            return x.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else x.to(device)
        return [transfer(np.flatnonzero(group == g)) for g in range(self.cfg.groups)]

    def generator_target(self, h, y, packed):
        cfg = self.cfg
        h = h.flatten(0, 1)
        bank = self.id_to_bank[y].flatten()
        tail = bank-cfg.shortlist
        root_id = torch.where(tail < 0, bank, cfg.shortlist+tail//self.tail_size)
        root = torch.cat([self.root_logits(ht).gather(1, idx[:,None]).squeeze(1)
                          for ht,idx in zip(h.split(2048), root_id.split(2048))])
        conditional = torch.zeros_like(root)
        for g, rows in enumerate(packed):
            start = cfg.shortlist+g*self.tail_size
            weight = self.token_embedding.weight.narrow(0, start, self.tail_size)
            for tile in rows.split(2048):
                if tile.numel():
                    logits = accumulation(F.linear(h.index_select(0,tile), weight))
                    lp = -F.cross_entropy(logits, bank.index_select(0,tile)-start, reduction="none")
                    conditional.index_copy_(0, tile, lp)
        return (root+conditional).view_as(y)

    def full_logp(self, ids, feat, start, end):
        """Enumerate original-ID probabilities for a slice of query positions."""
        h, q, k, gate = feat
        z = h[:, start:end]
        roots = self.root_logits(z)
        head = self.cfg.shortlist
        tail = accumulation(F.linear(z, self.token_embedding.weight[head:]))
        tail = tail.unflatten(-1, (self.cfg.groups,self.tail_size)).log_softmax(-1)
        gen = torch.cat((roots[..., :head], (tail+roots[...,head:,None]).flatten(-2)), -1)
        with torch.autocast(device_type=ids.device.type, enabled=False):
            scores = accumulation(q[:, start:end]) @ accumulation(k).transpose(1,2)
            scores = scores/math.sqrt(self.cfg.copy_dim)
        ix = torch.arange(start,end,device=ids.device)
        visible = torch.arange(ids.size(1),device=ids.device)[None,:] <= ix[:,None]
        u = (scores+gate[:,start:end,None]).masked_fill(~visible, -torch.inf)
        den = F.softplus(u.logsumexp(-1, keepdim=True))
        copy = torch.zeros_like(gen)
        bank = self.id_to_bank[ids][:,None,:].expand(-1,end-start,-1)
        copy.scatter_add_(-1, bank, (u-den).exp())
        empty = copy == 0
        logcopy = copy.masked_fill(empty, 1).log().masked_fill(empty, -torch.inf)
        return torch.logaddexp(gen-den, logcopy).index_select(-1, self.id_to_bank)

    def forward(self, input_ids, targets=None, return_logits=False, packed=None):
        features = getattr(self, "train_features", self.features) if self.training else self.features
        feat = features(input_ids)
        if self.training and targets is not None and not return_logits:
            if packed is None:
                packed = self.pack_targets(targets.detach().cpu().numpy(), targets.device)
            gen = self.generator_target(feat[0], targets, packed)
            if input_ids.is_cuda:
                from multirate_copy_kernel import copy_loss
                return copy_loss(feat[1], feat[2], feat[3], gen, input_ids, targets).mean()
            q,k,gate = feat[1:]
            s = q @ k.transpose(1,2)/math.sqrt(self.cfg.copy_dim)+gate.unsqueeze(-1)
            s = s.masked_fill(torch.ones_like(s, dtype=torch.bool).triu(1), -torch.inf)
            hits = s.masked_fill(input_ids[:,None,:] != targets[:,:,None], -torch.inf)
            return (F.softplus(s.logsumexp(-1))-torch.cat((gen.unsqueeze(-1),hits),-1).logsumexp(-1)).mean()
        t = input_ids.size(1)
        tile = max(1, 1024//input_ids.size(0))
        outputs, terms = [], []
        for start in range(0,t,tile):
            end = min(t,start+tile)
            lp = self.full_logp(input_ids, feat, start, end)
            if targets is not None:
                terms.append(-lp.gather(-1,targets[:,start:end,None]).sum())
            if return_logits or targets is None:
                outputs.append(lp)
        loss = torch.stack(terms).sum()/targets.numel() if terms else None
        if targets is not None and not return_logits:
            return loss
        return {"loss": loss, "logits": torch.cat(outputs,1)}
