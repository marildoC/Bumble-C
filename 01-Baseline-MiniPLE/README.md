# MiniPLE baseline


[Project](../) · [All experiments](../05-All-Experiments/) · [Model](src/model.py) · [Trainer](src/train.py) · [Config](configs/training.json) · [Demonstration](DEMONSTRATION.md)

**Dense causal decoder** · 146.5M parameters · RTX 3090 · 300 W limit

> Unchanged MiniPLE architecture reproduced from scratch on our reconstructed corpus; serves as the **local control** for shorter-budget runs. **Exploratory run, not a Track C result.** It used the earlier target and did not save a first-crossing checkpoint. For the 350 W full-schedule reference run (`3.009984 CE` in `10:41:04`), see [Reference baseline](../05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/).

## Architecture & training

- **Decoder:** 18 pre-normalized Transformer blocks, 640-dim residual stream, 2,048-token context, tied 32,768-token BPE embeddings, and gated 64-dim per-layer lexical embeddings.
- **Attention & MLP:** 8 query / 2 KV heads (width 64) with learned attention sinks; 6 blocks (1, 2, 6, 10, 14, 18) attend globally (NoPE) and 12 use RoPE over a 256-token window. Squared-ReLU MLP expands to 3,072 channels.
- **Schedule:** 18,310 updates (20 × 2,048 × 4 tokens/update = 3.00B tokens). Muon (`0.0008`) and AdamW (`0.0006`) warm up for 62 updates; sampled vocab expands `10,240 → 14,336` at update 10,437 and to the full `32,768` at update 12,817, where the 5,493-update linear cooldown starts. Ultra-FineWeb L2 starts at 100%, shifts to 75% after update 9,155, and 50% during cooldown (remainder synthetic Q&A / multi-style).

## Validation

| Val CE ↓ | Perplexity | Wall time | Updates | Tokens |
|--:|--:|--:|--:|--:|
| **3.009509** | 20.277 | 11:29:14 | 18,310 | 3.00B |

![Validation CE over training time](results/learning.png)

Finished within `0.001348 CE` of the upstream v1.0.2 reference (`3.008161`) on newly reconstructed shards.

## Zero-shot evaluation

| Task | Score | Δ vs reference baseline (350 W) |
|:--|--:|--:|
| HellaSwag | 32.50% | -0.69 pp |
| PIQA | 64.20% | +0.16 pp |
| ARC-Easy | 53.83% | +0.08 pp |
| ARC-Challenge | 26.45% | +1.19 pp |

Same recipe as the [reference baseline](../05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/), so these differences show run-to-run spread (standard errors 0.47–1.27 pp).

[Validation CSV](results/validation.csv) · [Training events](results/training.jsonl) · [Benchmarks](results/benchmarks.json)

---

**Records:** [Source (`ee247630da`)](src/) · [Execution](configs/execution.json) · [Lineage](configs/lineage.json) · [Integrity](configs/source.json) · [Reproduction guide](../resources/)  
**Checkpoint:** Weights of this local run are not released; closest released state is [Reference baseline](../05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/) — [Download `reference-baseline-miniple-18310.pt`](https://github.com/marildoC/Bumble-C/releases/download/models-v1.0/reference-baseline-miniple-18310.pt) · [Load & verify](../05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/checkpoints/)
