# Multirate copy

[Project](../../) · [All experiments](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Config](configs/training.json)

**Multirate decoder · copy mechanism** · 137.3M parameters · RTX 3090 · 300 W limit

## What it tests

Tests a hierarchical multirate architecture: 4 blocks operate on single tokens, 4 on token pairs, and 10 on groups of 4, combined with a pointer/copy mechanism over seen context and a grouped vocabulary head.

## Results

| Val CE ↓ | Perplexity | Wall time | Updates | Tokens |
|--:|--:|--:|--:|--:|
| **3.223471** | 25.115 | 4:47:33 | 14,000 † | 2.29B |

*† Stopped early by the training controller during cooldown.*

![Validation CE over training time](results/learning.png)

| Task | Score | Δ vs local control |
|:--|--:|--:|
| HellaSwag | 30.70% | -1.80 pp |
| PIQA | 61.75% | -2.45 pp |
| ARC-Easy | 47.52% | -6.31 pp |
| ARC-Challenge | 24.15% | -2.30 pp |

**Takeaway:** Copying helped repeated tokens, but generating rare tokens on first appearance lagged badly—trailing the dense baseline (`3.132970`) by `0.090501 CE` at update 14,000.

---

**Records:** [Source (`9037f7d37c`)](src/) · [Validation](results/validation.csv) · [Events](results/training.jsonl) · [Benchmarks](results/benchmarks.json) · [Execution](configs/execution.json) · [Lineage](configs/lineage.json) · [Integrity](configs/source.json) · [Guide](../../resources/)  
*Weights are outside the 4-model reference release.*
