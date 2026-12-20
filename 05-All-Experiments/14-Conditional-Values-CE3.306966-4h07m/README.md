# Conditional values

[Project](../../) · [All experiments](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Config](configs/training.json)

**Dense decoder · conditional attention supervision** · 146.5M parameters · RTX 3090 · 310 W limit

## What it tests

Forks [Original MTP](../../03-Original-MTP/) at update 3,000 and adds a training-only auxiliary reader at 1 in 8 positions (updates 3,001–6,000): using an intervening token and two historical attention value slots from the last four blocks, it predicts the following token to push extra supervision into attention values.

## Results

| Val CE ↓ | Perplexity | Wall time | Updates | Tokens |
|--:|--:|--:|--:|--:|
| **3.306966** | 27.302 | 4:07:00 | 6,500 † | 1.06B |

*† Stopped early by the training controller before cooldown.*

![Validation CE over training time](results/learning.png)

| Task | Score | Δ vs local control |
|:--|--:|--:|
| HellaSwag | 30.20% | -2.30 pp |
| PIQA | 62.19% | -2.01 pp |
| ARC-Easy | 48.44% | -5.39 pp |
| ARC-Challenge | 26.11% | -0.34 pp |

**Takeaway:** The auxiliary reader learned its task, but next-token CE was `0.002915` worse than [Original MTP](../../03-Original-MTP/) at update 6,500 (`3.304052`) and the run was terminated before cooldown.

---

**Lineage:** 1–3,000 ([Original MTP](../../03-Original-MTP/src/)) → 3,001–6,500 ([`6df146a941`](src/)).  
**Records:** [Validation](results/validation.csv) · [Events](results/training.jsonl) · [Benchmarks](results/benchmarks.json) · [Item scores](results/item-scores.csv) · [Execution](configs/execution.json) · [Lineage](configs/lineage.json) · [Integrity](configs/source.json) · [Guide](../../resources/)  
*Weights and intermediate parent states are outside the 4-model reference release.*
