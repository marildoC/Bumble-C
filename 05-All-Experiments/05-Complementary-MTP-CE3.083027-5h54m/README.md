# Complementary MTP

[Project](../../) · [All experiments](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Config](configs/training.json)

**Dense decoder · complementary supervision** · 146.5M parameters · RTX 3090 · 310 W limit

## What it tests

Tests an alternative early auxiliary head: combines existing feed-forward outputs into a signed correction subtracted for the immediate-token view and added for the later-token view (50% native weight, 25% each auxiliary view), fading to pure next-token loss by update 3,000 with zero inference overhead. Same NorMuon + 9,250-update schedule (2,750 full-vocab cooldown) as [Original MTP](../../03-Original-MTP/).

## Results

| Val CE ↓ | Perplexity | Wall time | Updates | Tokens |
|--:|--:|--:|--:|--:|
| **3.083027** | 21.824 | 5:54:38 | 9,250 | 1.52B |

![Validation CE over training time](results/learning.png)

| Task | Score | Δ vs local control |
|:--|--:|--:|
| HellaSwag | 31.31% | -1.19 pp |
| PIQA | 62.40% | -1.80 pp |
| ARC-Easy | 51.52% | -2.31 pp |
| ARC-Challenge | **26.54%** | +0.09 pp |

**Takeaway:** Validation CE edged out [Original MTP](../../03-Original-MTP/) by `0.001080`, but an independent passage panel reversed the order by `0.001665 CE` while adding 7m 50s overhead—no consistent quality advantage.

---

**Records:** [Source (`1a74cfa992`)](src/) · [Validation](results/validation.csv) · [Events](results/training.jsonl) · [Benchmarks](results/benchmarks.json) · [Item scores](results/item-scores.csv) · [Execution](configs/execution.json) · [Lineage](configs/lineage.json) · [Integrity](configs/source.json) · [Guide](../../resources/)  
*Weights are outside the 4-model reference release.*
