# Matched dense control

[Project](../../) · [All experiments](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Config](configs/training.json)

**Dense decoder · single-token control** · 146.5M parameters · RTX 3090 · 310 W limit

## What it tests

Exact single-token control for [Original MTP](../../03-Original-MTP/): same dense decoder, NorMuon optimizer, data order, 6,500 sampled-vocabulary updates, 2,750 full-vocabulary cooldown updates (final 95 on 75% L2), and shared 6,000-update prefix with [Short dense](../10-Short-Dense-CE3.101557-5h38m/).

## Results

| Val CE ↓ | Perplexity | Wall time | Updates | Tokens |
|--:|--:|--:|--:|--:|
| **3.093945** | 22.064 | 5:58:26 | 9,250 | 1.52B |

![Validation CE over training time](results/learning.png)

| Task | Score | Δ vs local control |
|:--|--:|--:|
| HellaSwag | 31.27% | -1.23 pp |
| PIQA | 63.28% | -0.92 pp |
| ARC-Easy | 51.35% | -2.48 pp |
| ARC-Challenge | 24.49% | -1.96 pp |

**Takeaway:** Adding 500 sampled updates over [Short dense](../10-Short-Dense-CE3.101557-5h38m/) improved CE by `0.007612`; at this identical 9,250-update horizon, temporary MTP added a further `0.009838 CE` improvement.

---

**Lineage:** 1–6,000 ([NorMuon prefix](../../resources/prefixes/normuon/src/)) → 6,001–9,250 ([`0f486f8302`](src/)).  
**Records:** [Validation](results/validation.csv) · [Events](results/training.jsonl) · [Benchmarks](results/benchmarks.json) · [Item scores](results/item-scores.csv) · [Execution](configs/execution.json) · [Lineage](configs/lineage.json) · [Integrity](configs/source.json) · [Guide](../../resources/)  
*Weights and intermediate parent states are outside the 4-model reference release.*
