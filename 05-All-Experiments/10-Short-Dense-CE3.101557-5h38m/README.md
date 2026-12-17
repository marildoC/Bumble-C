# Short dense

[Project](../../) · [All experiments](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Config](configs/training.json)

**Dense decoder · short schedule** · 146.5M parameters · RTX 3090 · 310 W limit

## What it tests

Baseline dense next-token decoder with NorMuon trained on a shortened 8,750-update budget (L2 text only): 6,000 updates at 10,240 candidates followed by a 2,750-update full-vocabulary square-root cooldown. Serves as the reference for [Early full vocabulary](../11-Early-Full-Vocabulary-CE3.101658-5h50m/) and [Matched dense control](../09-Matched-Dense-Control-CE3.093945-5h58m/).

## Results

| Val CE ↓ | Perplexity | Wall time | Updates | Tokens |
|--:|--:|--:|--:|--:|
| **3.101557** | 22.233 | 5:38:31 | 8,750 | 1.43B |

![Validation CE over training time](results/learning.png)

| Task | Score | Δ vs local control |
|:--|--:|--:|
| HellaSwag | 30.75% | -1.75 pp |
| PIQA | 63.11% | -1.09 pp |
| ARC-Easy | 50.88% | -2.95 pp |
| ARC-Challenge | 25.26% | -1.19 pp |

**Takeaway:** Switching to full-vocabulary scoring 3,000 updates earlier yielded nearly identical CE, whereas spending budget on 500 extra sampled updates in the matched control improved CE by `0.007612`.

---

**Lineage:** 1–6,000 ([NorMuon prefix](../../resources/prefixes/normuon/src/)) → 6,001–8,750 ([`1925343563`](src/)).  
**Records:** [Validation](results/validation.csv) · [Events](results/training.jsonl) · [Benchmarks](results/benchmarks.json) · [Execution](configs/execution.json) · [Lineage](configs/lineage.json) · [Integrity](configs/source.json) · [Guide](../../resources/)  
*Weights and intermediate parent states are outside the 4-model reference release.*
