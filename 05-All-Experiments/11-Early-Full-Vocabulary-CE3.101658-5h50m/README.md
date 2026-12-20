# Early full vocabulary

[Project](../../) · [All experiments](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Config](configs/training.json)

**Dense decoder · earlier exact scoring** · 146.5M parameters · RTX 3090 · 310 W limit

## What it tests

Isolates the cost vs. benefit of exact vocabulary scoring on the 8,750-update L2-only schedule: uses 10,240 candidates for only 3,000 updates, then switches to all 32,768 tokens 3,000 updates earlier than [Short dense](../10-Short-Dense-CE3.101557-5h38m/) before the same 2,750-update cooldown.

## Results

| Val CE ↓ | Perplexity | Wall time | Updates | Tokens |
|--:|--:|--:|--:|--:|
| **3.101658** | 22.235 | 5:50:02 | 8,750 | 1.43B |

![Validation CE over training time](results/learning.png)

| Task | Score | Δ vs local control |
|:--|--:|--:|
| HellaSwag | 30.67% | -1.83 pp |
| PIQA | 63.17% | -1.03 pp |
| ARC-Easy | 50.80% | -3.03 pp |
| ARC-Challenge | 25.09% | -1.37 pp |

**Takeaway:** Moving exact vocabulary scoring 3,000 updates earlier added 11m 31s of wall time with essentially zero quality impact (`+0.000101 CE`), validating sampled training during the middle phase.

---

**Lineage:** 1–3,000 ([NorMuon prefix](../../resources/prefixes/normuon/src/)) → 3,001–8,750 ([`5068f0cc5c`](src/)).  
**Records:** [Validation](results/validation.csv) · [Events](results/training.jsonl) · [Benchmarks](results/benchmarks.json) · [Execution](configs/execution.json) · [Lineage](configs/lineage.json) · [Integrity](configs/source.json) · [Guide](../../resources/)  
*Weights and intermediate parent states are outside the 4-model reference release.*
