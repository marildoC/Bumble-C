# Middle stride 4

[Project](../../) · [All experiments](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Config](configs/training.json)

**Dense decoder · sparse training** · 146.5M parameters · RTX 3090 · 300 W limit

## What it tests

Tests token-level compute sharing in the middle layers during training while keeping the deployed dense architecture unchanged. During compressed updates, each group of four middle blocks computes updates at 1 in 4 positions and causally shares them with nearby positions. The schedule returns gradually to full computation: 11,900 compressed and 6,410 dense updates in total, with every update from 12,500 onward dense. All evaluations run fully dense.

## Results

| Val CE ↓ | Perplexity | Wall time | Updates | Tokens |
|--:|--:|--:|--:|--:|
| **3.149637** | 23.328 | 7:28:49 | 18,310 | 3.00B |

![Validation CE over training time](results/learning.png)

| Task | Score | Δ vs local control |
|:--|--:|--:|
| HellaSwag | 30.38% | -2.12 pp |
| PIQA | 61.86% | -2.34 pp |
| ARC-Easy | 50.67% | -3.16 pp |
| ARC-Challenge | 24.23% | -2.22 pp |

**Takeaway:** Cut wall time by 34.9% at equal token exposure, but even with every update dense from 12,500 onward it left a `+0.140128 CE` gap to the baseline.

---

**Records:** [Source (`21f30cce15`)](src/) · [Validation](results/validation.csv) · [Events](results/training.jsonl) · [Benchmarks](results/benchmarks.json) · [Execution](configs/execution.json) · [Lineage](configs/lineage.json) · [Integrity](configs/source.json) · [Guide](../../resources/)  
*Weights are outside the 4-model reference release.*
