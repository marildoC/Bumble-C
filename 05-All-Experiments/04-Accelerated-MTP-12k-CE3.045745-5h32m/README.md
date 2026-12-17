# Accelerated MTP · 12k

[Project](../../) · [All experiments](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Config](configs/training.json)

**Dense decoder · temporary MTP + FP16 execution** · 146.5M parameters · RTX 3090 · 310 W limit

## What it tests

First FP16-accelerated MTP run at **baseline peak learning rates** (NorMuon `0.0008`, AdamW `0.0006`). Uses temporary 3-token supervision through update 3,000, range-scaled FP16 matrix execution with BF16 lexical/output ops and FP32 masters, 10,240 candidates through update 9,250, and a 2,750-update full-vocabulary square-root cooldown (ending on 75% L2 text).

## Results

| Val CE ↓ | Perplexity | Wall time | Updates | Tokens |
|--:|--:|--:|--:|--:|
| **3.045745** | 21.026 | 5:32:10 | 12,000 | 1.97B |

![Validation CE over training time](results/learning.png)

| Task | Score | Δ vs local control |
|:--|--:|--:|
| HellaSwag | 31.80% | -0.71 pp |
| PIQA | 64.25% | +0.05 pp |
| ARC-Easy | 52.10% | -1.73 pp |
| ARC-Challenge | 24.40% | -2.05 pp |

**Takeaway:** Completed 2,750 more updates than [Original MTP](../../03-Original-MTP/) in 14m 38s less wall time, lowering CE by `0.038362`. [Accelerated MTP · 72%](../../02-Accelerated-MTP/) gained another `0.029115 CE` by doubling the peak rates, adding the 72% stage and 250 more updates together.

---

**Records:** [Source (`b99174e67f`)](src/) · [Validation](results/validation.csv) · [Events](results/training.jsonl) · [Benchmarks](results/benchmarks.json) · [Item scores](results/item-scores.csv) · [Execution](configs/execution.json) · [Lineage](configs/lineage.json) · [Integrity](configs/source.json) · [Guide](../../resources/)  
*Weights are outside the 4-model reference release.*
