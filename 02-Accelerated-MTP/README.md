# Accelerated MTP · 72%


[Project](../) · [All experiments](../05-All-Experiments/) · [Model](src/model.py) · [Trainer](src/train.py) · [Config](configs/training.json) · [Ledger](LEDGER.md) · [Demonstration](DEMONSTRATION.md)

**Dense decoder · temporary MTP + FP16 execution** · 146.5M parameters · RTX 3090 · 310 W limit

> Principal **6-hour-budget** recipe (`5:44:26`, 33% fewer tokens than baseline). **Exploratory run, not a Track C result.** It used the earlier target and did not save a first-crossing checkpoint. For the full 350 W schedule that reached our lowest loss (**3.002041 CE** in **7:39:53**), see [Reference accelerated MTP](../05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/).

## Method & schedule

Combines early 3-token supervision (weights `4:2:1`, fading to next-token-only by update 3,000) with FP16 matrix execution, [range-scaled squared-ReLU](src/range_mlp.py), BF16 embeddings/vocab head, FP32 master weights, and NorMuon.

| Updates | NorMuon | AdamW | Vocabulary |
|:--|--:|--:|:--|
| 1–6,000 | Warm up → `0.001600` | Warm up → `0.001200` | 10,240 candidates (MTP through 3,000) |
| 6,001–9,500 | `0.001152` (72%) | `0.000864` (72%) | 10,240 candidates (state retained) |
| 9,501–12,250 | $1-\sqrt{u}$ decay → 0 | $1-\sqrt{u}$ decay → 0 | Full 32,768 |

At update 9,250, the [time-budget check](configs/cooldown.json) added 250 sampled updates before the 2,750-update cooldown; data switches to 75% L2 after update 9,155. See [precision policy](src/range_execution.py), [cooldown schedule](src/cooldown.py), [numerical health](results/health.csv), [paired benchmarks](results/paired-tasks.json), and [passage panel](results/passage-panel.json).

## Validation

| Val CE ↓ | Perplexity | Wall time | Updates | Tokens |
|--:|--:|--:|--:|--:|
| **3.016630** | 20.422 | 5:44:26 | 12,250 | 2.01B |

![Validation CE over training time](results/learning.png)

Improved over the 12k accelerated run by `0.029115 CE` (confirmed by a `0.029025 CE` gain on the separate passage panel), finishing `0.007121 CE` above the 11h 29m baseline in half the time.

## Zero-shot evaluation

| Task | Score | Δ vs local control |
|:--|--:|--:|
| HellaSwag | 32.58% | +0.08 pp |
| PIQA | 64.47% | +0.27 pp |
| ARC-Easy | 52.95% | -0.88 pp |
| ARC-Challenge | 25.51% | -0.94 pp |

[Validation CSV](results/validation.csv) · [Training events](results/training.jsonl) · [Benchmarks](results/benchmarks.json) · [Item scores](results/item-scores.csv)

---

**Lineage:** Updates 1–4,250 ([double prefix](../resources/prefixes/double/src/)) → 4,251–6,000 ([continuation](../resources/prefixes/continuation/src/)) → 6,001–12,250 ([final stage](src/)). Intermediate parent checkpoints are outside the release.  
**Records:** [Execution](configs/execution.json) · [Lineage](configs/lineage.json) · [Integrity](configs/source.json) · [Reproduction guide](../resources/)  
**Checkpoint:** Weights of this local run are not released; closest released state is [Reference accelerated MTP](../05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/) — [Download `reference-accelerated-mtp-17500.pt`](https://github.com/marildoC/Bumble-C/releases/download/models-v1.0/reference-accelerated-mtp-17500.pt) · [Load & verify](../05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/checkpoints/)
