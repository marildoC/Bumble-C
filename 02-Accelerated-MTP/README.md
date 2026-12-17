# Accelerated MTP · 72%

[Project](../) · [Comparison](../05-All-Experiments/) · [Model](src/model.py) · [Trainer](src/train.py) · [Configuration](configs/training.json)

**Dense decoder · temporary multi-token supervision** · 146,496,016 parameters · RTX 3090 · 310 W limit

The deployed network is the full-width MiniPLE decoder. One output distribution learns three future positions early in training. For available targets, the initial relative weights are 4, 2 and 1. The third-token term reaches zero by update 1,500, and the second-token term by 3,000.

## Execution

The compiled decoder uses FP16 for expensive matrix work. Scaling around the squared-ReLU activation controls intermediate magnitudes. Per-layer embeddings and the vocabulary projection use BF16. Master parameters remain in FP32. NorMuon balances row magnitudes in hidden-matrix updates while preserving their overall scale.

## Rate schedule

| Updates | NorMuon | AdamW | Vocabulary |
|---|---:|---:|---|
| 1–6,000 | Warm up to 0.001600 | Warm up to 0.001200 | 10,240 candidates |
| 6,001–9,500 | 0.001152 | 0.000864 | 10,240 candidates |
| 9,501–12,250 | Decay to zero | Decay to zero | All 32,768 |

The 72% multiplier applies to doubled peak rates. The optimizer moments continue across the change. The run switches from L2 to the 75% L2 mixture after update 9,155. A decision at update 9,250 allowed another 250 sampled updates under the time budget. The [saved decision](configs/cooldown.json) fixes the observed endpoint. The original launch argument of 12,000 describes the schedule before that decision. Cooldown multiplies the reduced rates by one minus the square root of progress.

Inspect the [activation scaling](src/range_mlp.py), [precision policy](src/range_execution.py), [schedule](src/cooldown.py), [numerical health](results/health.csv), [paired benchmark comparisons](results/paired-tasks.json) and [separate passage evaluation](results/passage-panel.json).

## Validation

| Next-token CE | Perplexity | Training time | Updates | Processed tokens |
|---:|---:|---:|---:|---:|
| **3.016630** | 20.422 | 5:44:26 | 12,250 | 2,007,040,000 |

The fixed evaluation covers 262,144 targets across 128 sequences, with all 32,768 vocabulary entries scored.

![Validation CE over training time](results/learning.png)

The [reference accelerated MTP](../05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/) run keeps this recipe's execution and doubled peak rates on the full 18,310-update schedule of Fast16, without the 72% rate drop. It reached the course target at update 17,500 with 3.002041 CE in 7:39:53.

## Zero-shot evaluation

| Zero-shot task | Questions | Metric | Score | Δ vs local control |
|:--|--:|:--|--:|--:|
| HellaSwag | 10,042 | Normalized accuracy | 32.58% | +0.08 pp |
| PIQA | 1,838 | Accuracy | 64.47% | +0.27 pp |
| ARC-Easy | 2,376 | Accuracy | 52.95% | -0.88 pp |
| ARC-Challenge | 1,172 | Normalized accuracy | 25.51% | -0.94 pp |

Relative to the 12,000-update accelerator, CE improved by 0.029115. A separate passage panel showed a 0.029025 improvement. The rate changes and 250 extra updates varied together. The final model was 0.007121 above our reproduced baseline and 0.016630 above the 3.0000 objective.

[Validation history](results/validation.csv) · [Training events](results/training.jsonl) · [Full evaluation](results/benchmarks.json) · [Item scores](results/item-scores.csv)

The curve includes the parent up to the fork. The archived continuation requires the precise parent state and run records. Intermediate states are outside this release. The source for each stage is linked in the table below. The final state is suitable for inference and evaluation.

## Recorded execution

| Updates | Source snapshot | Charged seconds | Timing endpoint |
|:---|:---|---:|:---|
| 1–4,250 | [bccff6d7b1](../resources/prefixes/double/src/) | 6,891.21 | checkpoint save |
| 4,251–6,000 | [9178e1e4b7](../resources/prefixes/continuation/src/) | 2,984.30 | checkpoint save |
| 6,001–12,250 | [55c0438047](src/) | 10,790.10 | checkpoint save |

[Environment and command](configs/execution.json) · [Lineage](configs/lineage.json) · [Source integrity](configs/source.json) · [Setup and evaluation](../resources/)

The model release holds the four reference runs. The weights of this run are not released. The closest released state is the [reference accelerated MTP](../05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/).

[Download the reference accelerated MTP checkpoint](https://github.com/marildoC/Bumble-C/releases/download/models-v1.0/reference-accelerated-mtp-17500.pt) · [Load and verify](../05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/checkpoints/)
