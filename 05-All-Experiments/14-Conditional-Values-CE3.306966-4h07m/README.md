# Conditional values

[Project](../../) · [Comparison](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Configuration](configs/training.json)

**Dense decoder · conditional attention supervision** · 146,496,016 parameters · RTX 3090 · 310 W limit

The run shares its first 3,000 updates with original MTP. Training retains the ordinary next-token loss at every position. At one site in eight, a training-only reader uses an intervening token and two historical attention slots from the last four blocks to predict the following token.

Extra gradients reach historical values and their upstream layers. The auxiliary term fades out by update 6,000. The training controller stopped the run at 6,500 before cooldown.

## Validation

| Next-token CE | Perplexity | Training time | Updates | Processed tokens |
|---:|---:|---:|---:|---:|
| **3.306966** | 27.302 | 4:07:00 | 6,500 | 1,064,960,000 |

The fixed evaluation covers 262,144 targets across 128 sequences, with all 32,768 vocabulary entries scored.

![Validation CE over training time](results/learning.png)

## Zero-shot evaluation

| Zero-shot task | Questions | Metric | Score | Δ vs local control |
|:--|--:|:--|--:|--:|
| HellaSwag | 10,042 | Normalized accuracy | 30.20% | -2.30 pp |
| PIQA | 1,838 | Accuracy | 62.19% | -2.01 pp |
| ARC-Easy | 2,376 | Accuracy | 48.44% | -5.39 pp |
| ARC-Challenge | 1,172 | Normalized accuracy | 26.11% | -0.34 pp |

The reader learned its auxiliary task, but ordinary CE was 0.002915 higher than original MTP at the same update. Compare with 3.304052 at that point, since the original run’s final score includes cooldown.

[Validation history](results/validation.csv) · [Training events](results/training.jsonl) · [Full evaluation](results/benchmarks.json) · [Item scores](results/item-scores.csv)

The controller stopped training early. The time shown is the cost through that stop.

The curve includes the parent up to the fork. The archived continuation requires the precise parent state and run records. Intermediate states are outside this release.

## Recorded execution

| Updates | Source snapshot | Charged seconds | Timing endpoint |
|:---|:---|---:|:---|
| 1–3,000 | [0f486f8302](../../03-Original-MTP/src/) | 6,701.79 | checkpoint save |
| 3,001–6,500 | [6df146a941](src/) | 8,118.46 | checkpoint save |

[Environment and command](configs/execution.json) · [Lineage](configs/lineage.json) · [Source integrity](configs/source.json) · [Setup and evaluation](../../resources/)

The release includes source and measurements for this run. Its weights are outside the release, which holds the four reference runs.
