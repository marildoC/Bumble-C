# Original MTP

[Project](../) · [Comparison](../05-All-Experiments/) · [Model](src/model.py) · [Trainer](src/train.py) · [Configuration](configs/training.json)

**Dense decoder · temporary multi-token supervision** · 146,496,016 parameters · RTX 3090 · 310 W limit

One shared output distribution learns to assign probability to the next three tokens at each eligible position. Initial relative weights are 4, 2 and 1. At a sequence boundary only available labels contribute. The third-token term fades out by update 1,500 and the second-token term by 3,000.

The final 6,250 updates and all inference use ordinary next-token prediction. NorMuon handles hidden matrices. Candidate sampling uses 10,240 entries through update 6,500. A full-vocabulary cooldown then decreases the rates over 2,750 updates. The last 95 updates include synthetic Q&A and style examples.

See the [supervision objective](src/future_supervision.py) and [training controls](src/future_run.py).

## Validation

| Next-token CE | Perplexity | Training time | Updates | Processed tokens |
|---:|---:|---:|---:|---:|
| **3.084107** | 21.848 | 5:46:48 | 9,250 | 1,515,520,000 |

The fixed evaluation covers 262,144 targets across 128 sequences, with all 32,768 vocabulary entries scored.

![Validation CE over training time](results/learning.png)

The [reference original MTP](../05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m/) run keeps this recipe on the full 18,310-update schedule of Fast16. It reached the course target at update 18,000 with 3.003684 CE in 10:33:21.

## Zero-shot evaluation

| Zero-shot task | Questions | Metric | Score | Δ vs local control |
|:--|--:|:--|--:|--:|
| HellaSwag | 10,042 | Normalized accuracy | 31.41% | -1.10 pp |
| PIQA | 1,838 | Accuracy | 63.22% | -0.98 pp |
| ARC-Easy | 2,376 | Accuracy | 52.44% | -1.39 pp |
| ARC-Challenge | 1,172 | Normalized accuracy | 25.34% | -1.11 pp |

Against the matched single-token run, temporary supervision lowered CE by 0.009838 at the same horizon and exposure. HellaSwag, ARC-Easy and ARC-Challenge improved. PIQA was 0.06 percentage points lower.

[Validation history](results/validation.csv) · [Training events](results/training.jsonl) · [Full evaluation](results/benchmarks.json) · [Item scores](results/item-scores.csv)

## Recorded execution

| Updates | Source snapshot | Charged seconds | Timing endpoint |
|:---|:---|---:|:---|
| 1–9,250 | [0f486f8302](src/) | 20,808.32 | checkpoint save |

[Environment and command](configs/execution.json) · [Lineage](configs/lineage.json) · [Source integrity](configs/source.json) · [Setup and evaluation](../resources/)

The model release holds the four reference runs. The weights of this run are not released. The closest released state is the [reference original MTP](../05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m/).

[Download the reference original MTP checkpoint](https://github.com/marildoC/Bumble-C/releases/download/models-v1.0/reference-original-mtp-18000.pt) · [Load and verify](../05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m/checkpoints/)
