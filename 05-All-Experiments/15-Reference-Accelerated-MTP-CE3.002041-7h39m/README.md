# Reference accelerated MTP

[Project](../../) · [Comparison](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Configuration](configs/training.json)

**Dense decoder · temporary multi-token supervision on the reference schedule** · 146,496,016 parameters · RTX 3090 · 350 W limit

This run applies the [accelerated MTP](../../02-Accelerated-MTP/) recipe to the 18,310-update schedule of the [baseline](../../01-Baseline-MiniPLE/) and [Fast16](../../04-Fast16/). The decoder, FP16 range-scaled execution, NorMuon and temporary multi-token targets through update 3,000 are unchanged. The [matched-schedule patch](configs/matched-schedule.patch) replaces the shortened three-stage schedule with the reference one and stops at the first scheduled validation at or below the course target of 3.0082439556717873.

NorMuon and AdamW peak at 0.0016 and 0.0012, as in Fast16. Warmup takes 62 updates. The rates stay constant through update 12,817, then decay linearly towards zero at update 18,310. Sampling uses 10,240 candidates, then 14,336 from update 10,437 and all 32,768 tokens from update 12,817. The 72% rate drop of the original accelerated run is not applied.

## Validation

| Next-token CE | Perplexity | Training time | Updates | Processed tokens |
|---:|---:|---:|---:|---:|
| **3.002041** | 20.127 | 7:39:53 | 17,500 | 2,867,200,000 |

The fixed evaluation covers 262,144 targets across 128 sequences, with all 32,768 vocabulary entries scored. The frozen evaluator reproduced the trainer's score exactly on the saved state ([evaluation](results/evaluation.json)).

![Validation CE over training time](results/learning.png)

The target was reached at update 17,500, 810 updates before the scheduled end. The preceding validation at update 17,250 scored 3.010061. From update 3,000 onward the run leads the [reference baseline](../17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/) at every validation. At update 17,500 it was 0.024569 lower than the baseline at the same update. The baseline did not reach the target within 18,310 updates and 10:41:04.

## Zero-shot evaluation

| Zero-shot task | Questions | Metric | Score | Δ vs reference baseline |
|:--|--:|:--|--:|--:|
| HellaSwag | 10,042 | Normalized accuracy | 33.30% | +0.11 pp |
| PIQA | 1,838 | Accuracy | 65.23% | +1.20 pp |
| ARC-Easy | 2,376 | Accuracy | 53.75% | +0.00 pp |
| ARC-Challenge | 1,172 | Normalized accuracy | 26.28% | +1.02 pp |

The run scored at least as high as the reference baseline on all four tasks. Its PIQA score is the highest among the Bumble-C models. Each score comes from a single training run, with standard errors between 0.47 and 1.29 points.

[Validation history](results/validation.csv) · [Training events](results/training.jsonl) · [Raw events](results/metrics.jsonl) · [Target crossing](results/target.json) · [Full evaluation](results/benchmarks.json)

## Throughput

| Vocabulary phase | Reference accelerated MTP | Reference baseline | Ratio |
|:--|--:|--:|--:|
| 10,240 candidates | 110,712 tokens/s | 82,949 tokens/s | 1.33 |
| 14,336 candidates | 107,513 tokens/s | 82,067 tokens/s | 1.31 |
| All 32,768 | 96,034 tokens/s | 73,202 tokens/s | 1.31 |

The values are medians of steady 10-update training windows on the same GPU. Peak memory was 19.71 GiB allocated and 19.75 GiB reserved.

## Recorded execution

| Updates | Source snapshot | Charged seconds | Timing endpoint |
|:---|:---|---:|:---|
| 1–17,500 | [55c0438047](src/) + [patch](configs/matched-schedule.patch) | 27,593.50 | checkpoint save |

The clock starts at process launch and stops once the target checkpoint is written. It includes compilation, 70 scheduled validations and all checkpoint writes. It is one of the four [reference runs](../../resources/reference-runs/). The reference runs of the baseline and both MTP recipes trained in one suite, one after another on one rented RTX 3090 with cold compiler caches. Fast16 ran earlier on another RTX 3090.

[Environment and command](configs/execution.json) · [Lineage](configs/lineage.json) · [Source integrity](configs/source.json) · [Setup and evaluation](../../resources/)

[Download checkpoint](https://github.com/marildoC/Bumble-C/releases/download/models-v1.0/reference-accelerated-mtp-17500.pt) · [Load and verify](checkpoints/)
