# Reference original MTP

[Project](../../) · [Comparison](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Configuration](configs/training.json)

**Dense decoder · temporary multi-token supervision on the reference schedule** · 146,496,016 parameters · RTX 3090 · 350 W limit

This run applies the [original MTP](../../03-Original-MTP/) recipe to the 18,310-update schedule of the [baseline](../../01-Baseline-MiniPLE/) and [Fast16](../../04-Fast16/). The decoder, BF16 execution, NorMuon and temporary multi-token targets are unchanged. The third-token weight reaches zero at update 1,500 and the second-token weight at update 3,000. The [matched-schedule patch](configs/matched-schedule.patch) replaces the 9,250-update square-root cooldown with the reference schedule. It also stops at the first scheduled validation at or below the course target of 3.0082439556717873.

NorMuon and AdamW peak at 0.0008 and 0.0006, the baseline rates. Warmup takes 62 updates. The rates stay constant through update 12,817, then decay linearly towards zero at update 18,310. Sampling uses 10,240 candidates, then 14,336 from update 10,437 and all 32,768 tokens from update 12,817.

## Validation

| Next-token CE | Perplexity | Training time | Updates | Processed tokens |
|---:|---:|---:|---:|---:|
| **3.003684** | 20.160 | 10:33:21 | 18,000 | 2,949,120,000 |

The fixed evaluation covers 262,144 targets across 128 sequences, with all 32,768 vocabulary entries scored. The frozen evaluator reproduced the trainer's score exactly on the saved state ([evaluation](results/evaluation.json)).

![Validation CE over training time](results/learning.png)

The target was reached at update 18,000, 310 updates before the scheduled end. The preceding validation at update 17,750 scored 3.009226. MTP trails the [reference baseline](../17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/) while the auxiliary targets are active. From update 3,000 onward it leads at every validation, by 0.010905 CE at update 18,000. Throughput matches the baseline, so the gain comes from the training target alone.

## Zero-shot evaluation

| Zero-shot task | Questions | Metric | Score | Δ vs reference baseline |
|:--|--:|:--|--:|--:|
| HellaSwag | 10,042 | Normalized accuracy | 33.11% | -0.08 pp |
| PIQA | 1,838 | Accuracy | 64.91% | +0.87 pp |
| ARC-Easy | 2,376 | Accuracy | 54.04% | +0.29 pp |
| ARC-Challenge | 1,172 | Normalized accuracy | 25.26% | +0.00 pp |

ARC-Easy is the highest among the Bumble-C models. Each score comes from a single training run, with standard errors between 0.47 and 1.27 points.

[Validation history](results/validation.csv) · [Training events](results/training.jsonl) · [Raw events](results/metrics.jsonl) · [Target crossing](results/target.json) · [Full evaluation](results/benchmarks.json)

## Throughput

| Vocabulary phase | Reference original MTP | Reference baseline | Ratio |
|:--|--:|--:|--:|
| 10,240 candidates | 83,004 tokens/s | 82,949 tokens/s | 1.00 |
| 14,336 candidates | 81,456 tokens/s | 82,067 tokens/s | 0.99 |
| All 32,768 | 72,808 tokens/s | 73,202 tokens/s | 0.99 |

The values are medians of steady 10-update training windows on the same GPU. Peak memory was 19.25 GiB allocated and 20.41 GiB reserved.

## Recorded execution

| Updates | Source snapshot | Charged seconds | Timing endpoint |
|:---|:---|---:|:---|
| 1–18,000 | [0f486f8302](src/) + [patch](configs/matched-schedule.patch) | 38,000.95 | checkpoint save |

The clock starts at process launch and stops once the target checkpoint is written. It includes compilation, 72 scheduled validations and all checkpoint writes. It is one of the four [reference runs](../../resources/reference-runs/). The reference runs of the baseline and both MTP recipes trained in one suite, one after another on one rented RTX 3090 with cold compiler caches. Fast16 ran earlier on another RTX 3090.

[Environment and command](configs/execution.json) · [Lineage](configs/lineage.json) · [Source integrity](configs/source.json) · [Setup and evaluation](../../resources/)

[Download checkpoint](https://github.com/marildoC/Bumble-C/releases/download/models-v1.0/reference-original-mtp-18000.pt) · [Load and verify](checkpoints/)
