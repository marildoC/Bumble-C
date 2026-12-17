# Reference baseline

[Project](../../) · [Comparison](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Configuration](configs/training.json)

**Dense decoder · MiniPLE reference recipe** · 146,496,016 parameters · RTX 3090 · 350 W limit

This run repeats the [MiniPLE baseline](../../01-Baseline-MiniPLE/) on the GPU used by the two reference MTP runs. The architecture, data order, BF16 execution, Muon and AdamW rates of 0.0008 and 0.0006, and the 18,310-update schedule are those of the reference. Fast16 uses the same schedule. The [matched-schedule patch](configs/matched-schedule.patch) only updates the course target to 3.0082439556717873 and adds a stop at the first scheduled validation at or below it. It does not change training.

Warmup takes 62 updates. The rates stay constant through update 12,817, then decay linearly to zero at update 18,310. Sampling uses 10,240 candidates, then 14,336 from update 10,437 and all 32,768 tokens from update 12,817.

## Validation

| Next-token CE | Perplexity | Training time | Updates | Processed tokens |
|---:|---:|---:|---:|---:|
| **3.009984** | 20.287 | 10:41:04 | 18,310 | 2,999,910,400 |

The fixed evaluation covers 262,144 targets across 128 sequences, with all 32,768 vocabulary entries scored. The frozen evaluator reproduced the trainer's score exactly on the saved state ([evaluation](results/evaluation.json)).

![Validation CE over training time](results/learning.png)

The run did not reach the target. Its endpoint is 0.001740 CE above it. The [reproduced baseline](../../01-Baseline-MiniPLE/) finished at 3.009509 with the same recipe, 0.000475 lower, on a different RTX 3090 at 300 W. That run took 11:29:14. The recipe is the same, so the 48-minute difference reflects the GPU and its power limit. Both reference MTP runs reached the target on this GPU.

## Zero-shot evaluation

| Zero-shot task | Questions | Metric | Score | Δ vs local control |
|:--|--:|:--|--:|--:|
| HellaSwag | 10,042 | Normalized accuracy | 33.19% | +0.69 pp |
| PIQA | 1,838 | Accuracy | 64.04% | -0.16 pp |
| ARC-Easy | 2,376 | Accuracy | 53.75% | -0.08 pp |
| ARC-Challenge | 1,172 | Normalized accuracy | 25.26% | -1.19 pp |

The local control is the [reproduced baseline](../../01-Baseline-MiniPLE/). The two runs share the recipe, so the differences show the run-to-run spread of the scores. Standard errors are between 0.47 and 1.27 points.

[Validation history](results/validation.csv) · [Training events](results/training.jsonl) · [Raw events](results/metrics.jsonl) · [Endpoint record](results/target.json) · [Full evaluation](results/benchmarks.json)

## Throughput

| Vocabulary phase | Reference baseline | Reproduced baseline | Ratio |
|:--|--:|--:|--:|
| 10,240 candidates | 82,949 tokens/s | 76,970 tokens/s | 1.08 |
| 14,336 candidates | 82,067 tokens/s | 75,847 tokens/s | 1.08 |
| All 32,768 | 73,202 tokens/s | 68,454 tokens/s | 1.07 |

The values are medians of steady 10-update training windows. The reproduced baseline ran on a different RTX 3090 at 300 W. Peak memory was 19.24 GiB allocated and 20.15 GiB reserved.

## Recorded execution

| Updates | Source snapshot | Charged seconds | Timing endpoint |
|:---|:---|---:|:---|
| 1–18,310 | [ee247630da](src/) + [patch](configs/matched-schedule.patch) | 38,464.35 | checkpoint save |

The clock starts at process launch and stops once the endpoint checkpoint is written. It includes compilation, 74 scheduled validations and all checkpoint writes. It is one of the four [reference runs](../../resources/reference-runs/). The reference runs of the baseline and both MTP recipes trained in one suite, one after another on one rented RTX 3090 with cold compiler caches. Fast16 ran earlier on another RTX 3090.

[Environment and command](configs/execution.json) · [Lineage](configs/lineage.json) · [Source integrity](configs/source.json) · [Setup and evaluation](../../resources/)

[Download checkpoint](https://github.com/marildoC/Bumble-C/releases/download/models-v1.0/reference-baseline-miniple-18310.pt) · [Load and verify](checkpoints/)
