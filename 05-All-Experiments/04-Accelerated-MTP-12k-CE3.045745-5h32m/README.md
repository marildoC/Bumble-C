# Accelerated MTP · 12k

[Project](../../) · [Comparison](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Configuration](configs/training.json)

**Dense decoder · temporary multi-token supervision** · 146,496,016 parameters · RTX 3090 · 310 W limit

The dense network keeps one output head. It learns three horizons initially, then predicts only the next token after update 3,000. The compiled training path uses scaled FP16 matrix work with BF16 lexical and output operations and FP32 master parameters.

NorMuon and AdamW peak at 0.0008 and 0.0006. Sampling uses 10,240 candidates through update 9,250. The last 2,750 updates use all 32,768 tokens with a square-root cooldown. The last data mixture is 75% L2 text.

## Validation

| Next-token CE | Perplexity | Training time | Updates | Processed tokens |
|---:|---:|---:|---:|---:|
| **3.045745** | 21.026 | 5:32:10 | 12,000 | 1,966,080,000 |

The fixed evaluation covers 262,144 targets across 128 sequences, with all 32,768 vocabulary entries scored.

![Validation CE over training time](results/learning.png)

## Zero-shot evaluation

| Zero-shot task | Questions | Metric | Score | Δ vs local control |
|:--|--:|:--|--:|--:|
| HellaSwag | 10,042 | Normalized accuracy | 31.80% | -0.71 pp |
| PIQA | 1,838 | Accuracy | 64.25% | +0.05 pp |
| ARC-Easy | 2,376 | Accuracy | 52.10% | -1.73 pp |
| ARC-Challenge | 1,172 | Normalized accuracy | 24.40% | -2.05 pp |

The accelerated run completed 2,750 more updates than original MTP in 14 minutes 38 seconds less. CE improved by 0.038362. Precision, execution and training length all changed.

[Validation history](results/validation.csv) · [Training events](results/training.jsonl) · [Full evaluation](results/benchmarks.json) · [Item scores](results/item-scores.csv)

## Recorded execution

| Updates | Source snapshot | Charged seconds | Timing endpoint |
|:---|:---|---:|:---|
| 1–12,000 | [b99174e67f](src/) | 19,929.79 | checkpoint save |

[Environment and command](configs/execution.json) · [Lineage](configs/lineage.json) · [Source integrity](configs/source.json) · [Setup and evaluation](../../resources/)

The release includes source and measurements for this run. Its weights are outside the release, which holds the four reference runs.
