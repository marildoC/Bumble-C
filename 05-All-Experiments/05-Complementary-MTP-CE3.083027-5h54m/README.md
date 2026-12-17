# Complementary MTP

[Project](../../) · [Comparison](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Configuration](configs/training.json)

**Dense decoder · complementary supervision** · 146,496,016 parameters · RTX 3090 · 310 W limit

A training path combines existing feed-forward outputs into a signed correction. The immediate-token view subtracts that correction and the later-token view adds it. Half the objective weight stays on the native prediction, with a quarter on each auxiliary view.

By update 3,000, only the ordinary prediction remains. The deployed decoder needs no extra parameters. NorMuon updates hidden matrices. Full-vocabulary scoring begins at 6,501 and lasts 2,750 updates.

## Validation

| Next-token CE | Perplexity | Training time | Updates | Processed tokens |
|---:|---:|---:|---:|---:|
| **3.083027** | 21.824 | 5:54:38 | 9,250 | 1,515,520,000 |

The fixed evaluation covers 262,144 targets across 128 sequences, with all 32,768 vocabulary entries scored.

![Validation CE over training time](results/learning.png)

## Zero-shot evaluation

| Zero-shot task | Questions | Metric | Score | Δ vs local control |
|:--|--:|:--|--:|--:|
| HellaSwag | 10,042 | Normalized accuracy | 31.31% | -1.19 pp |
| PIQA | 1,838 | Accuracy | 62.40% | -1.80 pp |
| ARC-Easy | 2,376 | Accuracy | 51.52% | -2.31 pp |
| ARC-Challenge | 1,172 | Normalized accuracy | 26.54% | +0.09 pp |

Validation CE improved by 0.001080 versus original MTP. A separate endpoint panel reversed the order by 0.001665 CE. The correction added about 7 minutes 50 seconds, with no consistent quality advantage.

[Validation history](results/validation.csv) · [Training events](results/training.jsonl) · [Full evaluation](results/benchmarks.json) · [Item scores](results/item-scores.csv)

## Recorded execution

| Updates | Source snapshot | Charged seconds | Timing endpoint |
|:---|:---|---:|:---|
| 1–9,250 | [1a74cfa992](src/) | 21,277.99 | checkpoint save |

[Environment and command](configs/execution.json) · [Lineage](configs/lineage.json) · [Source integrity](configs/source.json) · [Setup and evaluation](../../resources/)

The release includes source and measurements for this run. Its weights are outside the release, which holds the four reference runs.
