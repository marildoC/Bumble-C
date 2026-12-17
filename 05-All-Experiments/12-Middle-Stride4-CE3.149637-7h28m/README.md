# Middle stride 4

[Project](../../) · [Comparison](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Configuration](configs/training.json)

**Dense decoder · sparse training** · 146,496,016 parameters · RTX 3090 · 300 W limit

During compressed updates, the first and last blocks still process every position. Each group of four middle blocks computes a correction at one position in four. Causal sharing allows nearby positions to reuse available history without access to the future.

The schedule gradually returns to full computation. The run contains 11,900 compressed and 6,410 dense updates. Every update from 12,500 onward is dense. Evaluations use the full deployed decoder throughout.

## Validation

| Next-token CE | Perplexity | Training time | Updates | Processed tokens |
|---:|---:|---:|---:|---:|
| **3.149637** | 23.328 | 7:28:49 | 18,310 | 2,999,910,400 |

The fixed evaluation covers 262,144 targets across 128 sequences, with all 32,768 vocabulary entries scored.

![Validation CE over training time](results/learning.png)

## Zero-shot evaluation

| Zero-shot task | Questions | Metric | Score | Δ vs local control |
|:--|--:|:--|--:|--:|
| HellaSwag | 10,042 | Normalized accuracy | 30.38% | -2.12 pp |
| PIQA | 1,838 | Accuracy | 61.86% | -2.34 pp |
| ARC-Easy | 2,376 | Accuracy | 50.67% | -3.16 pp |
| ARC-Challenge | 1,172 | Normalized accuracy | 24.23% | -2.22 pp |

The run saved 34.9% of the local control’s training time at the same token count. Final CE was higher by 0.140128. The dense finish recovered only part of the gap.

[Validation history](results/validation.csv) · [Training events](results/training.jsonl) · [Full evaluation](results/benchmarks.json)

## Recorded execution

| Updates | Source snapshot | Charged seconds | Timing endpoint |
|:---|:---|---:|:---|
| 1–18,310 | [21f30cce15](src/) | 26,928.71 | checkpoint save |

[Environment and command](configs/execution.json) · [Lineage](configs/lineage.json) · [Source integrity](configs/source.json) · [Setup and evaluation](../../resources/)

The release includes source and measurements for this run. Its weights are outside the release, which holds the four reference runs.
