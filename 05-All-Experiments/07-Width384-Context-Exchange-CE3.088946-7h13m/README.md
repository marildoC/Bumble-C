# Width 384 · exchange

[Project](../../) · [Comparison](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Configuration](configs/training.json)

**Narrow central blocks · context exchange** · 146,991,064 parameters · RTX 3090 · 300 W limit

The first and last two blocks keep 640 channels. The middle fourteen use 384 active channels and let 256 bypass them. The narrow blocks use four query heads, two key/value heads and feed-forward width 1,536. Hashed vectors encode adjacent token pairs and triples.

At update 9,155 this branch adds six zero-initialized projections. Two projections in each of blocks 6, 10 and 14 let active and bypassed features exchange information without changing the initial function.

## Validation

| Next-token CE | Perplexity | Training time | Updates | Processed tokens |
|---:|---:|---:|---:|---:|
| **3.088946** | 21.954 | 7:13:18 | 18,309 | 2,999,910,400 |

The fixed evaluation covers 262,144 targets across 128 sequences, with all 32,768 vocabulary entries scored.

![Validation CE over training time](results/learning.png)

## Zero-shot evaluation

| Zero-shot task | Questions | Metric | Score | Δ vs local control |
|:--|--:|:--|--:|--:|
| HellaSwag | 10,042 | Normalized accuracy | 31.40% | -1.11 pp |
| PIQA | 1,838 | Accuracy | 63.49% | -0.71 pp |
| ARC-Easy | 2,376 | Accuracy | 52.15% | -1.68 pp |
| ARC-Challenge | 1,172 | Normalized accuracy | 25.09% | -1.37 pp |

CE improved by 0.001562 over the narrow parent. The continuation cost 11 minutes 36 seconds more, partly due to a cold restart. All four benchmark scores fell.

[Validation history](results/validation.csv) · [Training events](results/training.jsonl) · [Full evaluation](results/benchmarks.json)

One failed batch accounts for 163,840 of the charged tokens. The 18,309 completed updates cover 2,999,746,560 targets. This cost follows both branches.

The curve includes the parent up to the fork. The archived continuation requires the precise parent state and run records. Intermediate states are outside this release.

## Recorded execution

| Updates | Source snapshot | Charged seconds | Timing endpoint |
|:---|:---|---:|:---|
| Initial attempt | [641686843e](../08-Width384-Ngram-CE3.090507-7h01m/configs/first-attempt.patch) | 399.73 | process exit |
| 1–9,155 | [8972fcc2a8](../08-Width384-Ngram-CE3.090507-7h01m/src/) | 11,680.85 | checkpoint save |
| 9,156–18,309 | [0c03659829](src/) | 13,917.03 | checkpoint save |

[Environment and command](configs/execution.json) · [Lineage](configs/lineage.json) · [Source integrity](configs/source.json) · [Setup and evaluation](../../resources/)

The release includes source and measurements for this run. Its weights are outside the release, which holds the four reference runs.
