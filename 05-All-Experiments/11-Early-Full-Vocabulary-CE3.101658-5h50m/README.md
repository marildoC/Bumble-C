# Early full vocabulary

[Project](../../) · [Comparison](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Configuration](configs/training.json)

**Dense decoder · earlier exact scoring** · 146,496,016 parameters · RTX 3090 · 310 W limit

This dense next-token run with NorMuon tests the cost of exact vocabulary scoring. It uses 10,240 candidates for 3,000 updates. It then scores all tokens for 3,000 updates before starting the same 2,750-update cooldown as the short dense run.

Both runs finish at update 8,750 and use only L2 text.

## Validation

| Next-token CE | Perplexity | Training time | Updates | Processed tokens |
|---:|---:|---:|---:|---:|
| **3.101658** | 22.235 | 5:50:02 | 8,750 | 1,433,600,000 |

The fixed evaluation covers 262,144 targets across 128 sequences, with all 32,768 vocabulary entries scored.

![Validation CE over training time](results/learning.png)

## Zero-shot evaluation

| Zero-shot task | Questions | Metric | Score | Δ vs local control |
|:--|--:|:--|--:|--:|
| HellaSwag | 10,042 | Normalized accuracy | 30.67% | -1.83 pp |
| PIQA | 1,838 | Accuracy | 63.17% | -1.03 pp |
| ARC-Easy | 2,376 | Accuracy | 50.80% | -3.03 pp |
| ARC-Challenge | 1,172 | Normalized accuracy | 25.09% | -1.37 pp |

Scoring all vocabulary entries 3,000 updates earlier cost an extra 11 minutes 31 seconds. CE increased by 0.000101, a negligible difference at this scale.

[Validation history](results/validation.csv) · [Training events](results/training.jsonl) · [Full evaluation](results/benchmarks.json)

The curve includes the parent up to the fork. The archived continuation requires the precise parent state and run records. Intermediate states are outside this release.

## Recorded execution

| Updates | Source snapshot | Charged seconds | Timing endpoint |
|:---|:---|---:|:---|
| 1–3,000 | [93399b171f](../../resources/prefixes/normuon/src/) | 6,749.99 | process exit |
| 3,001–8,750 | [5068f0cc5c](src/) | 14,252.21 | checkpoint save |

[Environment and command](configs/execution.json) · [Lineage](configs/lineage.json) · [Source integrity](configs/source.json) · [Setup and evaluation](../../resources/)

The release includes source and measurements for this run. Its weights are outside the release, which holds the four reference runs.
