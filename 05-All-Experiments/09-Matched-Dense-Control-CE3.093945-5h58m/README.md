# Matched dense control

[Project](../../) · [Comparison](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Configuration](configs/training.json)

**Dense decoder · single-token control** · 146,496,016 parameters · RTX 3090 · 310 W limit

The decoder predicts only the next token. NorMuon handles hidden matrices. This control uses the same data order, horizon and cooldown as original MTP, including 6,500 updates with a sampled vocabulary followed by 2,750 updates with full scoring.

The final 95 updates use the 75% L2 mixture. The control inherits the same first 6,000 updates as the short dense model.

## Validation

| Next-token CE | Perplexity | Training time | Updates | Processed tokens |
|---:|---:|---:|---:|---:|
| **3.093945** | 22.064 | 5:58:26 | 9,250 | 1,515,520,000 |

The fixed evaluation covers 262,144 targets across 128 sequences, with all 32,768 vocabulary entries scored.

![Validation CE over training time](results/learning.png)

## Zero-shot evaluation

| Zero-shot task | Questions | Metric | Score | Δ vs local control |
|:--|--:|:--|--:|--:|
| HellaSwag | 10,042 | Normalized accuracy | 31.27% | -1.23 pp |
| PIQA | 1,838 | Accuracy | 63.28% | -0.92 pp |
| ARC-Easy | 2,376 | Accuracy | 51.35% | -2.48 pp |
| ARC-Challenge | 1,172 | Normalized accuracy | 24.49% | -1.96 pp |

Extending the short dense schedule by 500 updates improved CE by 0.007612. At the matched duration in updates, the additional gain from temporary multi-token prediction was 0.009838.

[Validation history](results/validation.csv) · [Training events](results/training.jsonl) · [Full evaluation](results/benchmarks.json) · [Item scores](results/item-scores.csv)

The curve includes the parent up to the fork. The archived continuation requires the precise parent state and run records. Intermediate states are outside this release.

## Recorded execution

| Updates | Source snapshot | Charged seconds | Timing endpoint |
|:---|:---|---:|:---|
| 1–3,000 | [93399b171f](../../resources/prefixes/normuon/src/) | 6,749.99 | process exit |
| 3,001–6,000 | [93399b171f](../../resources/prefixes/normuon/src/) | 6,709.87 | process exit |
| 6,001–9,250 | [0f486f8302](src/) | 8,046.46 | checkpoint save |

[Environment and command](configs/execution.json) · [Lineage](configs/lineage.json) · [Source integrity](configs/source.json) · [Setup and evaluation](../../resources/)

The release includes source and measurements for this run. Its weights are outside the release, which holds the four reference runs.
