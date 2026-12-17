# Short dense

[Project](../../) · [Comparison](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Configuration](configs/training.json)

**Dense decoder · short schedule** · 146,496,016 parameters · RTX 3090 · 310 W limit

The original decoder trains with next-token prediction and NorMuon. It uses 10,240 candidates for 6,000 updates, then switches to all 32,768 tokens during a 2,750-update cooldown. The learning rates decrease quickly at first and then more gradually.

This schedule ends before the introduction of Q&A and style examples. The entire run uses L2 text.

## Validation

| Next-token CE | Perplexity | Training time | Updates | Processed tokens |
|---:|---:|---:|---:|---:|
| **3.101557** | 22.233 | 5:38:31 | 8,750 | 1,433,600,000 |

The fixed evaluation covers 262,144 targets across 128 sequences, with all 32,768 vocabulary entries scored.

![Validation CE over training time](results/learning.png)

## Zero-shot evaluation

| Zero-shot task | Questions | Metric | Score | Δ vs local control |
|:--|--:|:--|--:|--:|
| HellaSwag | 10,042 | Normalized accuracy | 30.75% | -1.75 pp |
| PIQA | 1,838 | Accuracy | 63.11% | -1.09 pp |
| ARC-Easy | 2,376 | Accuracy | 50.88% | -2.95 pp |
| ARC-Challenge | 1,172 | Normalized accuracy | 25.26% | -1.19 pp |

Switching to full scoring earlier produced almost the same CE. Extending sampled training by 500 updates yielded a larger improvement in the matched single-token control.

[Validation history](results/validation.csv) · [Training events](results/training.jsonl) · [Full evaluation](results/benchmarks.json)

The curve includes the parent up to the fork. The archived continuation requires the precise parent state and run records. Intermediate states are outside this release.

## Recorded execution

| Updates | Source snapshot | Charged seconds | Timing endpoint |
|:---|:---|---:|:---|
| 1–3,000 | [93399b171f](../../resources/prefixes/normuon/src/) | 6,749.99 | process exit |
| 3,001–6,000 | [93399b171f](../../resources/prefixes/normuon/src/) | 6,709.87 | process exit |
| 6,001–8,750 | [1925343563](src/) | 6,850.97 | checkpoint save |

[Environment and command](configs/execution.json) · [Lineage](configs/lineage.json) · [Source integrity](configs/source.json) · [Setup and evaluation](../../resources/)

The release includes source and measurements for this run. Its weights are outside the release, which holds the four reference runs.
