# Width 384 · n-grams

[Project](../../) · [Comparison](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Configuration](configs/training.json)

**Narrow central blocks · hashed n-grams** · 146,401,240 parameters · RTX 3090 · 300 W limit

Blocks 3–16 process only 384 of 640 channels. The remaining channels bypass those blocks and rejoin before the final two blocks. The central network uses four query heads and a feed-forward width of 1,536.

Hashed embeddings for token pairs and triples add local phrase information. The vocabulary and cooldown schedule follow the full-budget control. The [first-attempt patch](configs/first-attempt.patch) reconstructs the earlier failed launch from this source for inspection.

## Validation

| Next-token CE | Perplexity | Training time | Updates | Processed tokens |
|---:|---:|---:|---:|---:|
| **3.090507** | 21.988 | 7:01:42 | 18,309 | 2,999,910,400 |

The fixed evaluation covers 262,144 targets across 128 sequences, with all 32,768 vocabulary entries scored.

![Validation CE over training time](results/learning.png)

## Zero-shot evaluation

| Zero-shot task | Questions | Metric | Score | Δ vs local control |
|:--|--:|:--|--:|--:|
| HellaSwag | 10,042 | Normalized accuracy | 31.53% | -0.98 pp |
| PIQA | 1,838 | Accuracy | 63.66% | -0.54 pp |
| ARC-Easy | 2,376 | Accuracy | 52.44% | -1.39 pp |
| ARC-Challenge | 1,172 | Normalized accuracy | 25.85% | -0.60 pp |

The run used the entire exposure budget in about seven hours. It finished 0.080999 CE above the local control. The original MTP model attained a lower CE with approximately half the tokens.

[Validation history](results/validation.csv) · [Training events](results/training.jsonl) · [Full evaluation](results/benchmarks.json)

One failed batch accounts for 163,840 of the charged tokens. The 18,309 completed updates cover 2,999,746,560 targets. This cost follows both branches.

## Recorded execution

| Updates | Source snapshot | Charged seconds | Timing endpoint |
|:---|:---|---:|:---|
| Initial attempt | [641686843e](configs/first-attempt.patch) | 399.73 | process exit |
| 1–18,309 | [8972fcc2a8](src/) | 24,902.16 | checkpoint save |

[Environment and command](configs/execution.json) · [Lineage](configs/lineage.json) · [Source integrity](configs/source.json) · [Setup and evaluation](../../resources/)

The release includes source and measurements for this run. Its weights are outside the release, which holds the four reference runs.
