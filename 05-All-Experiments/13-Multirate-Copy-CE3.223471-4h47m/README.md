# Multirate copy

[Project](../../) · [Comparison](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Configuration](configs/training.json)

**Multirate decoder · copy mechanism** · 137,340,445 parameters · RTX 3090 · 300 W limit

Four blocks process individual tokens, four process pairs and ten process groups of four. A state at each position combines the slower representations with fine-grained context. A copy mechanism can place probability on previously seen tokens while a grouped predictor covers the vocabulary.

The stopping rule ended training during cooldown, at update 14,000. The dense control scored 3.132970 at that same update.

## Validation

| Next-token CE | Perplexity | Training time | Updates | Processed tokens |
|---:|---:|---:|---:|---:|
| **3.223471** | 25.115 | 4:47:33 | 14,000 | 2,293,760,000 |

The fixed evaluation covers 262,144 targets across 128 sequences, with all 32,768 vocabulary entries scored.

![Validation CE over training time](results/learning.png)

## Zero-shot evaluation

| Zero-shot task | Questions | Metric | Score | Δ vs local control |
|:--|--:|:--|--:|--:|
| HellaSwag | 10,042 | Normalized accuracy | 30.70% | -1.80 pp |
| PIQA | 1,838 | Accuracy | 61.75% | -2.45 pp |
| ARC-Easy | 2,376 | Accuracy | 47.52% | -6.31 pp |
| ARC-Challenge | 1,172 | Normalized accuracy | 24.15% | -2.30 pp |

Repeated tokens benefited from copying. The largest weakness was generating rare tokens on their first appearance. The matched control led by 0.090501 CE at the stopping point.

[Validation history](results/validation.csv) · [Training events](results/training.jsonl) · [Full evaluation](results/benchmarks.json)

The controller stopped training early. The time shown is the cost through that stop.

## Recorded execution

| Updates | Source snapshot | Charged seconds | Timing endpoint |
|:---|:---|---:|:---|
| 1–14,000 | [9037f7d37c](src/) | 17,253.29 | checkpoint save |

[Environment and command](configs/execution.json) · [Lineage](configs/lineage.json) · [Source integrity](configs/source.json) · [Setup and evaluation](../../resources/)

The release includes source and measurements for this run. Its weights are outside the release, which holds the four reference runs.
