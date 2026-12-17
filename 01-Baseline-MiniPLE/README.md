# MiniPLE baseline

[Project](../) · [Comparison](../05-All-Experiments/) · [Model](src/model.py) · [Trainer](src/train.py) · [Configuration](configs/training.json)

**Dense causal decoder** · 146,496,016 parameters · RTX 3090 · 300 W limit

This is the unchanged MiniPLE architecture trained from scratch on the reconstructed corpus. The 3B label describes its token budget. The official reference scored 3.008161 on its historical run. This reproduction is the experimental control for Bumble-C.

## Decoder

1. Byte pair encoding maps text into a 32,768-token vocabulary. Each sequence contains 2,048 positions with a 640-dimensional residual stream.
2. Each of 18 pre-normalized blocks uses eight query heads and two key/value heads of width 64. Blocks 1, 2, 6, 10, 14 and 18 attend globally without position embeddings. The other twelve use rotary positions over a causal window of 256 tokens. Each query head has a learned attention sink.
3. After the attention residual, a squared-ReLU network expands each position to 3,072 channels and projects back to 640. Each block gates a 64-dimensional per-layer lexical input using the current hidden state.
4. Final RMS normalization and the tied token matrix yield logits for the next token.

## Training

One update covers 20 sequences × 2,048 positions × 4 accumulation steps. Muon updates hidden matrices and AdamW updates the other parameters. Rates peak at 0.0008 and 0.0006 after a 62-update warmup. Candidate sets expand from 10,240 to 14,336, then to the full vocabulary for 5,493 updates of linear cooldown.

Training starts on English Ultra-FineWeb L2 text. After 9,155 updates its share falls to 75%, then 50% during cooldown. Synthetic Q&A and multi-style examples split the remainder.

## Validation

| Next-token CE | Perplexity | Training time | Updates | Processed tokens |
|---:|---:|---:|---:|---:|
| **3.009509** | 20.277 | 11:29:14 | 18,310 | 2,999,910,400 |

The fixed evaluation covers 262,144 targets across 128 sequences, with all 32,768 vocabulary entries scored.

![Validation CE over training time](results/learning.png)

The [reference baseline](../05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/) repeats this recipe on the reference schedule and stopping rule of Fast16, on the RTX 3090 used by the reference MTP runs, at 350 W. It finished at 3.009984 in 10:41:04 and did not reach the course target of 3.008244.

## Zero-shot evaluation

| Zero-shot task | Questions | Metric | Score | Δ vs local control |
|:--|--:|:--|--:|--:|
| HellaSwag | 10,042 | Normalized accuracy | 32.50% | +0.00 pp |
| PIQA | 1,838 | Accuracy | 64.20% | +0.00 pp |
| ARC-Easy | 2,376 | Accuracy | 53.83% | +0.00 pp |
| ARC-Challenge | 1,172 | Normalized accuracy | 26.45% | +0.00 pp |

The last validation came within 0.001348 CE of the historical reference. The data slices differed. Use this run for comparisons on our reconstructed files.

[Validation history](results/validation.csv) · [Training events](results/training.jsonl) · [Full evaluation](results/benchmarks.json)

## Recorded execution

| Updates | Source snapshot | Charged seconds | Timing endpoint |
|:---|:---|---:|:---|
| 1–18,310 | [ee247630da](src/) | 41,354.03 | checkpoint save |

[Environment and command](configs/execution.json) · [Lineage](configs/lineage.json) · [Source integrity](configs/source.json) · [Setup and evaluation](../resources/)

The model release holds the four reference runs. The weights of this run are not released. The closest released state is the [reference baseline](../05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/).

[Download the reference baseline checkpoint](https://github.com/marildoC/Bumble-C/releases/download/models-v1.0/reference-baseline-miniple-18310.pt) · [Load and verify](../05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/checkpoints/)
