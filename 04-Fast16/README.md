# Fast16


[Project](../) · [All experiments](../05-All-Experiments/) · [Model](src/model.py) · [Trainer](src/train.py) · [Config](configs/training.json) · [Ledger](LEDGER.md) · [Changelog](CHANGELOG.md) · [Demonstration](DEMONSTRATION.md)

**Dense decoder · FP16 execution & 2× learning rates** · 146.5M parameters · RTX 3090 · 350 W limit

> One of the four 350 W [reference runs](../resources/reference-runs/) — **fastest model to reach the `3.008244` target** (`7:17:06`, 560 updates early), on its own RTX 3090 without a matched baseline on that GPU. Keeps the exact MiniPLE architecture, data order, and next-token objective unchanged.

## Key changes over baseline

- **FP16 with FP16 accumulation:** Training matrix products use cuBLAS FP16 accumulation ([`fp16_accum.py`](src/fp16_accum.py)) with dynamic loss scaling; the vocabulary loss head ([`liger_head.py`](src/liger_head.py)) and validation stay in BF16 (avoiding small-gradient underflow) with FP32 master weights.
- **Custom Triton kernels:** Fused squared-ReLU forward/backward inside FP16-accumulating GEMMs ([`fp16_mlp.py`](src/fp16_mlp.py)), one-pass residual-add + RMSNorm backward ([`fused_norm.py`](src/fused_norm.py)), and attention-sink gradients reused from FlashAttention's row sum.
- **Split compilation & larger head chunks:** [Compiling the decoder separately](src/split_compile.py) from the loss head avoids recompilation stalls when candidate vocabulary size changes.
- **2× peak learning rates:** Muon (`0.0016`) and AdamW (`0.0012`) follow the baseline 62-update warmup and 18,310-update schedule, stopping at the first validation `≤ 3.008244`.

| Updates | Muon | AdamW | Vocabulary |
|:--|--:|--:|:--|
| 1–10,437 | 62-update warmup, then `0.001600` | 62-update warmup, then `0.001200` | 10,240 candidates |
| 10,438–12,817 | `0.001600` | `0.001200` | 14,336 candidates |
| 12,818–17,750 | Linear decay (stopped at ~0.10×) | Linear decay | Full 32,768 |

## Validation & throughput

| Val CE ↓ | Perplexity | Wall time | Updates | Tokens |
|--:|--:|--:|--:|--:|
| **3.002137** | 20.129 | **7:17:06** | 17,750 | 2.91B |

Primary timer (process launch → saved target checkpoint) as shown; secondary timer (training start → same checkpoint) `7:17:01`. Parameters: `146,496,016` total, trainable, active per token and deployed. Single seed (1337), development-set result on the public validation set.

![Validation CE over training time](results/learning.png)

**Course plots:** [CE vs consumed tokens](results/plots/ce-vs-tokens.png) · [CE vs elapsed time](results/plots/ce-vs-time.png) · [Training objectives by candidate count](results/plots/training-loss.png). They use the same format as the other reference runs, mark the target and the schedule and data boundaries, and overlay the reference baseline, which ran on a different RTX 3090. They are drawn from `results/validation.csv` and `results/training.jsonl` by `resources/figures.py`.

Reached `3.008384` at update 17,500 and crossed the target at update 17,750 (`3.002137`), finishing 22m 47s ahead of [Reference accelerated MTP](../05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/) (on a separate RTX 3090). Frozen evaluation reproduced the trainer's CE exactly ([evaluation](results/evaluation.json)).

| Vocabulary phase | Fast16 (350 W) | Reference baseline (350 W, other GPU) | Speedup |
|:--|--:|--:|--:|
| 10,240 candidates | **117,675 tok/s** | 82,949 tok/s | 1.42× |
| 14,336 candidates | **114,414 tok/s** | 82,067 tok/s | 1.39× |
| Full 32,768 | **101,134 tok/s** | 73,202 tok/s | 1.38× |

Medians of steady 10-update windows. The [reference baseline](../05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/) ran on a different RTX 3090, so these ratios include any difference between the two GPUs. Against the exploratory 300 W baseline the ratios were 1.53×, 1.51× and 1.48×.

Initial compile took 113 s with zero recompilation stalls, zero loss-scale overflow skips, and 19.73 GiB peak allocated memory (20.29 GiB reserved).

## Zero-shot evaluation

| Task | Score | Δ vs reference baseline |
|:--|--:|--:|
| HellaSwag | **33.64%** | +0.45 pp |
| PIQA | 63.98% | -0.05 pp |
| ARC-Easy | 53.87% | +0.13 pp |
| ARC-Challenge | 25.34% | +0.09 pp |

Highest HellaSwag score across all Bumble-C models (`+1.14 pp` vs. local 300 W baseline), but only 0.34 pp above the next reference run, within one standard error (single-seed SEs 0.47–1.27 pp).

[Validation CSV](results/validation.csv) · [Training events](results/training.jsonl) · [Target crossing](results/target.json) · [Benchmarks](results/benchmarks.json)

<details>
<summary><strong>Launcher variables & unit tests</strong></summary>

`scripts/train.sh` reads these environment variables (recorded in [`configs/execution.json`](configs/execution.json)):

| Variable | Value | Effect |
|:--|:--|:--|
| `DTYPE` | `fp16` | FP16 autocast with dynamic loss scaling |
| `FP16_ACCUM` | `1` | FP16 accumulation for training GEMMs |
| `LIGER_FP16_MODE` / `EVAL_DTYPE` | `bf16` | Loss head and validation in BF16 |
| `MLP_BACKEND` | `fused_fp16acc` | Fused squared-ReLU Triton GEMMs |
| `NORM_BACKEND` | `fused` | One-pass residual add + RMSNorm backward |
| `ATTN_SINK_ROWSUM` | `flash` | Sink gradient from FlashAttention row sum |
| `SPLIT_COMPILE` | `1` | Separate decoder / loss-head compilation |
| `LIGER_CHUNK_MEM_CONST` | `8` | Fewer, larger loss-head chunks |
| `MUON_LR` / `ADAMW_LR` | `1.6e-3` / `1.2e-3` | 2× peak learning rates |
| `TARGET_VAL_LOSS` / `STOP_ON_TARGET` | `3.0082439556717873` / `1` | Stop and save at first qualifying validation |

Also set `TORCHINDUCTOR_COMPILE_THREADS=8` and `OMP_NUM_THREADS=4`. Run CPU unit tests from `04-Fast16/src`: `python -m unittest discover -s tests`.

</details>

## Development records & plots

Full development history (including early pilots, profiling, and ablations) is preserved in [LEDGER.md](LEDGER.md) (3B run = row 87, eval = row 88) and [CHANGELOG.md](CHANGELOG.md). Additional raw artifacts: [metrics.jsonl](results/metrics.jsonl), [result.json](results/result.json), [data-verify.json](results/data-verify.json), [EVAL_REPORT.md](results/evaluation-suite/EVAL_REPORT.md), and [five diagnostic plots from the development report](results/plots/) (`val-ce-vs-tokens`, `val-ce-vs-time`, `train-loss-by-width`, `throughput-and-stability`, `track-c-progression`), which compare Fast16 with the supplied assignment run.

---

**Records:** [Source (`71b8f19859`)](src/) · [Execution](configs/execution.json) · [Lineage](configs/lineage.json) · [Integrity](configs/source.json) · [Reproduce this run](../resources/README.md#reproduce-the-reference-runs)  
**Checkpoint:** [Download `fast16-17750.pt`](https://github.com/marildoC/Bumble-C/releases/download/models-v1.0/fast16-17750.pt) · [Load & verify](checkpoints/)
