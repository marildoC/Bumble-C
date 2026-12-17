# Fast16

[Project](../) · [Comparison](../05-All-Experiments/) · [Model](src/model.py) · [Trainer](src/train.py) · [Configuration](configs/training.json) · [Ledger](LEDGER.md) · [Changelog](CHANGELOG.md)

**Dense decoder · FP16 execution and doubled learning rates** · 146,496,016 parameters · RTX 3090 · 350 W limit

The network, data order, mixture boundaries and 18,310-update schedule are those of the [MiniPLE baseline](../01-Baseline-MiniPLE/). Training and inference use ordinary next-token prediction. Two changes separate this run from the baseline: a faster numerical execution path and both peak learning rates doubled. Training stopped at the first scheduled validation below the upstream v1.1.0 reference loss of 3.0082439556717873.

## Execution

The large matrix products run in FP16 with FP16 accumulation in cuBLAS ([accumulation policy](src/fp16_accum.py)). A dynamic loss scale protects the gradients. The vocabulary projection runs in BF16 ([loss head](src/liger_head.py)). In FP16 its fused loss rounded small probability gradients to zero. Master parameters stay in FP32, and validation runs in BF16 as in the reference.

Custom Triton kernels compute the squared-ReLU forward and backward inside FP16-accumulating matrix products ([fused MLP](src/fp16_mlp.py)). One backward pass handles the residual addition and the pre-MLP RMS normalization ([fused norm](src/fused_norm.py)). The attention-sink gradient reuses a row sum already computed by FlashAttention. The decoder is compiled separately from the loss head ([split compile](src/split_compile.py)), so changing the candidate width does not trigger a recompilation. The loss head uses larger chunks than the reference.

## Rate schedule

| Updates | Muon | AdamW | Vocabulary |
|---|---:|---:|---|
| 1–10,437 | Warm up to 0.001600 | Warm up to 0.001200 | 10,240 candidates |
| 10,438–12,817 | 0.001600 | 0.001200 | 14,336 candidates |
| 12,818–17,750 | Linear decay | Linear decay | All 32,768 |

Both rates are twice the baseline values. Warmup takes 62 updates. Cooldown follows the baseline schedule, which reaches zero at update 18,310. The run stopped 560 updates earlier, with the rate multiplier at about 0.10. The mixture switches to 75% L2 after update 9,155 and to 50% during cooldown.

## Validation

| Next-token CE | Perplexity | Training time | Updates | Processed tokens |
|---:|---:|---:|---:|---:|
| **3.002137** | 20.129 | 7:17:06 | 17,750 | 2,908,160,000 |

The fixed evaluation covers 262,144 targets across 128 sequences, with all 32,768 vocabulary entries scored. The frozen evaluator reproduced the trainer's score exactly on the saved state ([evaluation](results/evaluation.json)).

![Validation CE over training time](results/learning.png)

Compared at the same update, the run leads the baseline through update 7,750. It trails at most validations between updates 8,000 and 13,500, by up to 0.008196 CE at update 12,250. From update 13,750 onward it leads at every validation. At update 17,500 it scored 3.008384, already below the [baseline endpoint](../01-Baseline-MiniPLE/) of 3.009509, after 7:10:16. At update 17,750 it led the baseline at the same update by 0.017764 CE. The baseline needed 18,310 updates and 11:29:14 for its endpoint.

Fast16 is one of the four [reference runs](../resources/reference-runs/). The other three later trained the baseline and both MTP recipes on this schedule, with the same stopping rule and power limit, on a different rented RTX 3090. The [reference baseline](../05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/) missed the target, ending at 3.009984 in 10:41:04. [Accelerated MTP](../05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/) reached it at update 17,500 with 3.002041 in 7:39:53, 22 min 47 s after Fast16.

## Zero-shot evaluation

| Zero-shot task | Questions | Metric | Score | Δ vs local control |
|:--|--:|:--|--:|--:|
| HellaSwag | 10,042 | Normalized accuracy | 33.64% | +1.14 pp |
| PIQA | 1,838 | Accuracy | 63.98% | -0.22 pp |
| ARC-Easy | 2,376 | Accuracy | 53.87% | +0.04 pp |
| ARC-Challenge | 1,172 | Normalized accuracy | 25.34% | -1.11 pp |

HellaSwag rose by 1.14 percentage points, the highest score among the Bumble-C models. ARC-Easy matched the baseline, with one more correct answer out of 2,376. PIQA and ARC-Challenge were lower. Each score comes from a single training run, with standard errors between 0.47 and 1.27 points.

[Validation history](results/validation.csv) · [Training events](results/training.jsonl) · [Target crossing](results/target.json) · [Full evaluation](results/benchmarks.json)

The benchmarks were scored on an RTX 3090 with BF16 autocast, FlashAttention and batch size 8, the protocol of the other Bumble-C scores. Scoring took 134 seconds. See the [setup instructions](../resources/README.md#cuda-environment-and-scoring). The published evaluator also records the checkpoint digest, harness version, device and timing. Apart from the order of two imports it matches the evaluator of the other Bumble-C models. It is the file of development revision 8cc19b2. The development evaluation suite ran it and first reproduced the validation CE exactly. [Source integrity](configs/source.json) keeps the original digest as well.

## Throughput

| Vocabulary phase | Fast16 | Baseline | Ratio |
|:--|--:|--:|--:|
| 10,240 candidates | 117,675 tokens/s | 76,970 tokens/s | 1.53 |
| 14,336 candidates | 114,414 tokens/s | 75,847 tokens/s | 1.51 |
| All 32,768 | 101,134 tokens/s | 68,454 tokens/s | 1.48 |

The values are medians of 10-update training windows. The baseline ran with a 300 W power limit and this run with 350 W. Compiling the first update took 113 seconds. The candidate-width changes caused no recompilation stalls. No update was skipped for loss-scale overflow, and every loss was finite. Peak memory was 19.73 GiB allocated and 20.29 GiB reserved.

## Recorded execution

| Updates | Source snapshot | Charged seconds | Timing endpoint |
|:---|:---|---:|:---|
| 1–17,750 | [71b8f19859](src/) | 26,225.57 | checkpoint save |

The clock starts at process launch and stops once the target checkpoint is written. It includes compilation, 71 scheduled validations and all checkpoint writes. Data preparation and verification took another 2,080 seconds and are excluded, as for every run. The machine was rented. `configs/upstream/` holds the upstream v1.1.0 release metadata and the records of its supplied reference run, which defines the stopping target. `resources/prepare_layout.py` installs them into `src/baselines/`.

<details>
<summary><strong>Launcher variables of this run</strong></summary>

`scripts/train.sh` reads these variables. When unset, the reference command runs. [`configs/execution.json`](configs/execution.json) records the resulting Python arguments.

| Variable | Value | Effect |
|:--|:--|:--|
| `DTYPE` | `fp16` | FP16 autocast with a dynamic loss scale |
| `FP16_ACCUM` | `1` | FP16 accumulation for training matrix products |
| `LIGER_FP16_MODE` | `bf16` | Loss head in BF16 |
| `EVAL_DTYPE` | `bf16` | Validation in BF16 |
| `MLP_BACKEND` | `fused_fp16acc` | Squared-ReLU fused into FP16-accumulating Triton GEMMs |
| `NORM_BACKEND` | `fused` | One-pass residual add and RMSNorm backward |
| `ATTN_SINK_ROWSUM` | `flash` | Sink gradient from the FlashAttention row sum |
| `SPLIT_COMPILE` | `1` | Decoder compiled apart from the loss head |
| `LIGER_CHUNK_MEM_CONST` | `8` | Fewer, larger loss-head chunks during training |
| `MUON_LR` | `1.6e-3` | Muon peak rate |
| `ADAMW_LR` | `1.2e-3` | AdamW peak rate |
| `TARGET_VAL_LOSS` | `3.0082439556717873` | Save `target_reached.pt` at the first scheduled validation at or below this loss |
| `STOP_ON_TARGET` | `1` | Stop after that checkpoint |

The run also set `TORCHINDUCTOR_COMPILE_THREADS=8` and `OMP_NUM_THREADS=4`. From `src/`, run the unit tests on CPU with `python -m unittest discover -s tests`. CUDA-only cases are skipped.

</details>

## Raw evidence and development records

The trainer wrote [metrics.jsonl](results/metrics.jsonl), the unconverted event log behind the validation curve and training windows. [result.json](results/result.json) follows the course result template. It records the target crossing, both timers, peak memory, correctness checks and limitations. The [data verification](results/data-verify.json) confirms all six SHA-256 digests and records 2,080 seconds of preparation.

The [RTX 3090 evaluation suite](results/evaluation-suite/EVAL_REPORT.md) produced the zero-shot scores. It first reran the [GPU unit tests](results/evaluation-suite/gpu-unit-tests.txt) and checked the uploaded checkpoint, then [reproduced the frozen CE](results/evaluation-suite/frozen-validation.json) exactly.

The [experiment ledger](LEDGER.md) lists every attempted run of the development repository that produced Fast16, including failed launches, profiling runs, numerical diagnostics and short pilots. The 3B training run is row 87 and the RTX 3090 evaluation suite is row 88. The [changelog](CHANGELOG.md) records the code changes behind each row.

- Commit identifiers, file paths and `runs/` directories in both files refer to the development repository. The published source snapshot is revision `71b8f19` ([source integrity](configs/source.json)).
- Each GPU UUID is replaced by a stable label such as `GPU #9`. The same physical GPU keeps the same label, so comparisons between runs on the same or different GPUs remain readable. Rented instance and offer IDs are removed.
- Development timings on Modal A10 and A10G GPUs are not RTX 3090 results. Rows record GPU-hours as `TBD` where they were not measured. The total compute across all attempts is therefore not summed.
- Short pilots isolate the two parts of the 3B recipe at short horizons. Row 81 compares FP16 execution with the BF16 control over 1,500 updates. Rows 84 and 86 vary the learning rates, up to a 4,000-update confirmation.

The development report produced five figures:

- [Validation CE against consumed tokens](results/plots/val-ce-vs-tokens.png), with the target, the data-mixture switch and the cooldown marked.
- [Validation CE against elapsed time](results/plots/val-ce-vs-time.png).
- [Training loss by candidate width](results/plots/train-loss-by-width.png).
- [Throughput and gradient stability](results/plots/throughput-and-stability.png).
- [Engineering progression](results/plots/track-c-progression.png).

The curves and the progression figure compare Fast16 with the supplied assignment run. That reference ran at 390 W and its time is a complete-run endpoint, not a saved first crossing, so it is not a matched Track C reference.

[Environment and command](configs/execution.json) · [Lineage](configs/lineage.json) · [Source integrity](configs/source.json) · [Setup and evaluation](../resources/)

[Download checkpoint](https://github.com/marildoC/Bumble-C/releases/download/models-v1.0/fast16-17750.pt) · [Load and verify](checkpoints/)
