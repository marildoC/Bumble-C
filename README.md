# Bumble-C

**Training MiniPLE with temporary multi-token prediction on one RTX 3090**

[Baseline](01-Baseline-MiniPLE/) · [Accelerated MTP](02-Accelerated-MTP/) · [Original MTP](03-Original-MTP/) · [All experiments](04-All-Experiments/) · [Checkpoints](https://github.com/marildoC/Bumble-C/releases/tag/models-v1.0) · [Reproduction guide](resources/)

Can a dense language model learn more per hour without adding inference heads? We tested twelve variants against a locally trained MiniPLE control. The best run under eight hours reached **3.016630 validation CE in 5 h 44 min 26 s**. The control finished at **3.009509 in 11 h 29 min 14 s**. Both use the same 146,496,016-parameter decoder at inference.

| Implementation | Training change | CE ↓ | Time | Tokens |
|:--|:--|--:|--:|--:|
| [MiniPLE baseline](01-Baseline-MiniPLE/) | Full-budget reproduction | **3.009509** | 11:29:14 | 2,999,910,400 |
| [Accelerated MTP](02-Accelerated-MTP/) | Mixed precision and a revised rate schedule | 3.016630 | **5:44:26** | 2,007,040,000 |
| [Original MTP](03-Original-MTP/) | Three early prediction horizons | 3.084107 | 5:46:48 | 1,515,520,000 |

![Late-stage validation cross-entropy against elapsed training hours](resources/learning.png)

The chart zooms in on the final part of learning. Dots are scheduled evaluations. The 72% schedule first passed the original MTP endpoint at update 10,500, after **4:50:04**. That is 56 minutes 43 seconds earlier than the original reached its endpoint. The [full traces](04-All-Experiments/) include early training and inherited steps.

## How the model learns

```mermaid
flowchart LR
    A["2,048 input tokens"] --> B["640-channel embeddings"]
    B --> C["18 causal blocks"]
    T["64-channel per-layer embeddings"] --> C
    C --> D["RMSNorm and tied projection"]
    D --> E["Next token"]
    D -. "early training" .-> F["Second and third tokens"]
```

The baseline alternates global and local attention with squared-ReLU feed-forward layers. A learned gate lets each block draw on a token-specific embedding. The multi-token objective uses the **same output distribution** to predict the next three tokens with initial relative weights of 4, 2 and 1. The third-token term vanishes by update 1,500 and the second by 3,000. Inference still predicts one next token.

- **Learning signal.** At 9,250 updates and identical token exposure, [original MTP](03-Original-MTP/) lowered CE by 0.009838 relative to the [matched single-token control](04-All-Experiments/08-Matched-Dense-Control-CE3.093945-5h58m/).
- **Execution.** Protected FP16 matrix operations, BF16 lexical and output operations, FP32 master parameters and a compiled decoder let the [12,000-update implementation](04-All-Experiments/03-Accelerated-MTP-12k-CE3.045745-5h32m/) finish 2,750 more updates in 14 minutes 38 seconds less than original MTP.
- **Schedule.** The [72% run](02-Accelerated-MTP/) doubled the peak NorMuon and AdamW rates, reduced them to 72% of those peaks after 6,000 updates and used a 2,750-update full-vocabulary cooldown. CE fell by 0.029115 compared with the earlier accelerator. Rates and duration changed together.

## All results

| Run | CE ↓ | Time | Updates | Tokens | HellaSwag | PIQA | ARC-E | ARC-C |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| [MiniPLE baseline](01-Baseline-MiniPLE/) | 3.009509 | 11:29:14 | 18,310 | 2,999,910,400 | 32.50 | 64.20 | 53.83 | 26.45 |
| [Accelerated MTP · 72%](02-Accelerated-MTP/) | 3.016630 | 5:44:26 | 12,250 | 2,007,040,000 | 32.58 | 64.47 | 52.95 | 25.51 |
| [Accelerated MTP · 12k](04-All-Experiments/03-Accelerated-MTP-12k-CE3.045745-5h32m/) | 3.045745 | 5:32:10 | 12,000 | 1,966,080,000 | 31.80 | 64.25 | 52.10 | 24.40 |
| [Complementary MTP](04-All-Experiments/04-Complementary-MTP-CE3.083027-5h54m/) | 3.083027 | 5:54:38 | 9,250 | 1,515,520,000 | 31.31 | 62.40 | 51.52 | 26.54 |
| [Original MTP](03-Original-MTP/) | 3.084107 | 5:46:48 | 9,250 | 1,515,520,000 | 31.41 | 63.22 | 52.44 | 25.34 |
| [Width 384 · exchange](04-All-Experiments/06-Width384-Context-Exchange-CE3.088946-7h13m/) | 3.088946 | 7:13:18 | 18,309 | 2,999,910,400 | 31.40 | 63.49 | 52.15 | 25.09 |
| [Width 384 · n-grams](04-All-Experiments/07-Width384-Ngram-CE3.090507-7h01m/) | 3.090507 | 7:01:42 | 18,309 | 2,999,910,400 | 31.53 | 63.66 | 52.44 | 25.85 |
| [Matched dense control](04-All-Experiments/08-Matched-Dense-Control-CE3.093945-5h58m/) | 3.093945 | 5:58:26 | 9,250 | 1,515,520,000 | 31.27 | 63.28 | 51.35 | 24.49 |
| [Short dense](04-All-Experiments/09-Short-Dense-CE3.101557-5h38m/) | 3.101557 | 5:38:31 | 8,750 | 1,433,600,000 | 30.75 | 63.11 | 50.88 | 25.26 |
| [Early full vocabulary](04-All-Experiments/10-Early-Full-Vocabulary-CE3.101658-5h50m/) | 3.101658 | 5:50:02 | 8,750 | 1,433,600,000 | 30.67 | 63.17 | 50.80 | 25.09 |
| [Middle stride 4](04-All-Experiments/11-Middle-Stride4-CE3.149637-7h28m/) | 3.149637 | 7:28:49 | 18,310 | 2,999,910,400 | 30.38 | 61.86 | 50.67 | 24.23 |
| [Multirate copy](04-All-Experiments/12-Multirate-Copy-CE3.223471-4h47m/) † | 3.223471 | 4:47:33 | 14,000 | 2,293,760,000 | 30.70 | 61.75 | 47.52 | 24.15 |
| [Conditional values](04-All-Experiments/13-Conditional-Values-CE3.306966-4h07m/) † | 3.306966 | 4:07:00 | 6,500 | 1,064,960,000 | 30.20 | 62.19 | 48.44 | 26.11 |

[Comparison CSV](04-All-Experiments/results.csv) · [Evaluation protocol](resources/) · [Overlap audit](resources/overlap_audit.json)

CE uses 262,144 fixed next-token targets and the full 32,768-token vocabulary. Lower is better. The four zero-shot columns are percentages across 15,428 questions. HellaSwag and ARC-Challenge use length-normalized accuracy. PIQA and ARC-Easy use raw accuracy. † marks early stops.

## Interpretation

The accelerator used **33.1% fewer tokens and 50.0% less recorded time** than the local baseline, ending 0.007121 CE higher. It led the baseline by 0.08 percentage points on HellaSwag and 0.27 on PIQA. ARC-Easy and ARC-Challenge were lower by 0.88 and 0.94 points respectively. These are single-run observations.

The supplied [MiniPLE reference](https://github.com/spindro/miniple-challenge) scored 3.008161 on a different training reconstruction. No run here reached that score or the 3.0000 research goal. The local baseline ran at a 300 W power limit and the accelerated run at 310 W. The fixed validation window has some known overlap with training data. See [measurement limits](resources/README.md#measurement-limits) before drawing conclusions about generalization or hardware speed.

## Run a checkpoint on CPU

Use Python 3.12 and an authenticated GitHub CLI with access to this repository. From the project root on Linux, create an environment and download one model.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy tokenizers==0.23.3 huggingface_hub
python resources/model_release.py fetch accelerated
python resources/model_release.py generate accelerated --prompt "The history of science" --tokens 16
```

The same commands accept `baseline` and `original`. The [three full checkpoints](https://github.com/marildoC/Bumble-C/releases/tag/models-v1.0) total 4.22 GB and include training state. Verify downloaded files before loading. See the [guide](resources/) for manual download, CUDA evaluation, training setup and limitations on exact replay.

## Repository integrity

```bash
python resources/verify.py
```

This offline check uses the Python standard library. It verifies source digests, frozen inputs, logged endpoints, branch durations, benchmark scores, release manifests and local documentation links. See [source credits and redistribution notes](NOTICE.md).
