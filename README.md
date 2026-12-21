# Bumble-C · Faster training for MiniPLE

Based on the [original MiniPLE challenge](https://github.com/spindro/miniple-challenge) · Track C · Single-GPU training speed

Joint work by [@marildoC](https://github.com/marildoC) · [@CiottoloMaggico](https://github.com/CiottoloMaggico) · [@AlessioCavedal](https://github.com/AlessioCavedal)

![Python 3.12](resources/badges/python.svg) ![PyTorch 2.8.0](resources/badges/pytorch.svg) ![NVIDIA CUDA 12.8](resources/badges/cuda.svg) ![Linux x86_64](resources/badges/linux.svg)

We studied how quickly a 146.5M-parameter MiniPLE decoder can reach the course target of **3.008244 validation cross-entropy (CE)** on a single **NVIDIA RTX 3090 (24 GB)**. We explored two complementary ideas: **Fast16** speeds up computation with FP16 tensor-core execution, fused Triton kernels, and doubled learning rates; **Temporary multi-token prediction (MTP)** improves sample efficiency via a transient 3-token training objective with zero inference overhead; and **Accelerated MTP** combines temporary MTP with Fast16's FP16 accumulation, its fused normalization kernel and adapted fused squared-ReLU kernels, plus the same doubled learning rates. Every final model deploys the exact same dense decoder and single next-token head.

[Report](REPORT.md) · [Proposal](PROPOSAL.md) · [Model checkpoints](https://github.com/marildoC/Bumble-C/releases/tag/models-v1.0) · [Reference runs](resources/reference-runs/) · [All 17 experiments](05-All-Experiments/) · [Results CSV](05-All-Experiments/results.csv) · [Reproduction guide](resources/)

## Headline results · Reference runs

All four reference runs train from scratch on the baseline's 18,310-update (3.00B-token) schedule at 350 W, with identical data order, seed, and evaluation, stopping at the first scheduled validation at or below **3.008244 CE**.

| Run | Target | Update | Val CE ↓ | Wall time | Tok/s (10k vocab) | HellaSwag | PIQA | ARC-E | ARC-C |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| [Fast16](04-Fast16/) | reached | 17,750 | 3.002137 | **7:17:06** | **117,675** | **33.64** | 63.98 | 53.87 | 25.34 |
| [Reference accelerated MTP](05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/) | reached | 17,500 | **3.002041** | 7:39:53 | 110,712 | 33.30 | **65.23** | 53.75 | **26.28** |
| [Reference original MTP](05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m/) | reached | 18,000 | 3.003684 | 10:33:21 | 83,004 | 33.11 | 64.91 | **54.04** | 25.26 |
| [Reference baseline](05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/) | missed | 18,310 | 3.009984 | 10:41:04 | 82,949 | 33.19 | 64.04 | 53.75 | 25.26 |

![Validation loss and training throughput against elapsed time for the four reference runs.](resources/reference-runs.png)

*Wall clocks include compilation, scheduled validations, and checkpoint writes. Fast16 ran on one rented RTX 3090; the other three ran sequentially on a second RTX 3090 from one prepared corpus ([suite records](resources/reference-runs/)).*

- **Target reached 3+ hours before the baseline's schedule ended:** **Fast16** (7h 17m) and **Accelerated MTP** (7h 40m) reached the target; the baseline ran its full 10h 41m and ended 0.001740 CE short, so it has no time to target. Fast16 ran on a different RTX 3090, so its time has no matched baseline.
- **Better loss per update from MTP (with NorMuon):** At identical throughput on the same GPU, **Original MTP** leads the baseline at every validation from update 3,000 onward (−0.0109 CE at update 18,000) and reaches the target where the baseline misses it. It also uses NorMuon instead of Muon; in our exploratory runs NorMuon alone was worth about −0.004 CE at update 6,000, and the short-horizon pair with NorMuon on both sides isolates MTP (−0.0098 CE).
- **Lowest loss, by a margin within noise:** **Accelerated MTP** reaches our lowest validation CE (**3.002041** at update 17,500, 810 updates early), 0.0001 below Fast16. It matches or beats the reference baseline on all four zero-shot tasks, but every zero-shot difference is within about one standard error.

## Which results count for Track C

- **Track C results: the four reference runs.** Each trains from scratch within the 3B-token cap on the baseline's schedule. Each stops at the first scheduled validation at or below **3.0082439556717873** and saves that checkpoint. All use cold compiler caches, a 350 W limit and the frozen evaluator. The reference baseline and both MTP runs share one physical GPU, so their times are matched comparisons. Fast16 ran on a different RTX 3090. Its time to target is reported, but it has no matched reference under the course timing rules ([proposal](PROPOSAL.md), [suite ledger](resources/reference-runs/LEDGER.md)).
- **Exploratory runs: everything else.** These are the reproduced 300 W baseline, the principal short-schedule runs in [02](02-Accelerated-MTP/) and [03](03-Original-MTP/), and the other variants in [05-All-Experiments](05-All-Experiments/), twelve runs in total. They were development studies. They used code with the earlier course target (3.0081611946225166), power limits of 300–310 W, mostly schedules shortened to a time budget of about six hours (the reproduced baseline, the width-384 and the stride-4 runs used the full token budget) and, in several cases, branches from shared parent checkpoints. None saved a first-crossing checkpoint under the current rule, and none reached 3.008244. The closest was the reproduced baseline at 3.009509. **They are not Track C results.** They document how the final recipes were chosen ([original MTP ledger](03-Original-MTP/LEDGER.md), [accelerated MTP ledger](02-Accelerated-MTP/LEDGER.md), [Fast16 ledger](04-Fast16/LEDGER.md)).

Each model has a demonstration with its hypothesis, a reproducible evaluation, fixed-prompt samples, and a failure case: [baseline](01-Baseline-MiniPLE/DEMONSTRATION.md) · [accelerated MTP](02-Accelerated-MTP/DEMONSTRATION.md) · [original MTP](03-Original-MTP/DEMONSTRATION.md) · [Fast16](04-Fast16/DEMONSTRATION.md).

## What we built

### 1. Fast16 · FP16 execution & doubled learning rates

[Fast16](04-Fast16/) keeps the MiniPLE architecture, data order, and 18,310-update schedule unchanged, accelerating execution and optimization:

- **FP16 tensor-core math:** Large matrix products run in FP16 with [FP16 accumulation](04-Fast16/src/fp16_accum.py) (twice the RTX 3090's peak tensor-core rate with FP32 accumulation) and dynamic loss scaling, while the vocabulary head and validation stay in BF16 and master weights stay in FP32.
- **Custom Triton kernels & split compilation:** Fused [squared-ReLU MLP](04-Fast16/src/fp16_mlp.py) and backward [residual-add + RMSNorm](04-Fast16/src/fused_norm.py) kernels cut memory traffic; [compiling the decoder separately](04-Fast16/src/split_compile.py) from the loss head avoids recompilation across candidate-vocabulary stages.
- **2× peak learning rates:** Muon (`0.0016`) and AdamW (`0.0012`) peaks are doubled. Together with the execution changes, Fast16 passes the target at update 17,750 in **7:17:06**, at a median **117.7k tokens/s** with 10,240 candidates.

### 2. Temporary MTP · one distribution, three targets

[Original MTP](03-Original-MTP/) changes the early training objective and replaces Muon with NorMuon for the hidden matrices. At each position $t$, one shared softmax distribution $p_t$ scores the next three tokens with initial weights $4:2:1$:

$$
\mathcal{L}_t = -\frac{4\log p_t(x_{t+1}) + 2\log p_t(x_{t+2}) + \log p_t(x_{t+3})}{7}
$$

Because all three terms share a single denominator, [the implementation](03-Original-MTP/src/future_supervision.py) requires only one vocabulary projection and masks unavailable labels at boundaries. The $t+3$ weight decays linearly to zero by update 1,500 and $t+2$ by update 3,000; all later updates and inference use standard next-token prediction.

![Original MTP trails early while auxiliary targets are active, then beats the matched control at every validation from update 3,000 onward.](resources/paired-ce.png)

*Paired comparison on a 9,250-update control schedule (1.52B tokens): MTP beats the single-token control at all 26 validations from update 3,000 onward (3.0841 vs. 3.0939 CE), and repeats the advantage on the full reference schedule.*

### 3. Accelerated MTP · combining target and execution

[Accelerated MTP](02-Accelerated-MTP/) combines temporary MTP and NorMuon with FP16 matrix execution (FP16 accumulation, Fast16's fused normalization and fused squared-ReLU epilogues adapted from Fast16's M1 kernel), [range-scaled squared-ReLU](02-Accelerated-MTP/src/range_mlp.py), BF16 embeddings/vocabulary projection, and doubled peak learning rates.

- **Full reference schedule (350 W):** [Reference accelerated MTP](05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/) trains with 1.31–1.33× the baseline's throughput on the same GPU and hits our lowest CE, **3.002041 CE in 7:39:53**.
- **6-hour budget schedule (310 W):** Before the reference runs, we tuned a shortened 12,250-update schedule with a 72% mid-training rate drop and square-root cooldown, reaching **3.016630 CE in 5:44:26** using 33% fewer tokens than the baseline ([principal run](02-Accelerated-MTP/)).

## Beyond the reference runs

The runs in this section are **exploratory, not Track C results** ([why](#which-results-count-for-track-c)). We recorded **17 runs** in total (4 reference runs, 1 reproduced 300 W baseline control, and 12 ablations/architectural variants, two of them stopped early). Among the exploratory runs under eight hours, the lowest CE came from runs that kept the full 640-channel dense decoder:

- **Narrower middle blocks (`width 384`):** Trained all 3.00B tokens in 7h 02m, yet finished at 3.0905 CE—worse than Original MTP with half the tokens ([exchange](05-All-Experiments/07-Width384-Context-Exchange-CE3.088946-7h13m/), [n-grams](05-All-Experiments/08-Width384-Ngram-CE3.090507-7h01m/)).
- **Sparse token sharing (`stride 4`):** Cut wall time by 34.9% at equal tokens, but even with a dense final phase left a +0.140 CE gap ([stride 4](05-All-Experiments/12-Middle-Stride4-CE3.149637-7h28m/)).
- **Earlier full-vocabulary scoring:** Switching from sampled to exact scoring 3,000 updates earlier added 11m 31s with virtually identical CE ([early full vocab](05-All-Experiments/11-Early-Full-Vocabulary-CE3.101658-5h50m/)).

<details>
<summary><strong>Track C accounting for the four reference runs</strong></summary>

| Run | Parameters (total = trainable = active = deployed) | Consumed tokens | Primary timer (launch → saved checkpoint) | Secondary timer (training start → same checkpoint) | Peak VRAM alloc / reserved |
|:--|--:|--:|--:|--:|--:|
| Fast16 | 146,496,016 | 2,908,160,000 | 7:17:06 | 7:17:01 | 19.73 / 20.29 GiB |
| Reference accelerated MTP | 146,496,016 | 2,867,200,000 | 7:39:53 | 7:39:48 | 19.71 / 19.75 GiB |
| Reference original MTP | 146,496,016 | 2,949,120,000 | 10:33:21 | 10:33:15 | 19.25 / 20.41 GiB |
| Reference baseline (endpoint) | 146,496,016 | 2,999,910,400 | 10:41:04 | 10:40:58 | 19.24 / 20.15 GiB |

MTP adds no parameters. Its 489,707,143 second-token and 244,361,269 third-token targets are extra supervision on the same positions and are not counted as tokens. All results come from **one seed (1337)** and are **development-set results** on the public validation set; no instructor-held-out test set was available. Each run's `results/result.json` follows the course template.

</details>

See the full 17-run comparison table and pairwise takeaways in [05-All-Experiments/](05-All-Experiments/) or download [results.csv](05-All-Experiments/results.csv).

## Repository map & quick start

| Folder | Contents |
|:--|:--|
| [01-Baseline-MiniPLE/](01-Baseline-MiniPLE/) | Unchanged MiniPLE baseline reproduced at 300 W (exploratory local control for short-budget studies; 3.0095 CE, 11h 29m) |
| [02-Accelerated-MTP/](02-Accelerated-MTP/) | Accelerated MTP principal implementation & exploratory 6h-budget 72% run (3.0166 CE, 5h 44m), [ledger](02-Accelerated-MTP/LEDGER.md) |
| [03-Original-MTP/](03-Original-MTP/) | Temporary MTP principal implementation & exploratory 9,250-update run (3.0841 CE, 5h 47m), [ledger](03-Original-MTP/LEDGER.md) |
| [04-Fast16/](04-Fast16/) | Fast16 reference implementation & 350 W run (**3.0021 CE, 7h 17m**), plus [LEDGER.md](04-Fast16/LEDGER.md) and [CHANGELOG.md](04-Fast16/CHANGELOG.md) |
| [05-All-Experiments/](05-All-Experiments/) | Master index of all 17 runs, including the other three 350 W reference runs (`15`–`17`, with best CE **3.0020**) |
| [REPORT.md](REPORT.md) | Research report in the course template: question, method, reproduction, results, interpretation, cost and limitations, artifact index |
| [PROPOSAL.md](PROPOSAL.md) | Experiment proposal in the course template, with the reference-run ledger |
| [resources/](resources/) & [tests/](tests/) | [Reproduction guide](resources/) with [exact commands for data, training, evaluation and inference](resources/README.md#reproduce-the-reference-runs), [reference-run records](resources/reference-runs/), verification/plotting scripts, and [unit tests](tests/) |

Each run directory follows the same structure: `src/` (code), `configs/` (architecture, schedule, lineage), and `results/` (validation curves, training logs, zero-shot benchmarks).

### Reproduce

The [reproduction guide](resources/README.md#reproduce-the-reference-runs) gives the exact commands to download and check the course data, build the environment, train each reference run, evaluate it and generate text.

### Verify and test

```bash
python resources/verify.py                      # Offline integrity check (stdlib only)
python -m unittest discover -s tests -v         # Core & MTP unit tests (Python 3.12, PyTorch 2.8, NumPy)
```

Fast16's own unit tests run from `04-Fast16/src` via `python -m unittest discover -s tests`.

### Checkpoints and CPU inference

<details>
<summary><strong>Download one of the 4 reference-run checkpoints and generate text on CPU</strong></summary>

The [models-v1.0 release](https://github.com/marildoC/Bumble-C/releases/tag/models-v1.0) hosts the four reference runs as full training states (~1.4 GB each): `fast16`, `reference-accelerated`, `reference-original`, and `reference-baseline`.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy tokenizers==0.23.3 huggingface_hub
python resources/model_release.py fetch reference-accelerated
python resources/model_release.py generate reference-accelerated --prompt "The history of science" --tokens 16
```

`model_release.py` verifies file size and SHA-256 before loading.

</details>

For full CUDA evaluation, dataset reconstruction, branch dependencies, and measurement caveats (single-seed runs, 3.43% validation overlap, power limits), see the [reproduction guide](resources/README.md#measurement-limits) and [source credits](NOTICE.md).
