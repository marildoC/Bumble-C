# Bumble-C · Faster training for MiniPLE

Based on the [original MiniPLE challenge](https://github.com/spindro/miniple-challenge) · Track C · Single-GPU training speed

Joint work by [@marildoC](https://github.com/marildoC) --  [@CiottoloMaggico](https://github.com/CiottoloMaggico) -- [@AlessioCavedal](https://github.com/AlessioCavedal).

![Python 3.12](resources/badges/python.svg) ![PyTorch 2.8.0](resources/badges/pytorch.svg) ![NVIDIA CUDA 12.8](resources/badges/cuda.svg) ![Linux x86_64](resources/badges/linux.svg)

We studied how quickly a 146.5M-parameter MiniPLE decoder can reach the course target of **3.008244 validation cross-entropy (CE)** on one **NVIDIA RTX 3090 (24 GB)**. We followed two approaches. **Fast16** changes the numerical execution and the learning rates. **Temporary multi-token prediction (MTP)** changes the early training target. **Accelerated MTP** combines that target with FP16 execution and doubled learning rates. At inference, every model uses the same dense decoder and one next-token head.

Our four **reference runs** train each recipe from scratch on the baseline's 18,310-update schedule at 350 W. Each stops at the first scheduled validation at or below the target. Fast16 reached the target in the shortest time, at **3.002137 CE in 7 h 17 min**. Accelerated MTP reached our lowest loss, **3.002041 CE, in 7 h 40 min**. Original MTP reached the target in 10 h 33 min. The baseline used its full schedule, 10 h 41 min, and ended 0.001740 above the target.

[Model checkpoints](https://github.com/marildoC/Bumble-C/releases/tag/models-v1.0) · [Reference runs](resources/reference-runs/) · [Experiment index](05-All-Experiments/) · [Results CSV](05-All-Experiments/results.csv) · [Reproduction guide](resources/)

## Reference runs

| Run | Target | Update | CE ↓ | Time | Tokens/s at 10,240 candidates | HellaSwag | PIQA | ARC-E | ARC-C |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| [Fast16](04-Fast16/) | reached | 17,750 | 3.002137 | **7:17:06** | **117,675** | **33.64** | 63.98 | 53.87 | 25.34 |
| [Reference accelerated MTP](05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/) | reached | 17,500 | **3.002041** | 7:39:53 | 110,712 | 33.30 | **65.23** | 53.75 | **26.28** |
| [Reference original MTP](05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m/) | reached | 18,000 | 3.003684 | 10:33:21 | 83,004 | 33.11 | 64.91 | **54.04** | 25.26 |
| [Reference baseline](05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/) | not reached | 18,310 | 3.009984 | 10:41:04 | 82,949 | 33.19 | 64.04 | 53.75 | 25.26 |

![Validation loss and training throughput against elapsed time for the four reference runs. Fast16 and accelerated MTP cross the target after about seven and a half hours, original MTP after ten and a half. The baseline ends just above it.](resources/reference-runs.png)

*The top panel focuses on late-stage validation. The dashed line marks the target. The bottom panel shows individual training windows without smoothing. Each clock runs from process launch to the saved target or endpoint checkpoint, and includes compilation, validation and checkpoint writes.*

All four runs share the schedule, data order, stopping rule, seed, power limit and evaluation. Fast16 ran first, on its own rented RTX 3090. The other three later ran one after another on a second RTX 3090, from one prepared corpus. Each of these three applies a [small patch](05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/configs/matched-schedule.patch) to its published snapshot. The patch adds the stopping rule and replaces each MTP recipe's shortened schedule with the reference one. The decoder, numerical execution and peak rates of each recipe are unchanged.

- **The training target alone.** Original MTP and the baseline ran at the same throughput on the same GPU. From update 3,000 onward, MTP led at every scheduled validation, by 0.010905 CE at update 18,000. It reached the target, and the baseline missed it.
- **Target plus execution.** Accelerated MTP adds FP16 execution and doubled peak rates. It trained 1.33 times faster than the baseline on the same GPU and reached the target 2 h 53 min before original MTP. At update 17,500 it was 0.024569 CE below the baseline.
- **Two fast recipes.** Accelerated MTP and Fast16 share the peak rates. At update 17,500 accelerated MTP scored 3.002041 and Fast16 3.008384, just above the target. Fast16 needed one more validation and still finished 22 min 47 s earlier, on a different GPU.

Both MTP recipes scored higher than the reference baseline on PIQA. Accelerated MTP scored at least as high on all four zero-shot tasks. Each configuration ran with one seed, so the zero-shot differences are within one or two standard errors. The [reference-run records](resources/reference-runs/) describe the procedure and its gates.

## From MiniPLE to faster training

### 1. MiniPLE baseline

[Our baseline](01-Baseline-MiniPLE/) starts from random initialization. It processes 2,048-token sequences through 18 Transformer blocks with a hidden width of 640. Six blocks attend to the full causal context and twelve use a 256-token window. A gated **per-layer embedding** gives each block a fresh representation of the input token. The decoder shares its input embedding matrix with the output projection.

The [upstream reference](https://github.com/spindro/miniple-challenge/tree/v1.0.2) reported **3.008161 CE**. We reconstructed the training corpus and ran the unchanged model for 18,310 updates on 2,999,910,400 tokens. At 300 W it reached **3.009509 CE in 11:29:14**. This reproduction is the control for the shorter studies below, because all variants trained on the same reconstructed corpus. The [reference baseline](05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/) repeats the recipe at 350 W. It ended at 3.009984 in 10:41:04, 0.000475 above the reproduction.

### 2. Fast16 · FP16 execution and doubled learning rates

[Fast16](04-Fast16/) keeps the baseline's architecture, data order and 18,310-update schedule. It changes how each update is computed. Large matrix products run in FP16 with [FP16 accumulation](04-Fast16/src/fp16_accum.py), which has twice the peak tensor-core rate of FP32 accumulation on the RTX 3090. A dynamic loss scale protects the gradients. The vocabulary projection and validation stay in BF16, and master parameters stay in FP32. Custom Triton kernels [fuse the squared-ReLU](04-Fast16/src/fp16_mlp.py) into the MLP matrix products. A second kernel fuses the residual addition and the RMS normalization that follows it in the backward pass. Compiling the decoder separately from the loss head avoids recompilation when the candidate width changes.

Median throughput with 10,240 candidates rose from **76,970 tokens/s** for the reproduced baseline at 300 W to **117,675 tokens/s** at 350 W. With the full vocabulary it rose from 68,454 to 101,134 tokens/s. Both peak learning rates were doubled, to 0.0016 for Muon and 0.0012 for AdamW. At the same update, Fast16 trails the reproduced baseline at most validations between updates 8,000 and 13,500, and leads at every validation from update 13,750 onward.

Training stopped at the first scheduled validation below 3.008244, the reference loss of upstream release v1.1.0. At update 17,750, 560 updates before the scheduled end, it scored **3.002137**. This schedule and stopping rule define the reference runs.

### 3. Original MTP · one distribution, three targets

[Original MTP](03-Original-MTP/) changes the training target. For a prefix ending at position $t$, we score the next three tokens under one distribution $p_t$. The next token starts with four times the weight of the third. When all three labels are available, the initial loss at that position is

$$
\mathcal{L}_t = -\frac{4\log p_t(x_{t+1}) + 2\log p_t(x_{t+2}) + \log p_t(x_{t+3})}{7}.
$$

Because the three terms share a softmax denominator, the [implementation](03-Original-MTP/src/future_supervision.py) needs only one vocabulary projection. It adjusts the next-token loss using the output rows for the target tokens. At sequence and document boundaries it masks unavailable labels and renormalizes the remaining weights.

The third-token weight falls linearly to zero at update 1,500. The second-token weight then falls to zero at update 3,000. All later updates train exclusively on the next token.

We first tested the objective on a short schedule of 9,250 updates against a single-token control with the same data, horizon and cooldown.

![Original MTP initially trails the matched control. At update 3,000 the gap turns negative and stays negative through update 9,250.](resources/paired-ce.png)

*Each point compares the two runs at the same update. Negative values favor MTP. Both panels include update 3,000, with an expanded vertical scale on the right.*

At update 750, MTP’s next-token CE was 0.340 higher than that of the [matched single-token control](05-All-Experiments/09-Matched-Dense-Control-CE3.093945-5h58m/). From update 3,000 onward, MTP led at all **26 scheduled validations**. Both runs saw 1,515,520,000 tokens. Original MTP finished at **3.084107**, versus **3.093945** for the control. The [reference run](05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m/) repeats this pattern over the full schedule and reaches the target at update 18,000.

### 4. Accelerated MTP · precision and learning rate

[Accelerated MTP](02-Accelerated-MTP/) keeps the early training objective and changes how much work fits into the time budget. The compiled decoder runs large matrix products in FP16, [scales the squared-ReLU computation](02-Accelerated-MTP/src/range_mlp.py) to control activation range, and retains BF16 for the per-layer embeddings and vocabulary projection. Master parameters stay in FP32. Both peak learning rates are doubled, as in Fast16.

Between updates 3,001 and 6,000, median throughput rose from **78,263 tokens/s** for original MTP to **105,264 tokens/s** for accelerated MTP at 310 W. We compared 300 steady training windows per run. Both models used 10,240 vocabulary candidates in those windows.

Before the reference runs, we tuned the recipe for a time budget of about six hours. The [first accelerated run](05-All-Experiments/04-Accelerated-MTP-12k-CE3.045745-5h32m/) reached **3.045745 CE** in 12,000 updates. The principal run then used the following [schedule](02-Accelerated-MTP/src/cooldown.py).

| Updates | NorMuon | AdamW | Training objective |
|---|---:|---:|---|
| 1–6,000 | Peak 0.001600 | Peak 0.001200 | 10,240 candidates, with temporary MTP through update 3,000 |
| 6,001–9,500 | 0.001152 | 0.000864 | Sampled next-token loss, optimizer state retained |
| 9,501–12,250 | Decay to zero | Decay to zero | Full next-token loss over all 32,768 tokens |

At update 6,001, both rates dropped to **72% of their doubled peaks**. At update 9,250, the [recorded time budget](02-Accelerated-MTP/configs/cooldown.json) allowed 250 additional sampled updates before the 2,750-update cooldown. During cooldown, the rates fall in proportion to $1-\sqrt{u}$, where $u$ is the fraction of cooldown completed. This run reached **3.016630 CE in 5:44:26**, the shortest of the principal runs, with half the reproduced baseline's elapsed time and 33.1% fewer training tokens.

![Recorded validation loss and training throughput against elapsed time for the reproduced baseline, original MTP, accelerated MTP and Fast16, each on its own schedule.](resources/learning.png)

*The four principal runs on their own schedules. The top panel focuses on late-stage validation. The bottom panel shows individual training windows without smoothing. Ten windows below 60,000 tokens/s fall outside the plotted range. All four clocks include startup, validation, checkpoint writes and any shared training before a branch.*

At update **10,500** (4:50:04), the [accelerated run](02-Accelerated-MTP/results/validation.csv) scored **3.070966 CE**. This was its first scheduled validation below the original MTP endpoint of 3.084107, **56 minutes 43 seconds earlier** than the [original run](03-Original-MTP/results/validation.csv) reached that score. On the full schedule, the [reference run](05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/) keeps the doubled peaks without the 72% stage and reaches the target at update 17,500.

## Working with the repository

The four root folders hold the principal implementations: the [baseline](01-Baseline-MiniPLE/), [accelerated MTP](02-Accelerated-MTP/), [original MTP](03-Original-MTP/) and [Fast16](04-Fast16/). The [experiment index](05-All-Experiments/) covers all 17 recorded runs, including the three reference runs trained from patched snapshots. Fast16 also keeps its [experiment ledger](04-Fast16/LEDGER.md) and [changelog](04-Fast16/CHANGELOG.md). Each completed run follows the same layout.

- `src/` contains the decoder, trainer, optimizer and evaluation scripts.
- `configs/` records the architecture, schedule, environment and parent checkpoints.
- `results/` contains validation curves, training windows and benchmark scores.

### Correctness tests

The [test suite](tests/) checks MiniPLE and both MTP implementations against small reference calculations. It also checks the cooldown schedule, checkpoint recovery and model selection. Run it from the repository root with Python 3.12, PyTorch 2.8 and NumPy.

```bash
python -m unittest discover -s tests -v
```

The CPU checks run offline with synthetic inputs. CUDA checks run when supported. See [test setup and coverage](tests/README.md) for details. Fast16 keeps its own CPU tests in [`04-Fast16/src/tests`](04-Fast16/src/tests/). Run them from `04-Fast16/src` with `python -m unittest discover -s tests`.

### Checkpoints and results

<details>
<summary><strong>Download a checkpoint and run CPU inference</strong></summary>

The [model release](https://github.com/marildoC/Bumble-C/releases/tag/models-v1.0) contains seven full training states, about 1.4 GB each. Choose a reference run with `fast16`, `reference-accelerated`, `reference-original` or `reference-baseline`, or a principal run on its own schedule with `baseline`, `accelerated` or `original`. The following example uses Python 3.12 on Linux and a GitHub CLI session with read access.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy tokenizers==0.23.3 huggingface_hub
python resources/model_release.py fetch reference-accelerated
python resources/model_release.py generate reference-accelerated --prompt "The history of science" --tokens 16
```

The helper checks the file size and SHA-256 digest before loading. See the [reproduction guide](resources/) for manual downloads and CUDA evaluation.

</details>

<details>
<summary><strong>Verify the results, rebuild the figures or inspect a training recipe</strong></summary>

From the repository root, run the offline integrity check with Python 3.12. Rebuilding the three figures also requires Matplotlib.

```bash
python resources/verify.py
python -m pip install matplotlib
python resources/figures.py --overview-only
```

[Training setup](resources/README.md#preparing-a-new-baseline) · [Dataset revisions](resources/corpus.json) · [Branch dependencies](resources/README.md#branches-and-training-constraints) · [Source credits](NOTICE.md)

The released weights cover the four reference runs and the endpoints of the three other principal runs. Exact continuation of a historical branch also requires its intermediate parent state. The [accelerated model’s lineage](02-Accelerated-MTP/configs/lineage.json) records the handoffs at updates 4,250 and 6,000.

</details>

## All experiments

Beyond the reference runs, twelve variants tested where the training budget goes. The models with the lowest CE under eight hours kept the full-width decoder. Three comparisons help explain why.

- **Narrower middle blocks.** The [384-channel decoder](05-All-Experiments/08-Width384-Ngram-CE3.090507-7h01m/) processed the full token budget in 7:01:42. Original MTP achieved lower CE with roughly half as many tokens. Exchanging information with the bypassed channels recovered 0.001562 CE, but all four benchmark scores fell.
- **Sharing computation across tokens.** [Stride-four training](05-All-Experiments/12-Middle-Stride4-CE3.149637-7h28m/) reduced elapsed time by 34.9% at equal exposure. Restoring dense computation for the final phase left a 0.140128 CE gap to the baseline.
- **Earlier full-vocabulary scoring.** Moving exact scoring 3,000 updates earlier cost an extra 11 minutes 31 seconds at the same 8,750-update horizon. CE increased by only 0.000101.

On the zero-shot tasks, Fast16 has the best HellaSwag score of all runs, reference accelerated MTP the best PIQA and reference original MTP the best ARC-Easy. The principal accelerated MTP run scored slightly higher than the reproduced baseline on HellaSwag and PIQA, and lower on both ARC tasks. We report one run per configuration. The reproduced baseline used a 300 W power limit and the shorter MTP runs 310 W. All four reference runs used 350 W on rented RTX 3090s. The fixed validation window has 3.43% known exact overlap with training data. No run reached the 3.0000 CE goal. Reference accelerated MTP came closest, at 0.002041 above it. See [measurement limits](resources/README.md#measurement-limits) for context.

**Metrics.** We measure next-token CE on 262,144 fixed targets using the full vocabulary. Lower CE is better. Times are hours, minutes and seconds. Higher scores are better on the four zero-shot tasks, reported as percentages across 15,428 questions. HellaSwag and ARC-Challenge use length-normalized accuracy. PIQA and ARC-Easy use raw accuracy. Bold marks the best value in each score column. § marks the reference runs. ‡ marks a stop at the target loss. † marks early stops. The two width-384 runs include one failed batch in processed tokens.

| Model | CE ↓ | Time | Updates | Tokens | HellaSwag | PIQA | ARC-E | ARC-C |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| [MiniPLE baseline](01-Baseline-MiniPLE/) | 3.009509 | 11:29:14 | 18,310 | 2,999,910,400 | 32.50 | 64.20 | 53.83 | 26.45 |
| [Reference accelerated MTP](05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/) § ‡ | **3.002041** | 7:39:53 | 17,500 | 2,867,200,000 | 33.30 | **65.23** | 53.75 | 26.28 |
| [Fast16](04-Fast16/) § ‡ | 3.002137 | 7:17:06 | 17,750 | 2,908,160,000 | **33.64** | 63.98 | 53.87 | 25.34 |
| [Reference original MTP](05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m/) § ‡ | 3.003684 | 10:33:21 | 18,000 | 2,949,120,000 | 33.11 | 64.91 | **54.04** | 25.26 |
| [Reference baseline](05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/) § | 3.009984 | 10:41:04 | 18,310 | 2,999,910,400 | 33.19 | 64.04 | 53.75 | 25.26 |
| [Accelerated MTP · 72%](02-Accelerated-MTP/) | 3.016630 | 5:44:26 | 12,250 | 2,007,040,000 | 32.58 | 64.47 | 52.95 | 25.51 |
| [Accelerated MTP · 12k](05-All-Experiments/04-Accelerated-MTP-12k-CE3.045745-5h32m/) | 3.045745 | 5:32:10 | 12,000 | 1,966,080,000 | 31.80 | 64.25 | 52.10 | 24.40 |
| [Complementary MTP](05-All-Experiments/05-Complementary-MTP-CE3.083027-5h54m/) | 3.083027 | 5:54:38 | 9,250 | 1,515,520,000 | 31.31 | 62.40 | 51.52 | **26.54** |
| [Original MTP](03-Original-MTP/) | 3.084107 | 5:46:48 | 9,250 | 1,515,520,000 | 31.41 | 63.22 | 52.44 | 25.34 |
| [Width 384 · exchange](05-All-Experiments/07-Width384-Context-Exchange-CE3.088946-7h13m/) | 3.088946 | 7:13:18 | 18,309 | 2,999,910,400 | 31.40 | 63.49 | 52.15 | 25.09 |
| [Width 384 · n-grams](05-All-Experiments/08-Width384-Ngram-CE3.090507-7h01m/) | 3.090507 | 7:01:42 | 18,309 | 2,999,910,400 | 31.53 | 63.66 | 52.44 | 25.85 |
| [Matched control](05-All-Experiments/09-Matched-Dense-Control-CE3.093945-5h58m/) | 3.093945 | 5:58:26 | 9,250 | 1,515,520,000 | 31.27 | 63.28 | 51.35 | 24.49 |
| [Short dense](05-All-Experiments/10-Short-Dense-CE3.101557-5h38m/) | 3.101557 | 5:38:31 | 8,750 | 1,433,600,000 | 30.75 | 63.11 | 50.88 | 25.26 |
| [Early full vocabulary](05-All-Experiments/11-Early-Full-Vocabulary-CE3.101658-5h50m/) | 3.101658 | 5:50:02 | 8,750 | 1,433,600,000 | 30.67 | 63.17 | 50.80 | 25.09 |
| [Middle stride 4](05-All-Experiments/12-Middle-Stride4-CE3.149637-7h28m/) | 3.149637 | 7:28:49 | 18,310 | 2,999,910,400 | 30.38 | 61.86 | 50.67 | 24.23 |
| [Multirate copy](05-All-Experiments/13-Multirate-Copy-CE3.223471-4h47m/) † | 3.223471 | 4:47:33 | 14,000 | 2,293,760,000 | 30.70 | 61.75 | 47.52 | 24.15 |
| [Conditional values](05-All-Experiments/14-Conditional-Values-CE3.306966-4h07m/) † | 3.306966 | 4:07:00 | 6,500 | 1,064,960,000 | 30.20 | 62.19 | 48.44 | 26.11 |
