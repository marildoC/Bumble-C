# Bumble-C · Faster training for MiniPLE

Based on the [original MiniPLE challenge](https://github.com/spindro/miniple-challenge) · Track C · Single-GPU training speed

Joint work by [@marildoC](https://github.com/marildoC) --  [@CiottoloMaggico](https://github.com/CiottoloMaggico) -- [@AlessioCavedal](https://github.com/AlessioCavedal).

![Python 3.12](resources/badges/python.svg) ![PyTorch 2.8.0](resources/badges/pytorch.svg) ![NVIDIA CUDA 12.8](resources/badges/cuda.svg) ![Linux x86_64](resources/badges/linux.svg)

We studied how quickly a 146.5M-parameter MiniPLE decoder can reach a given validation loss on one **NVIDIA RTX 3090 (24 GB)**. We followed two approaches. **Fast16** changes the numerical execution and the learning rates. **Temporary multi-token prediction (MTP)** changes the early training target. At inference, the baseline and all three principal models use the same dense decoder and one next-token head.

Our lowest loss came from Fast16, which reached **3.002137 validation cross-entropy (CE) in 7 h 17 min**. Our reproduction of the baseline reached **3.009509 in 11 h 29 min**. Fast16 used 36.6% less elapsed time and 3.1% fewer training tokens, and finished 0.007372 CE lower. Our fastest run, accelerated MTP, reached **3.016630 in 5 h 44 min**. It used half the baseline's elapsed time and 33.1% fewer training tokens, with a final gap of 0.007121 CE.

[Model checkpoints](https://github.com/marildoC/Bumble-C/releases/tag/models-v1.0) · [Experiment index](05-All-Experiments/) · [Results CSV](05-All-Experiments/results.csv) · [Reproduction guide](resources/)

## From MiniPLE to faster training

### 1. MiniPLE baseline

[Our baseline](01-Baseline-MiniPLE/) starts from random initialization. It processes 2,048-token sequences through 18 Transformer blocks with a hidden width of 640. Six blocks attend to the full causal context and twelve use a 256-token window. A gated **per-layer embedding** gives each block a fresh representation of the input token. The decoder shares its input embedding matrix with the output projection.

The [upstream reference](https://github.com/spindro/miniple-challenge/tree/v1.0.2) reported **3.008161 CE**. We reconstructed the training corpus and ran the unchanged model for 18,310 updates on 2,999,910,400 tokens. It reached **3.009509 CE**. We use this run as the baseline because all thirteen variants trained on the same reconstructed corpus.

### 2. Fast16 · FP16 execution and doubled learning rates

[Fast16](04-Fast16/) keeps the baseline's architecture, data order and 18,310-update schedule. It changes how each update is computed. Large matrix products run in FP16 with [FP16 accumulation](04-Fast16/src/fp16_accum.py), which has twice the peak tensor-core rate of FP32 accumulation on the RTX 3090. A dynamic loss scale protects the gradients. The vocabulary projection and validation stay in BF16, and master parameters stay in FP32. Custom Triton kernels [fuse the squared-ReLU](04-Fast16/src/fp16_mlp.py) into the MLP matrix products. A second kernel fuses the residual addition and the RMS normalization that follows it in the backward pass. Compiling the decoder separately from the loss head avoids recompilation when the candidate width changes.

Median throughput with 10,240 candidates rose from **76,970 tokens/s** for the baseline to **117,675 tokens/s**. With the full vocabulary it rose from 68,454 to 101,134 tokens/s. The baseline ran at 300 W and Fast16 at 350 W. Both peak learning rates were doubled, to 0.0016 for Muon and 0.0012 for AdamW. At the same update, Fast16 trails the baseline at most validations between updates 8,000 and 13,500, and leads at every validation from update 13,750 onward.

Training stopped at the first scheduled validation below 3.008244, the reference loss of upstream release v1.1.0. At update 17,750, 560 updates before the scheduled end, it scored **3.002137**. That is 0.017764 lower than the baseline at the same update.

### 3. Original MTP · one distribution, three targets

[Original MTP](03-Original-MTP/) changes the training target. For a prefix ending at position $t$, we score the next three tokens under one distribution $p_t$. The next token starts with four times the weight of the third. When all three labels are available, the initial loss at that position is

$$
\mathcal{L}_t = -\frac{4\log p_t(x_{t+1}) + 2\log p_t(x_{t+2}) + \log p_t(x_{t+3})}{7}.
$$

Because the three terms share a softmax denominator, the [implementation](03-Original-MTP/src/future_supervision.py) needs only one vocabulary projection. It adjusts the next-token loss using the output rows for the target tokens. At sequence and document boundaries it masks unavailable labels and renormalizes the remaining weights.

The third-token weight falls linearly to zero at update 1,500. The second-token weight then falls to zero at update 3,000. The remaining 6,250 updates train exclusively on the next token.

![Original MTP initially trails the matched control. At update 3,000 the gap turns negative and stays negative through update 9,250.](resources/paired-ce.png)

*Each point compares the two runs at the same update. Negative values favor MTP. Both panels include update 3,000, with an expanded vertical scale on the right.*

At update 750, MTP’s next-token CE was 0.340 higher than that of the [matched single-token control](05-All-Experiments/09-Matched-Dense-Control-CE3.093945-5h58m/). From update 3,000 onward, MTP led at all **26 scheduled validations**. Both runs saw 1,515,520,000 tokens and used the same cooldown. Original MTP finished at **3.084107**, versus **3.093945** for the control.

### 4. Accelerated MTP · precision and learning rate

[Accelerated MTP](02-Accelerated-MTP/) keeps the early training objective and changes how much work fits into the time budget. The compiled decoder runs large matrix products in FP16, [scales the squared-ReLU computation](02-Accelerated-MTP/src/range_mlp.py) to control activation range, and retains BF16 for the per-layer embeddings and vocabulary projection. Master parameters stay in FP32.

Between updates 3,001 and 6,000, median throughput rose from **78,263 tokens/s** for original MTP to **105,264 tokens/s** for accelerated MTP. We compared 300 steady training windows per run. Both models used 10,240 vocabulary candidates in those windows. Over the full run, accelerated MTP completed 3,000 more updates than original MTP and finished about two minutes earlier.

The [first accelerated run](05-All-Experiments/04-Accelerated-MTP-12k-CE3.045745-5h32m/) reached **3.045745 CE** in 12,000 updates. For the final run we doubled the peak rates, warmed up over 62 updates and used the following [schedule](02-Accelerated-MTP/src/cooldown.py).

| Updates | NorMuon | AdamW | Training objective |
|---|---:|---:|---|
| 1–6,000 | Peak 0.001600 | Peak 0.001200 | 10,240 candidates, with temporary MTP through update 3,000 |
| 6,001–9,500 | 0.001152 | 0.000864 | Sampled next-token loss, optimizer state retained |
| 9,501–12,250 | Decay to zero | Decay to zero | Full next-token loss over all 32,768 tokens |

At update 6,001, both rates dropped to **72% of their doubled peaks**, or 1.44 times the original rates. At update 9,250, the [recorded time budget](02-Accelerated-MTP/configs/cooldown.json) allowed 250 additional sampled updates before the 2,750-update cooldown. During cooldown, the rates fall in proportion to $1-\sqrt{u}$, where $u$ is the fraction of cooldown completed. The revised run lowered CE by 0.029115. The learning rates and the number of updates both changed.

![Recorded validation loss and training throughput against elapsed time for the reproduced baseline, original MTP, accelerated MTP and Fast16.](resources/learning.png)

*The top panel focuses on late-stage validation. The bottom panel shows individual training windows without smoothing. Ten windows below 60,000 tokens/s fall outside the plotted range. All four clocks include startup, validation, checkpoint writes and any shared training before a branch.*

At update **10,500** (4:50:04), the [accelerated run](02-Accelerated-MTP/results/validation.csv) scored **3.070966 CE**. This was its first scheduled validation below the original MTP endpoint of 3.084107, **56 minutes 43 seconds earlier** than the [original run](03-Original-MTP/results/validation.csv) reached that score.

## Working with the repository

Start with the [baseline](01-Baseline-MiniPLE/), [accelerated MTP](02-Accelerated-MTP/), [original MTP](03-Original-MTP/) or [Fast16](04-Fast16/) folder. The [experiment index](05-All-Experiments/) covers the 14 recorded runs. Each completed implementation follows the same layout.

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

The [model release](https://github.com/marildoC/Bumble-C/releases/tag/models-v1.0) contains four full training states, about 1.4 GB each. Choose `baseline`, `accelerated`, `original` or `fast16`. The following example uses Python 3.12 on Linux and a GitHub CLI session with read access.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy tokenizers==0.23.3 huggingface_hub
python resources/model_release.py fetch accelerated
python resources/model_release.py generate accelerated --prompt "The history of science" --tokens 16
```

The helper checks the file size and SHA-256 digest before loading. See the [reproduction guide](resources/) for manual downloads and CUDA evaluation.

</details>

<details>
<summary><strong>Verify the results, rebuild the figures or inspect a training recipe</strong></summary>

From the repository root, run the offline integrity check with Python 3.12. Rebuilding the two figures also requires Matplotlib.

```bash
python resources/verify.py
python -m pip install matplotlib
python resources/figures.py --overview-only
```

[Training setup](resources/README.md#preparing-a-new-baseline) · [Dataset revisions](resources/corpus.json) · [Branch dependencies](resources/README.md#branches-and-training-constraints) · [Source credits](NOTICE.md)

The released weights cover the four principal endpoints. Exact continuation of a historical branch also requires its intermediate parent state. The [accelerated model’s lineage](02-Accelerated-MTP/configs/lineage.json) records the handoffs at updates 4,250 and 6,000.

</details>

## Experiments and results

Across thirteen variants, the models with the lowest CE under eight hours kept the full-width decoder. Three comparisons help explain where the training budget went.

- **Narrower middle blocks.** The [384-channel decoder](05-All-Experiments/08-Width384-Ngram-CE3.090507-7h01m/) processed the full token budget in 7:01:42. Original MTP achieved lower CE with roughly half as many tokens. Exchanging information with the bypassed channels recovered 0.001562 CE, but all four benchmark scores fell.
- **Sharing computation across tokens.** [Stride-four training](05-All-Experiments/12-Middle-Stride4-CE3.149637-7h28m/) reduced elapsed time by 34.9% at equal exposure. Restoring dense computation for the final phase left a 0.140128 CE gap to the baseline.
- **Earlier full-vocabulary scoring.** Moving exact scoring 3,000 updates earlier cost an extra 11 minutes 31 seconds at the same 8,750-update horizon. CE increased by only 0.000101.

Accelerated MTP scored slightly higher than the local baseline on HellaSwag and PIQA, and lower on both ARC tasks. Fast16 scored 1.14 points above the baseline on HellaSwag, the best of all runs, matched it on ARC-Easy and scored lower on PIQA and ARC-Challenge. We report one run per configuration. The baseline used a 300 W power limit and both principal MTP runs used 310 W. Fast16 used 350 W on a rented RTX 3090. The fixed validation window has 3.43% known exact overlap with training data. No run reached the 3.0000 CE goal. Fast16 came closest, at 0.002137 above it. See [measurement limits](resources/README.md#measurement-limits) for context.

**Metrics.** We measure next-token CE on 262,144 fixed targets using the full vocabulary. Lower CE is better. Times are hours, minutes and seconds. Higher scores are better on the four zero-shot tasks, reported as percentages across 15,428 questions. HellaSwag and ARC-Challenge use length-normalized accuracy. PIQA and ARC-Easy use raw accuracy. Bold marks the best value in each score column. † marks early stops. ‡ marks a stop at the target loss. The two width-384 runs include one failed batch in processed tokens.

| Model | CE ↓ | Time | Updates | Tokens | HellaSwag | PIQA | ARC-E | ARC-C |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| [MiniPLE baseline](01-Baseline-MiniPLE/) | 3.009509 | 11:29:14 | 18,310 | 2,999,910,400 | 32.50 | 64.20 | 53.83 | 26.45 |
| [Fast16](04-Fast16/) ‡ | **3.002137** | 7:17:06 | 17,750 | 2,908,160,000 | **33.64** | 63.98 | **53.87** | 25.34 |
| [Accelerated MTP · 72%](02-Accelerated-MTP/) | 3.016630 | 5:44:26 | 12,250 | 2,007,040,000 | 32.58 | **64.47** | 52.95 | 25.51 |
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
