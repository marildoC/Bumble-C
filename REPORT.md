# Bumble-C · Reaching the MiniPLE target sooner on one RTX 3090


[Project](README.md) · [Proposal](PROPOSAL.md) · [Demonstrations](DEMONSTRATIONS.md) · [Course template](https://github.com/spindro/miniple-challenge/blob/main/templates/REPORT.md) · [All experiments](experiments/README.md)

Team: [@marildoC](https://github.com/marildoC), [@CiottoloMaggico](https://github.com/CiottoloMaggico), [@AlessioCavedal](https://github.com/AlessioCavedal). This report assembles the evidence stored in this repository. Every number links to a raw record.

## Question and claim

**Track:** C, training speed on one RTX 3090. **Starting condition:** random initialization, seed 1337, the canonical 3B corpus, the frozen tokenizer and validation set. **Target:** the first scheduled validation with full-vocabulary next-token CE ≤ **3.0082439556717873**, within the 2,999,910,400-token cap.

**Hypotheses** (stated in the [proposal](PROPOSAL.md)):

1. **Original MTP:** temporary multi-token prediction during the first 3,000 updates improves learning per update without changing throughput.
2. **Accelerated MTP:** the same objective with FP16 range-scaled execution and doubled peak rates reaches the target sooner than the baseline and original MTP.
3. **Fast16:** FP16 execution with FP16 accumulation, fused kernels and doubled rates speed up the unchanged next-token objective.

**Claims the evidence supports:**

- **The primary target was met by three of the four reference runs.** The unchanged baseline, run on the same GPU, schedule and rule, ended **0.001740 CE short** of the target after its full schedule (10:41:04).
- **Accelerated MTP** reached the target in **7:39:53** (update 17,500, CE 3.002041) on the same RTX 3090 as the baseline. Its speed comes mainly from throughput, 1.31–1.33 times the baseline's, and its CE was below the baseline's at every validation from update 3,000.
- **Original MTP** reached the target in **10:33:21** at the baseline's throughput. The MTP objective, together with NorMuon, made the target reachable; NorMuon alone was worth about −0.004 CE at update 6,000 in our exploratory runs. It led the baseline at every validation from update 3,000, but saved only 7 min 43 s relative to the baseline's endpoint.
- **Fast16** reached the target in **7:17:06**, the shortest time we recorded. It ran on a different RTX 3090, so its time has **no matched baseline** under the course timing rules. Its CE at equal updates and its throughput support the same conclusion as accelerated MTP. The exact gap to accelerated MTP (22 min 47 s) is not established.
- **No zero-shot difference between reference runs exceeds about one standard error.** We make no benchmark claim.

All results come from one seed and the public development validation set.

## Method

**Baseline.** MiniPLE has 146,496,016 parameters: 18 blocks, width 640, context 2,048 and a 32,768-token vocabulary. Six blocks use global attention without positional encoding, and twelve use a 256-token RoPE window. The model has per-layer embeddings, attention sinks, squared-ReLU MLPs and tied embeddings. It trains with Muon (0.0008) and AdamW (0.0006) under the course warmup-stable-decay schedule: 62 warmup updates, constant to update 12,817, then linear decay to update 18,310. Training uses sampled softmax (10,240 candidates, then 14,336 from update 10,437, then the full vocabulary from 12,817) and the course data mixture (pure L2 to update 9,155, then 75/12.5/12.5, then 50/25/25 during the cooldown). Details: [`01-Baseline-MiniPLE/`](01-Baseline-MiniPLE/).

**Modifications.**

| Model | Training objective | Execution | Peak rates | Source |
|:--|:--|:--|:--|:--|
| Original MTP | Next three tokens under one shared distribution, initial weights 4:2:1. Third-token weight → 0 by update 1,500, second by 3,000. One softmax denominator, boundary masks, no extra parameters | BF16, NorMuon | NorMuon 8e-4, AdamW 6e-4 | [objective](02-Original-MTP/src/future_supervision.py) |
| Accelerated MTP | Same as original MTP | FP16 matrix work with FP16 accumulation, Fast16's fused normalization and fused squared-ReLU epilogues adapted from Fast16's M1 kernel, squared-ReLU range scaling ×1/16, BF16 per-layer embeddings and vocabulary head, FP32 master weights, dynamic loss scale | NorMuon 1.6e-3, AdamW 1.2e-3 | [range MLP](03-Accelerated-MTP/src/range_mlp.py) |
| Fast16 | Next token, unchanged | FP16 with FP16 accumulation, fused squared-ReLU and residual-norm Triton kernels, attention-sink gradients from FlashAttention row sum, decoder compiled apart from the loss head, BF16 loss head and validation | Muon 1.6e-3, AdamW 1.2e-3 | [Fast16](04-Fast16/src/) |

**Why they might work.**
- *MTP:* more supervision per position early in training, with one projection and no extra heads.
- *FP16 execution:* RTX 3090 tensor cores run FP16 accumulation at twice the FP32-accumulation peak.
- *Doubled rates:* faster early progress. Short pilots showed the lead survives a cooldown ([Fast16 ledger](04-Fast16/results/LEDGER.md) rows 84 and 86).

**Controlled variables.**
- **Same in every reference run:** canonical training bytes and order, seed, batch geometry (20 × 4 × 2,048 = 163,840 tokens per update), schedule, candidate schedule, validation grid (every 40,960,000 tokens), evaluator, stopping rule, cold compiler caches and a 350 W limit.
- **Same GPU:** the reference baseline and both MTP runs share one physical GPU. Fast16 ran on another RTX 3090 (8 Inductor compile threads vs. 4 in the suite).
- **Patch:** each suite run applies a [small patch](03-Accelerated-MTP/configs/matched-schedule.patch) to its published snapshot. It sets the course target, adds `--stop-on-target` and, for MTP, `--matched-schedule`, which replaces the earlier shortened MTP schedules with the reference one.

**Reference suite procedure (`rtx3090_matched_all`).** Fast16 ran first on one rented RTX 3090. The other three arms (`01-Baseline-MiniPLE`, `02-Original-MTP`, `03-Accelerated-MTP`) then ran sequentially (~31 h total) on a second rented RTX 3090 with cold compiler caches and a shared corpus ([suite plan](reference/final-run-logs/suite.json)):
1. Ran the repository unit tests on GPU ([log](reference/final-run-logs/gpu-unit-tests.txt)).
2. Materialized each published snapshot, verified SHA-256 digests, and applied `configs/matched-schedule.patch` ([record](reference/final-run-logs/materialized.json)).
3. Prepared the 3B corpus once and verified stream, tokenizer, and validation digests against the canonical hashes ([verification](reference/final-run-logs/data-verify.json)).
4. Ran a 250-update pilot before each full run.
5. Installed the pinned evaluation harness without modifying PyTorch ([record](reference/final-run-logs/harness.json)) and scored each submission checkpoint (`target.pt` or endpoint) on frozen CE (BF16, batch 20) and all four zero-shot tasks (batch 8, full sets).
6. Verified all acceptance gates: frozen CE within `1e-3` of trainer CE, complete benchmarks, zero truncated requests, clean completion ([summary](reference/final-run-logs/matched_summary.json)).

**Parameter inventory.** For every model: 146,496,016 parameters in total, trainable, active per token and deployed. Auxiliary parameters: 0. Tied embeddings are counted once. The size band is ±10%.

**Lineage.** Every reference run trains from scratch with no parent checkpoint. Its source is the published snapshot plus the patch, and the published source is checked against the copy archived at launch ([materialization record](reference/final-run-logs/materialized.json)). The training streams, tokenizer and validation bytes match the course canonical `baselines/3b/data.sha256` ([verification](reference/final-run-logs/data-verify.json)).

**Token accounting.** Each update consumes 163,840 ordinary positions. Consumed tokens equal update × 163,840, with no replay. MTP's extra targets are counted separately and not as tokens: 489,707,143 second-token and 244,361,269 third-token targets, all before update 3,000. Per-file consumption is in each `result.json`.

**Evaluation.**
- **Frozen CE:** full vocabulary over the first 128 × 2,048 validation targets, in BF16 with batch 20. It is recomputed from each submission checkpoint and must match the trainer within 1e-3. All four match exactly.
- **Zero-shot:** HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc` and ARC-Challenge `acc_norm`, without `--limit`, using lm-evaluation-harness `d6de8164`.

**Borrowed techniques and code.**
- **Starting code:** the course [MiniPLE challenge](https://github.com/spindro/miniple-challenge) code.
- **Sampled softmax & shared-head MTP:** shared negatives credit [modded-nanoGPT PR #360](https://github.com/KellerJordan/modded-nanogpt/pull/360); temporary shared-head multi-token prediction builds on [modded-nanoGPT PR #178](https://github.com/KellerJordan/modded-nanogpt/pull/178).
- **Kernels:** FlashAttention 2.8.3.post1 and Liger 0.8.4.
- **Ours:** the sparse boundary-masked MTP objective, FP16 range scaling and Fast16 kernels are our own implementations. Accelerated MTP reuses Fast16's FP16 accumulation and fused normalization and adapts its fused MLP kernel.
- **Related methods:** standard multi-token prediction ([Gloeckle et al., 2024](https://arxiv.org/abs/2404.19737)) adds one output head per future token; our variant shares the single tied head. NorMuon ([Li et al., 2025](https://arxiv.org/abs/2510.05491)) normalizes Muon updates per row.

## Reproduction

**Environment.** Linux x86-64, Python 3.12, PyTorch 2.8.0 with CUDA 12.8, FlashAttention 2.8.3.post1, Liger 0.8.4 and Triton 3.4.0. Each run's `src/scripts/install.sh` builds it, `configs/execution.json` records the exact package list, and `configs/constraints.txt` pins that list for the installer (`PIP_CONSTRAINT`).

**Hardware.**
- *Suite runs:* RTX 3090 at 350 W, AMD EPYC 7532, 157 GiB RAM, 160 GiB disk.
- *Fast16:* RTX 3090 at 350 W, 20 CPUs, 98 GiB RAM.

The GPU UUIDs are removed from the published records.

**Data and correctness checks**, from the repository root:

```bash
python scripts/verify.py                                   # records, hashes and links (standard library only)
python -m unittest discover -s tests -v                    # MiniPLE, both MTP objectives, FP16 handling, schedules
python scripts/prepare_layout.py 04-Fast16                 # stage frozen validation & upstream baseline files
(cd 04-Fast16/src && python -m unittest discover -s tests) # Fast16 kernels and heads (CPU)
```

**Data, environment, training, evaluation and inference.** The [reproduction guide](REPRODUCTION.md#reproduce-the-reference-runs) gives the exact commands for all four reference runs. On 17 December 2026 we checked on CPU that the course's prepared corpus works with every run's own code. The checks were the download and checksums, `prepare_layout.py`, `train.py --validate-data-only` for all four runs, and the launcher's corpus `freeze` and `verify` for the three suite runs. On 23 December 2026 we repeated them from a fresh clone, also rebuilt the recorded package environment with the installer, reproduced all twelve fixed-prompt generations and recomputed one frozen CE on CPU ([details](REPRODUCTION.md#reproduce-the-reference-runs)). The GPU steps are the recorded commands of the runs.

```bash
REPO="$PWD"; DATA="$REPO/data/ultrafineweb_3b"
git clone --branch data-3b-v1 https://github.com/spindro/miniple-challenge.git ../miniple-challenge
python3 ../miniple-challenge/scripts/download_data.py --data-dir "$DATA"
(cd "$DATA" && sha256sum --check "$REPO/reference/manifests/data.sha256")
model=03-Accelerated-MTP
python3 scripts/prepare_layout.py "$model"
cd "$model/src" && export PIP_CONSTRAINT="$PWD/../configs/constraints.txt"
bash scripts/install.sh && source .venv/bin/activate
CUDA_VISIBLE_DEVICES="" python -u train.py --data-dir "$DATA" --validate-data-only
python scripts/track_c_launch.py freeze "$DATA"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 PYTHONUNBUFFERED=1
OUT="$REPO/runs/reference-accelerated" && mkdir -p "$OUT"
python scripts/track_c_launch.py launch "$DATA" --out "$OUT" -- \
  python -u train.py --data-dir "$DATA" --out-dir "$OUT" \
  --stage1-tokens 2100000000 --decay-tokens 900000000 --mix-start-tokens 1500000000 \
  --micro-batch 20 --grad-accum 4 --seq-len 2048 --lr 0.0012 --muon-lr 0.0016 --warmup-tokens 10000000 \
  --attn flash --loss-backend liger --dtype bf16 --sampled-softmax pr360 --full-softmax-at-decay \
  --compile --compile-mode max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 \
  --eval-sequences 128 --save-interval 1000 --seed 1337 --track-c --normuon --future-supervision candidate \
  --range-scaled-mlp --accelerator fp16 --matched-schedule --stop-on-target
```

**The other runs.** `02-Original-MTP` and `01-Baseline-MiniPLE` differ only in folder and arguments: `--lr 6e-4 --muon-lr 8e-4`, without `--range-scaled-mlp --accelerator fp16`, and the baseline also without `--normuon --future-supervision candidate --matched-schedule`. Fast16 runs from `04-Fast16/src` through `scripts/train.sh` with its recorded launcher variables (documented in [REPRODUCTION.md](REPRODUCTION.md#fast16-launcher-variables)). The full recorded commands are in each run's `results/result.json`. In the suite they ran with `/root/bumble/...` absolute paths.

**Training-stream digests:**
- `stage1_l2.bin` `9f00d14a…`
- `decay_l2.bin` `138786ab…`
- `decay_l3_qa.bin` `1c50faae…`
- `decay_l3_style.bin` `4781f76e…`
- tokenizer `78025606…`
- validation `cd9b0e5c…`

Full values: [track_c_manifest.json](reference/manifests/track_c_manifest.json).

**Evaluation and inference.** [DEMONSTRATIONS.md](DEMONSTRATIONS.md) gives the exact commands for HTTPS download and SHA-256 verification, frozen CE, zero-shot scoring and fixed-prompt generation for all four checkpoints hosted in [release `models-v1.0`](https://github.com/marildoC/Bumble-C/releases/tag/models-v1.0).

## Results

| Configuration | Total / trainable params | Consumed tokens | Fixed CE | Target reached? | Time to target | GPU-hours | Peak VRAM (alloc / reserved) |
|---|---:|---:|---:|---|---:|---:|---:|
| Control · [`01-Baseline-MiniPLE`](01-Baseline-MiniPLE/) | 146,496,016 / 146,496,016 | 2,999,910,400 | 3.009984 | **No** (best = endpoint) | not reached (endpoint 10:41:04) | 10.68 | 19.24 / 20.15 GiB |
| Candidate · [`02-Original-MTP`](02-Original-MTP/) | 146,496,016 / 146,496,016 | 2,949,120,000 | 3.003684 | Yes, update 18,000 | 10:33:21 | 10.56 | 19.25 / 20.41 GiB |
| Candidate · [`03-Accelerated-MTP`](03-Accelerated-MTP/) | 146,496,016 / 146,496,016 | 2,867,200,000 | **3.002041** | Yes, update 17,500 | 7:39:53 | 7.66 | 19.71 / 19.75 GiB |
| Candidate · [`04-Fast16`](04-Fast16/) (other GPU) | 146,496,016 / 146,496,016 | 2,908,160,000 | 3.002137 | Yes, update 17,750 | **7:17:06** (unmatched) | 7.28 | 19.73 / 20.29 GiB |
| Ablation · objective with NorMuon | original MTP − baseline at the same updates (the baseline uses Muon): +0.337899 at 750, −0.004169 at 3,000, −0.010905 at 18,000 | | | | | | |
| Ablation · execution and rates (with MTP) | accelerated − original MTP at the same updates: −0.025918 at 3,000, +0.014233 at 10,250, −0.013679 at 17,500; throughput ×1.33 | | | | | | |
| Ablation · FP16 and rates separately, short horizon (Fast16 pilots, exploratory) | FP16 alone: ×1.28 per update, with validation CE differences within ±0.0065 over 1,500 updates, judged by the ledger to be within BF16 noise (row 81). Doubled rates alone: −0.0495 CE at 4,000 updates with cooldown (row 86) | | | | | | |

*GPU-hours are each run's primary timer. Peak VRAM is the PyTorch peak. All runs use seed 1337. No run was interrupted or replayed.*

**Target crossings** (scheduled validations only, no interpolation):

| Run | Preceding evaluation | Qualifying evaluation | Primary timer | Secondary timer (training start) |
|:--|:--|:--|--:|--:|
| Reference baseline (`01`) | — | not reached; last 3.009984 at update 18,310 | 38,464.35 s to endpoint save | 38,457.73 s |
| Reference original MTP (`02`) | 3.009226 at 17,750 | 3.003684 at 18,000 | 38,000.95 s | 37,994.63 s |
| Reference accelerated MTP (`03`) | 3.010061 at 17,250 | 3.002041 at 17,500 | 27,593.50 s | 27,588.34 s |
| Fast16 (`04`) | 3.008384 at 17,500 | 3.002137 at 17,750 | 26,225.57 s | 26,220.93 s |

**Throughput** (median of steady 10-update windows, tokens per second):

| Candidates | Baseline | Original MTP | Accelerated MTP | Fast16 (other GPU) |
|:--|--:|--:|--:|--:|
| 10,240 | 82,949 | 83,004 | 110,712 | 117,675 |
| 14,336 | 82,067 | 81,456 | 107,513 | 114,414 |
| 32,768 | 73,202 | 72,808 | 96,034 | 101,134 |

**Validation CE at the same update:**

| Update | Baseline | Original MTP | Accelerated MTP | Fast16 |
|--:|--:|--:|--:|--:|
| 750 | 4.041474 | 4.379373 | 4.237937 | 3.882557 |
| 3,000 | 3.473225 | 3.469056 | 3.443138 | 3.445429 |
| 6,000 | 3.333575 | 3.317268 | 3.316087 | 3.327586 |
| 9,250 | 3.256886 | 3.241857 | 3.245219 | 3.260577 |
| 12,750 | 3.190368 | 3.175542 | 3.188694 | 3.196161 |
| 15,000 | 3.103770 | 3.091022 | 3.092523 | 3.098666 |
| 17,500 | 3.026610 | 3.015719 | **3.002041** | 3.008384 |

**Zero-shot** (percent, standard errors 0.47–1.29 points):

| Run | HellaSwag | PIQA | ARC-Easy | ARC-Challenge |
|:--|--:|--:|--:|--:|
| Reference baseline | 33.19 | 64.04 | 53.75 | 25.26 |
| Reference original MTP | 33.11 | 64.91 | 54.04 | 25.26 |
| Reference accelerated MTP | 33.30 | 65.23 | 53.75 | 26.28 |
| Fast16 | 33.64 | 63.98 | 53.87 | 25.34 |

The table above uses each task's course metric: `acc_norm` for HellaSwag and ARC-Challenge, `acc` for PIQA and ARC-Easy. The protocol asks for both accuracies where available:

| Run | HellaSwag acc / acc_norm | PIQA acc / acc_norm | ARC-Easy acc / acc_norm | ARC-Challenge acc / acc_norm |
|:--|--:|--:|--:|--:|
| Reference baseline | 29.68 / 33.19 | 64.04 / 62.89 | 53.75 / 47.47 | 22.61 / 25.26 |
| Reference original MTP | 29.92 / 33.11 | 64.91 / 63.49 | 54.04 / 48.32 | 22.78 / 25.26 |
| Reference accelerated MTP | 30.06 / 33.30 | 65.23 / 64.36 | 53.75 / 47.35 | 23.12 / 26.28 |
| Fast16 | 29.89 / 33.64 | 63.98 / 63.38 | 53.87 / 47.77 | 22.70 / 25.34 |

**Plots and full outputs.** Each reference run has:
- validation CE against consumed tokens (`ce-vs-tokens.png`);
- validation CE against elapsed time (`ce-vs-time.png`);
- training objectives split by type and candidate count (`training-loss.png`).

Each plot marks the target and the schedule and data boundaries. The plots are in `results/plots/` of [`01-Baseline-MiniPLE`](01-Baseline-MiniPLE/results/plots/), [`02-Original-MTP`](02-Original-MTP/results/plots/), [`03-Accelerated-MTP`](03-Accelerated-MTP/results/plots/) and [`04-Fast16`](04-Fast16/results/plots/) (plus five extra Fast16 development diagnostic plots in [`04-Fast16/results/plots/diagnostics/`](04-Fast16/results/plots/diagnostics/)), with the [overview figure](assets/reference-runs.png) and [paired short-horizon MTP plot](assets/paired-ce.png). Full benchmark outputs are in each run's `results/benchmarks.json`.

**Historical reference numbers, kept separate.**
- *Supplied assignment control* (instructor run, not ours): 3.0082439556717873 at its endpoint in 38,103.96 s at 390 W. It defines the target. Its timing is not matched to ours, and it saved no first-crossing checkpoint.
- *Our exploratory runs* (300–310 W, earlier target, time-budget schedules; [list](experiments/README.md)): the reproduced baseline (3.009509 in 11:29:14) and the 6-hour accelerated MTP schedule (3.016630 in 5:44:26). These are not Track C results.

## Interpretation

**What the ablations establish.**
- **The objective helps learning per update.** Original MTP and the baseline ran at the same throughput on the same GPU. They also differ in the optimizer: original MTP uses NorMuon, which alone gave about −0.004 CE at update 6,000 in the exploratory runs (3.330167 against 3.333985), a fraction of the −0.016307 gap at that update. MTP is much worse while its auxiliary targets are active (+0.338 at update 750). It overtakes at update 3,000, when they end, and stays ahead at every later validation. The same pattern appeared in the exploratory short-horizon pair (3.084107 against 3.093945 for a single-token control at 9,250 updates).
- **Wall-clock gains come from execution.** Accelerated MTP's throughput is 1.33 times the baseline's on the same GPU. Its loss per update is not uniformly better than original MTP's: it trails at 33 of the 34 validations between updates 7,000 and 15,250 and only overtakes during the decay.
- **FP16 and the doubled rates are coupled in both fast recipes.** At the 3B scale they cannot be separated. Fast16's short pilots suggest that FP16 is loss-neutral and that the doubled rates give the CE improvement, but only up to 4,000 updates.

**Could something else explain the result?**
- *Data:* identical bytes and order for every reference run.
- *Batch size:* unchanged.
- *Precision:* the frozen evaluator uses BF16 for every run and reproduces each trainer value exactly.
- *Measurement:* identical validation grid and timer boundaries.
- *Tuning budget:* unequal. The fast recipes' rates were chosen from pilots ([Fast16 ledger](04-Fast16/results/LEDGER.md) rows 84 and 86, [accelerated MTP ledger](03-Accelerated-MTP/results/LEDGER.md) rows A36–A42). The baseline uses the course rates.
- *Hardware:* Fast16's GPU, driver and compile-thread count differ from the suite's, which affects only its timing comparison.

**Effect size against variability.**
- *Run-to-run spread of the control:* the same baseline recipe produced 3.008244 (supplied run), 3.009509 (our 300 W reproduction) and 3.009984 (reference run). That is a spread of 0.0017 CE, the same size as the baseline's miss.
- *Pass or miss is fragile:* whether a run passes or misses the target is therefore not robust for runs close to it.
- *Gaps at equal updates are larger:* 0.010905 for original MTP at update 18,000, 0.018226 for Fast16 and 0.024569 for accelerated MTP at update 17,500. All exceed the observed spread, but one seed cannot give a confidence interval.
- *Zero-shot:* differences between reference runs are within about one standard error.

**Representative failures.** [DEMONSTRATIONS.md](DEMONSTRATIONS.md) details each model's failure case.
- *Fast16:* the first FP16 run diverged without a single loss-scale overflow. The fused loss head stored softmax gradients in FP16 before scaling, so every probability below about 1.2e-3 rounded to zero ([Fast16 ledger](04-Fast16/results/LEDGER.md) rows 77–79).
- *Accelerated MTP:* the first FP16 attempt failed at updates 3,501, 3,761 and 4,980 (overflow, a narrowed backward operand, a nonfinite loss) before BF16 boundaries were added ([accelerated MTP ledger](03-Accelerated-MTP/results/LEDGER.md) rows A06–A10).
- *Generation:* greedy samples from all four models make factual errors and fall into repetition loops. Three models name Pisa as Italy's capital, and the baseline calls it the capital of the United States.
- *Negative architecture results:* narrower middle blocks, stride-four training, multirate copying and conditional values were all slower or worse ([experiments/README.md](experiments/README.md)).

## Cost and limitations

**GPU time.**
- *Reference suite:* 30.79 GPU-hours on one RTX 3090. Training took 28.92 hours, data preparation 1.01, pilots 0.62 and evaluation 0.24 ([suite ledger](01-Baseline-MiniPLE/results/LEDGER.md)).
- *Fast16 3B run:* 7.28 hours to target (initial compile 113 s, zero recompilation stalls, zero loss-scale overflow skips).
- *MTP development before the suite:* 95.14 GPU-host hours accounted ([accelerated MTP ledger](03-Accelerated-MTP/results/LEDGER.md)), including 2.77 hours of failed FP16 attempts.
- *Fast16 development:* several rows record GPU-hours as unmeasured ([Fast16 ledger](04-Fast16/results/LEDGER.md)).
- **The total compute of the project is therefore not available.**

**Other costs.**
- *Preprocessing:* data preparation and checks took 3,618 s for the suite, 2,080 s for Fast16 and 7,710 s of CPU time for the earlier MTP history.
- *No other costs:* no teacher models, no external data, no inherited pretraining.
- *No interruptions:* the reference runs had no interruptions or replay. The earlier failed attempts are recorded in the ledgers.

**Limitations.**
- One seed per configuration: every comparison is preliminary.
- Development-set results only: the public 128-sequence validation set was also used for development decisions, and no held-out test set was available.
- Fast16's time to target has no matched baseline.
- FP16 execution and doubled rates are not isolated at full length.
- The tuning budget favoured the candidates.
- The validation set overlaps the training data for 3.43% of targets ([audit](reference/manifests/overlap_audit.json)). This is the same for every run.
- The exploratory runs are not Track C results.

**Next experiment.** The largest open question is the ordering and size of the gap between the two fast recipes. One suite on a single RTX 3090 would answer it: Fast16, accelerated MTP and the baseline back to back, ideally with a second seed for each. A single extra run separating FP16 from the doubled rates (accelerated MTP at the original rates) would resolve the coupling.

## Artifact index and references

| Artifact | Location |
|:--|:--|
| Proposal, report, demonstrations | [PROPOSAL.md](PROPOSAL.md), [REPORT.md](REPORT.md), [DEMONSTRATIONS.md](DEMONSTRATIONS.md) |
| Reference-run folders: `src/`, `configs/`, `checkpoints/`, `results/` (`metrics.jsonl`, `validation.csv`, `training.jsonl`, `evaluation.json`, `benchmarks.json`, `result.json`, `target.json`, `plots/`, `LEDGER.md`) | [`01-Baseline-MiniPLE/`](01-Baseline-MiniPLE/), [`02-Original-MTP/`](02-Original-MTP/), [`03-Accelerated-MTP/`](03-Accelerated-MTP/), [`04-Fast16/`](04-Fast16/) |
| Raw suite records: plan, summary, data verification, harness, materialization, GPU test log | [`reference/final-run-logs/`](reference/final-run-logs/) |
| Ledgers & changelog | [Suite](01-Baseline-MiniPLE/results/LEDGER.md), [Original MTP](02-Original-MTP/results/LEDGER.md), [Accelerated MTP](03-Accelerated-MTP/results/LEDGER.md), [Fast16](04-Fast16/results/LEDGER.md) & [changelog](04-Fast16/results/CHANGELOG.md) |
| Exploratory runs and 17-run comparison table | [`experiments/README.md`](experiments/README.md), [`experiments/results.csv`](experiments/results.csv) |
| Checks & reproduction | [`scripts/verify.py`](scripts/verify.py), [`tests/`](tests/), [`04-Fast16/src/tests/`](04-Fast16/src/tests/), [`REPRODUCTION.md`](REPRODUCTION.md) |
| Checkpoints, release [`models-v1.0`](https://github.com/marildoC/Bumble-C/releases/tag/models-v1.0) | `reference-baseline-miniple-18310.pt` `f59d25b1…b90d`, `reference-original-mtp-18000.pt` `5d5501c7…16ca`, `reference-accelerated-mtp-17500.pt` `9bd22b0d…4b80`, `reference-fast16-17750.pt` `c0752f89…f523`; full digests in each `checkpoints/manifest.json` |

**Supplied assignment control.** We cite it only for the target and as historical context, not as our control. It is the course's 3B run: source commit `ab78ea34`, checkpoint `miniple-3b.pt` (SHA-256 `c548e59d…905a`) in release v1.1.0. Our training streams match its canonical `baselines/3b/data.sha256`. It was supplied, not run by us. Its timing is not matched to ours, so every time comparison in this report uses our own reference baseline.

**References.**
- [MiniPLE challenge](https://github.com/spindro/miniple-challenge), v1.0.2 and v1.1.0, with the data release `data-3b-v1`.
- [modded-nanoGPT PR #178](https://github.com/KellerJordan/modded-nanogpt/pull/178) (shared-head temporary multi-token prediction) and [PR #360](https://github.com/KellerJordan/modded-nanogpt/pull/360) (shared-negative sampled softmax).
- [lm-evaluation-harness `d6de8164`](https://github.com/EleutherAI/lm-evaluation-harness/tree/d6de81643928d653435c431bae19945d41d32520).
- [Ultra-FineWeb](https://huggingface.co/datasets/openbmb/Ultra-FineWeb) `02c85641` and [Ultra-FineWeb-L3](https://huggingface.co/datasets/openbmb/Ultra-FineWeb-L3) `bc3b1ba9`.
- The [nanochat tokenizer](https://huggingface.co/crellis/d18-9tpp-hf-sft).
- FlashAttention 2.8.3.post1, Liger 0.8.4, PyTorch 2.8.0.

Credits and terms: [NOTICE.md](NOTICE.md).
