# Experiment proposal · Bumble-C reference runs


[Project](README.md) · [Course template](https://github.com/spindro/miniple-challenge/blob/main/templates/PROPOSAL.md) · [Reference runs](resources/reference-runs/) · [Demonstrations](#demonstrations)

> **When this was written.** This file was compiled on 17 December 2026, after the experiments ended, in the course's proposal format. It restates the plan of the final experiment as it was fixed before training. The suite's arms, patches, stopping rule and tests were committed in development revisions `77e36f8` (12:18 CET) and `9a8f8c9` (12:45 CET) on 15 December 2026. The suite started at 13:05 CET the same day. Fast16 was planned and launched earlier, as row 87 of [its ledger](04-Fast16/LEDGER.md). The earlier exploratory runs had no written proposal. Their history is in the ledgers linked below. The outcome columns of the final table were filled in afterwards and are marked as such.

- **Team / authors:** [@marildoC](https://github.com/marildoC), [@CiottoloMaggico](https://github.com/CiottoloMaggico), [@AlessioCavedal](https://github.com/AlessioCavedal).
- **Primary track:** C, training speed on one RTX 3090. Start from random initialization.
- **One-sentence research question:** Can a change of the early training target (temporary multi-token prediction) and a change of numerical execution (FP16 matrix work with doubled peak learning rates) shorten the wall-clock time for the 146,496,016-parameter MiniPLE decoder to reach the course target on one RTX 3090?
- **Hypothesis and mechanism:**
  - *H1 · Original MTP.* Scoring the next three tokens under one shared distribution during the first 3,000 updates (weights 4:2:1, decaying to next-token only) gives a better early representation. CE per update improves without changing throughput, so the target is reached at fewer updates than the baseline.
  - *H2 · Accelerated MTP.* Adding FP16 range-scaled matrix work raises throughput by about a third. Doubled peak rates (NorMuon 0.0016, AdamW 0.0012) keep CE per update at least as good. Together with H1, the target is reached sooner than with the baseline and with original MTP.
  - *H3 · Fast16.* FP16 execution with FP16 accumulation, fused Triton kernels and doubled rates speed up the unchanged next-token objective enough to reach the target well before the baseline's scheduled end.
- **Primary metric and exact success criterion:**
  - **Metric.** Primary elapsed seconds from training-process launch to the saved checkpoint of the first scheduled validation with full-vocabulary next-token CE ≤ **3.0082439556717873**. The validation set is the frozen 128 × 2,048 set, scored in BF16 with batch 20.
  - **Success.** A candidate succeeds if it reaches the target in less primary time than the matched reference baseline on the same GPU. If the baseline misses the target within its 18,310 updates, a candidate that reaches it succeeds and the baseline is reported as *not reached*.
  - **Reporting rules.** The preceding scheduled evaluation is reported, no crossing is interpolated, and the frozen evaluator must reproduce the trainer's CE within 1e-3.
- **Control and treatment:**
  - **Control.** The unchanged MiniPLE baseline recipe, with a patch that only sets the course target and stops at the first qualifying validation.
  - **Treatments.** Original MTP and accelerated MTP, each patched to the same reference schedule (`--matched-schedule`), and Fast16.
  - **Held fixed.** Canonical training bytes and order, seed 1337, batch geometry 20 × 4 × 2,048, 18,310-update schedule (62 warmup updates, constant rates to update 12,817, linear decay), candidate schedule (10,240 → 14,336 at update 10,437 → all 32,768 at 12,817), validation grid, evaluator, 350 W power limit and cold compiler caches.
  - **Same physical GPU.** The control and both MTP candidates run back to back on one RTX 3090. Fast16 ran earlier on another RTX 3090 with the same schedule and rule.
- **Parameters:** 146,496,016 total, trainable, active per token and deployed for every run. Auxiliary parameters: 0, because MTP reuses the tied output head. Expected peak VRAM: about 19.2–19.7 GiB allocated, from earlier runs.
- **Starting seed or checkpoint:** seed 1337, random initialization, no inherited training.
- **Data:**
  - **Sources.** Ultra-FineWeb `02c85641` (English L2) and Ultra-FineWeb-L3 `bc3b1ba9` (English QA and multi-style synthetic), with the frozen tokenizer and validation set.
  - **Preparation.** Prepared once by the suite and checked against the course canonical hashes (`baselines/3b/data.sha256`).
  - **Mixture and exposure.** Unchanged course mixture, no repeated exposure.
- **Training budget, evaluation grid and schedule:**
  - **Budget.** At most 2,999,910,400 tokens (18,310 updates).
  - **Validation.** Every 40,960,000 tokens.
  - **Rates.** The course WSD schedule above, at each recipe's own peak rates.
  - **MTP accounting.** Auxiliary MTP targets are logged separately and are not counted as tokens.
- **GPU and compute:**
  - **Hardware.** One rented RTX 3090, power limit 345–355 W.
  - **Estimate.** About 34 hours for the three-run suite if every run went to its endpoint; Fast16 about 7.5 hours.
  - **Project total.** Not available. The ledgers account for 95.14 GPU-host hours of MTP development and 30.79 hours for the suite. The Fast16 development rows are partly unrecorded.
- **Pilot, correctness check and ablation:**
  - **Correctness.** The repository tests (MiniPLE, both MTP objectives, FP16 handling, schedules) and the patch tests run on the GPU first.
  - **Pilots.** A 250-update pilot gates each full run (compile, sampled updates, one validation, one checkpoint write).
  - **Ablations.**
    - Original MTP against the baseline tests the training target together with NorMuon (same execution and rates; the baseline uses Muon). The exploratory pair original MTP against its NorMuon single-token control isolates the objective.
    - Accelerated MTP against original MTP isolates FP16 execution plus doubled rates, changed together.
    - Fast16 against the baseline tests execution plus rates without MTP, on a different GPU.
- **Stopping conditions and target checkpoint:** `--stop-on-target` writes `target.pt` and `partial_<update>.pt` at the first qualifying validation, then stops. A run that misses the target ends at update 18,310 and is scored and reported at `final_l3_mix.pt` as *not reached*.
- **Final evaluation / test plan:**
  - Frozen CE recomputed from each submission checkpoint.
  - The four zero-shot tasks without `--limit`: HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge `acc_norm`.
  - No instructor-held-out test set exists, so all claims are development-set results from one seed.
- **Primary references and code revisions:**
  - **Starting code.** The [MiniPLE challenge](https://github.com/spindro/miniple-challenge) v1.0.2 code, and v1.1.0 for Fast16 and the current target.
  - **Snapshots.** Published at `ee247630` (baseline), `0f486f83` (original MTP), `55c04380` (accelerated MTP) and `71b8f198` (Fast16).
  - **Sampled softmax.** Shared negatives credit [modded-nanogpt PR 360](https://github.com/KellerJordan/modded-nanogpt/pull/360).
  - **Evaluation.** [lm-evaluation-harness `d6de8164`](https://github.com/EleutherAI/lm-evaluation-harness/tree/d6de81643928d653435c431bae19945d41d32520).
  - **MTP design.** The shared-head temporary MTP objective is our own design ([implementation](03-Original-MTP/src/future_supervision.py)). It adds no heads and differs from the Soft-MTP method in the course reading guide.
- **Known risks or uncertainties:**
  - One seed per run.
  - The target margin is small compared with the baseline's expected endpoint.
  - FP16 overflow and loss-scale instability.
  - Fast16's timing is not matched to the suite GPU.
  - The public validation set has been used for development decisions.

## Experiment ledger

Outcome columns were filled in after the runs. Full records: [reference-suite ledger](resources/reference-runs/LEDGER.md), [Fast16 ledger](04-Fast16/LEDGER.md) (rows 87–88), [original MTP ledger](03-Original-MTP/LEDGER.md), [accelerated MTP ledger](02-Accelerated-MTP/LEDGER.md).

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| control · [reference baseline](05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/) | Unchanged recipe, stop on target | 1337 | 2,999,910,400 | 10.69 | **Not reached**: 3.009984 at update 18,310, 10:41:04 | Report endpoint as not reached |
| candidate · [reference original MTP](05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m/) | H1: temporary MTP | 1337 | 2,949,120,000 | 10.56 | **Reached** at update 18,000: 3.003684 in 10:33:21 (preceding 3.009226) | Submit `target.pt` |
| candidate · [reference accelerated MTP](05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/) | H2: MTP + FP16 + doubled rates | 1337 | 2,867,200,000 | 7.67 | **Reached** at update 17,500: 3.002041 in 7:39:53 (preceding 3.010061) | Submit `target.pt` |
| candidate · [Fast16](04-Fast16/) | H3: FP16 execution + doubled rates, different GPU | 1337 | 2,908,160,000 | 7.28 | **Reached** at update 17,750: 3.002137 in 7:17:06 (preceding 3.008384); timing not matched | Submit target checkpoint |
| pilots ×3 | 250-update gates | 1337 | 40,960,000 each | 0.62 total | All passed | Start full runs |

GPU-hours of the training rows are step wall times from the suite record and Fast16's primary timer. Evaluation, data preparation and earlier development are not included.

## Demonstrations

Each model has a demonstration with its hypothesis, one reproducible evaluation and one failure case: [baseline](01-Baseline-MiniPLE/DEMONSTRATION.md) · [accelerated MTP](02-Accelerated-MTP/DEMONSTRATION.md) · [original MTP](03-Original-MTP/DEMONSTRATION.md) · [Fast16](04-Fast16/DEMONSTRATION.md).
