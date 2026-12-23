# Reference-suite ledger

[Project](../../README.md) · [Report](../../REPORT.md#results) · [Suite plan and step times](../../reference/track-c-suite-logs/suite.json) · [Suite summary](../../reference/track-c-suite-logs/matched_summary.json)

Every step of the suite `rtx3090_matched_all`, which trained the reference baseline (`01-Baseline-MiniPLE`), reference original MTP (`02-Original-MTP`) and reference accelerated MTP (`03-Accelerated-MTP`). All steps ran on one rented NVIDIA GeForce RTX 3090 with a 350 W power limit, in the order listed. Times are wall-clock durations of each step from the [suite record](../../reference/track-c-suite-logs/suite.json). The plan, the three patches and the tests were committed in development revisions `77e36f8` and `9a8f8c9` on 15 December 2026, before the suite started at 13:05 CET. Fast16 (`04-Fast16`), the fourth reference run, is recorded in [its own ledger](../../04-Fast16/results/LEDGER.md), rows 87 and 88.

| # | Start (UTC) | Step | Purpose | Duration | Result | Decision |
|--:|:--|:--|:--|--:|:--|:--|
| R1 | 2026-12-15 12:05 | `gpu_unit_tests` | Repository tests on the RTX 3090 | 9 s | 25 tests passed ([log](../../reference/track-c-suite-logs/gpu-unit-tests.txt)) | continue |
| R2 | 2026-12-15 12:05 | `development_tests` | Patch, plan and report tests on the RTX 3090 | 17 s | passed | continue |
| R3 | 2026-12-15 12:05 | `materialize` | Copy each published snapshot, check digests, apply its patch | <1 s | three sources materialized ([record](../../reference/track-c-suite-logs/materialized.json)) | continue |
| R4 | 2026-12-15 12:05 | `prepare_data` | Prepare the 3B corpus and check it | 1:00:19 | all training streams, tokenizer and validation match; metadata file differs ([record](../../reference/track-c-suite-logs/data-verify.json)) | continue |
| R5 | 2026-12-15 13:06 | `pilot_baseline` | 250-update pilot: compile, sampled updates, one validation, one checkpoint write | 13:27 | CE 5.436941 at update 250; 82,185 tokens/s; 19.16 GiB peak | start the full run |
| R6 | 2026-12-15 13:19 | `pilot_original-mtp` | Same pilot | 13:52 | CE 5.624568; 82,197 tokens/s; 19.25 GiB | start the full run |
| R7 | 2026-12-15 13:33 | `pilot_accelerated-mtp` | Same pilot | 9:40 | CE 5.147999; 108,936 tokens/s; 19.71 GiB | start the full run |
| R8 | 2026-12-15 13:43 | `train_baseline` | Full run, stop at the first scheduled validation ≤ 3.008244 | 10:41:24 | **not reached**: 3.009984 at update 18,310 | evaluate the endpoint |
| R9 | 2026-12-16 00:24 | `train_original-mtp` | Same rule | 10:33:41 | **reached** at update 18,000: 3.003684 (preceding 3.009226) | evaluate `target.pt` |
| R10 | 2026-12-16 10:58 | `train_accelerated-mtp` | Same rule | 7:40:07 | **reached** at update 17,500: 3.002041 (preceding 3.010061) | evaluate `target.pt` |
| R11 | 2026-12-16 18:38 | `install_eval_harness` | Pinned harness, PyTorch unchanged | 48 s | installed ([record](../../reference/track-c-suite-logs/harness.json)) | continue |
| R12 | 2026-12-16 18:39 | `eval_baseline` | Frozen CE and four zero-shot tasks | 4:55 | CE reproduced exactly; 33.19 / 64.04 / 53.75 / 25.26 | report |
| R13 | 2026-12-16 18:43 | `eval_original-mtp` | Same | 4:28 | CE reproduced exactly; 33.11 / 64.91 / 54.04 / 25.26 | report |
| R14 | 2026-12-16 18:48 | `eval_accelerated-mtp` | Same | 4:30 | CE reproduced exactly; 33.30 / 65.23 / 53.75 / 26.28 | report |
| R15 | 2026-12-16 18:52 | `report` | Gates and summary | <1 s | all gates PASS ([summary](../../reference/track-c-suite-logs/matched_summary.json)) | publish |

No step failed and no run was interrupted, resumed or replayed. Pilot checkpoints were discarded. The training-step durations include the launcher's preflight around each run. The timing results use the trainer's primary clock, recorded in each run's `results/target.json`.

## Compute

The suite ran for **30.79 GPU-hours** on one RTX 3090, from the first test to the report. Training took 28.92 hours, data preparation 1.01 hours, the pilots 0.62 hours and the evaluations 0.24 hours. The total compute of the project across all ledgers is not available.
