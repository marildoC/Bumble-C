# Matched-schedule suite

[Development](../) · [Arms](arms.json) · [Suites](suites/) · [Patches](patches/) · [Fast16](../../04-Fast16/)

This suite reruns the final MiniPLE baseline, Original MTP and Accelerated MTP recipes on the schedule of [Fast16](../../04-Fast16/). It applies the course stopping rule: training stops at the first scheduled validation with CE ≤ **3.0082439556717873**. Each run is labelled *reached* or *not reached* on the same footing as Fast16. The baseline arm is the matched Track C reference.

## What changes

The [published snapshots](../../01-Baseline-MiniPLE/) stay untouched. On the GPU, each arm copies its snapshot, checks the published digests and applies one patch. Without the new flags, the patched code behaves like the published code.

| Arm | Snapshot | Peak rates (AdamW / Muon) | Schedule change | Stop |
|:--|:--|:--|:--|:--|
| MiniPLE baseline | [01](../../01-Baseline-MiniPLE/) | 6e-4 / 8e-4 | none, the reference schedule is Fast16's | `--stop-on-target` |
| Original MTP | [03](../../03-Original-MTP/) | 6e-4 / 8e-4, NorMuon | `--matched-schedule` replaces the 9,250-update square-root cooldown | `--stop-on-target` |
| Accelerated MTP | [02](../../02-Accelerated-MTP/) | 1.2e-3 / 1.6e-3, NorMuon | `--matched-schedule` replaces the three-stage 72% schedule | `--stop-on-target` |

All arms share the reference schedule. Warmup takes 62 updates and the rate stays constant through update 12,817, then decays linearly to zero at 18,310. Sampled softmax uses 10,240 candidates, then 14,336 from update 10,437 and the full vocabulary from 12,817. Validation runs every 40,960,000 tokens. Data order, mixture boundaries, seed 1337, batch geometry and precision follow each published recipe. Temporary MTP still ends at update 3,000. Accelerated MTP keeps its doubled peak rates, the same as Fast16's, but no longer drops them to 72%, which belonged to its shortened schedule.

The patches make five changes:

- **Target.** Each `track_c.py` uses the current course target. The snapshots used 3.0081611946225166 from upstream v1.0.2.
- **`--stop-on-target`.** The run publishes `target.pt` and `partial_<update>.pt` at the first qualifying scheduled validation, then stops.
- **`--matched-schedule`.** The MTP trainers keep the reference horizon and decay linearly. They skip the preflight receipts, the update-6,000 learning gate, the paired window and the clock budget. Accelerated MTP keeps its numerical-health and gradient-clipping stops.
- **Launchers.** The published MTP launchers kill training after the original study's time budget of about 5.8–6.1 hours. In matched mode they do not.
- **Instrumentation.** Each snapshot's Track C launcher still starts the primary clock at process launch. It uses fresh compiler caches and records the source, environment, exit time and token-exposure journal of every process segment.

## Suites

| Plan | Arms | Estimated time | Use |
|:--|:--|--:|:--|
| [rtx3090_matched_smoke](suites/rtx3090_matched_smoke.json) | all, 250-update pilots | ~2.5 h | Check the whole path, evaluations included, before a long rental |
| [rtx3090_matched_all](suites/rtx3090_matched_all.json) | all three, one GPU | ~34 h | Main comparison: every arm on the same physical GPU |
| [rtx3090_matched_baseline](suites/rtx3090_matched_baseline.json) | baseline | ~13 h | One arm per rental |
| [rtx3090_matched_original_mtp](suites/rtx3090_matched_original_mtp.json) | Original MTP | ~13 h | One arm per rental |
| [rtx3090_matched_accelerated_mtp](suites/rtx3090_matched_accelerated_mtp.json) | Accelerated MTP | ~10.5 h | One arm per rental |

The times assume every arm runs to its endpoint. A run that reaches the target stops early. Every plan runs the repository and suite tests on the RTX 3090 first. It then prepares the corpus once and checks it against [the digests of the published runs](../../resources/track_c_manifest.json). A 250-update pilot gates each full run. After training, the plan installs the pinned evaluation harness and scores each arm's submission checkpoint. That is `target.pt` when reached, otherwise the endpoint. The scoring covers the frozen CE (BF16, batch 20) and the four zero-shot tasks (batch 8, no limit). Plans require an RTX 3090 with a 345–355 W power limit, like Fast16.

## Running

From the repository root, on a clean committed tree. Set `VAST_API_KEY` in `.env` and register the public key of `VAST_SSH_KEY_PATH` with the Vast.ai account. Plan for about 160 GB of disk for the full plan. At $0.25/h the full plan costs roughly $8.5, and some hosts add charges for network traffic.

```bash
python3 development/runner/vast.py search --max-price 0.30 --disk-gb 160
python3 development/runner/vast.py run-suite development/matched-schedule/suites/rtx3090_matched_smoke.json --dry-run
python3 development/runner/vast.py run-suite development/matched-schedule/suites/rtx3090_matched_smoke.json --max-price 0.30
python3 development/runner/vast.py run-suite development/matched-schedule/suites/rtx3090_matched_all.json --max-price 0.30
cat runs/rtx3090_matched_all/MATCHED_REPORT.md
```

The launcher checks the GPU model and power limit before installing anything. It streams the log, downloads `runs/<suite>/` and destroys the instance, also after a failure or Ctrl-C. If the local process dies, list and destroy instances with `vast.py instances` and `vast.py destroy`. On an allocated machine, run `development/runner/run_suite.py PLAN` directly.

## Saved data

Each step writes to `runs/<suite>/<step>/` with its log. A training step keeps the run directory `run/`:

- `metrics.jsonl`: every training window, validation, checkpoint and finish event, with the primary clock.
- `segments/<id>/`: `environment.json` (GPU, packages, command, corpus), `source.tar.gz`, `exit.json`, `training-exposures.tsv` (MTP auxiliary targets) and hard links to each published checkpoint.
- Checkpoints: `target.pt`, `partial_<update>.pt` or `final_l3_mix.pt`, `mix_start.pt` (update 9,155) and `stage1_end.pt` (12,817). The MTP arms also save `milestone_3000.pt` and `milestone_6000.pt`. These states support later ablations from the corpus and cooldown boundaries.
- `run_summary.json`: target status, qualifying and preceding validations, both timers, peak memory and steady throughput.

Evaluation steps write `checkpoint.json` (file and SHA-256), `frozen-validation.json` and `benchmarks.json`. The `report` step writes `MATCHED_REPORT.md` and `matched_summary.json`. Its gates require the frozen evaluator to reproduce the trainer's CE within 1e-3, complete zero-shot runs on the evaluated checkpoint, and finished training. The download skips only the rolling `latest.pt` and compiler caches. Expect about 25 GB with the full plan.

## Comparability

The combined plan runs the three arms on one physical GPU with cold compiler caches. Fast16 ran on a different rented RTX 3090 at the same 350 W limit. Its report row is a reference, not part of the matched set. Thread settings follow each published run, with four Inductor compile threads where Fast16 used eight. One seed per arm makes every comparison preliminary.
