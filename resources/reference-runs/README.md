# Reference runs

[Project](../../) · [Comparison](../../05-All-Experiments/) · [Suite report](MATCHED_REPORT.md) · [Suite summary](matched_summary.json)

The four reference runs train the baseline, Fast16, original MTP and accelerated MTP recipes from scratch on one schedule, with one stopping rule. The schedule is the 18,310-update schedule of the MiniPLE baseline. Each run stops at the first scheduled validation at or below the course target of 3.0082439556717873, the reference loss of upstream release v1.1.0. A run that misses the target reports its endpoint. All four use an RTX 3090 with a 350 W power limit and the same evaluation protocol.

| Run | Target | Update | CE | Time | HellaSwag | PIQA | ARC-E | ARC-C |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| [Fast16](../../04-Fast16/) | reached | 17,750 | 3.002137 | 7:17:06 | 33.64 | 63.98 | 53.87 | 25.34 |
| [Reference accelerated MTP](../../05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/) | reached | 17,500 | 3.002041 | 7:39:53 | 33.30 | 65.23 | 53.75 | 26.28 |
| [Reference original MTP](../../05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m/) | reached | 18,000 | 3.003684 | 10:33:21 | 33.11 | 64.91 | 54.04 | 25.26 |
| [Reference baseline](../../05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/) | not reached | 18,310 | 3.009984 | 10:41:04 | 33.19 | 64.04 | 53.75 | 25.26 |

Fast16 ran first, on its own rented RTX 3090. Its records are in [its folder](../../04-Fast16/). The other three ran later as the suite `rtx3090_matched_all`, one after another on a second rented RTX 3090, with cold compiler caches and one prepared corpus. The suite took about 31 hours. Its [report](MATCHED_REPORT.md) lists Fast16 as a separate-instance reference row.

## Procedure of the suite

1. The repository tests ran on the GPU ([log](gpu-unit-tests.txt)).
2. Each run copied its published snapshot, checked its digests and applied one patch ([record](materialized.json)). The patches are stored with each run as `configs/matched-schedule.patch`. They set the course target, add `--stop-on-target` and, for MTP, add `--matched-schedule`, which replaces the shortened MTP schedules with the reference one.
3. The 3B corpus was prepared once. Its training streams, tokenizer and validation bytes matched the digests of the published runs. The metadata file differs, as for Fast16 ([verification](data-verify.json)).
4. A 250-update pilot preceded each full run.
5. After training, the pinned evaluation harness was installed without changing PyTorch ([record](harness.json)). Each run's submission checkpoint was scored: `target.pt` when the target was reached, otherwise the endpoint. Scoring covered the frozen CE (BF16, batch 20) and the four zero-shot tasks (batch 8, no limit).
6. The report gates required the frozen evaluator to reproduce the trainer's CE within 1e-3, complete zero-shot runs on the evaluated checkpoint and finished training. All three runs passed.

The [suite plan](suite.json) records every step with its start and end time and GPU temperature. The launcher that rented the machine is not part of this repository. The GPU identifier is removed from the published records.

## Comparability

The three suite runs share the GPU, corpus preparation and compiler state. All four reference runs share the schedule, stopping rule, data order, seed 1337, power limit and evaluation. Each uses the batch geometry, precision and peak rates of its published recipe. The suite used four Inductor compile threads and Fast16 eight. Comparisons between Fast16 and the suite runs also include the difference between two physical GPUs. One seed per run makes every comparison preliminary.
