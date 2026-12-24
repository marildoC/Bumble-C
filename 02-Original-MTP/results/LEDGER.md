# Original MTP · Experiment ledger


**Track C · Historical result · Target not reached.** The current course target is **CE ≤ 3.0082439556717873**. Original MTP finished at **3.084107 CE** after **9,250 updates** in **5:46:48**. No scheduled validation qualified. The time shown runs through the final save. Time to target is undefined.

## 1. Establishing the MiniPLE baseline

We first trained MiniPLE from scratch on one RTX 3090. Its 18-block dense decoder used a single output head to predict the next token at each position. After 18,310 updates and nearly three billion training tokens, it reached **3.009509 validation cross-entropy (CE) in 11:29:14**.

We wanted to find out how much of that performance we could recover in roughly half the time. We kept the decoder and all 146,496,016 parameters unchanged.

## 2. Completing a shorter single-token run

Halfway through training, MiniPLE was still using its peak learning rates. Its 5,493-update linear cooldown began only at update 12,818. For a shorter run, we wanted to give the model a complete cooldown within the available time. We first tested a change to the optimizer, then built the shorter schedule around that checkpoint.

We replaced Muon with NorMuon for the hidden weight matrices. NorMuon balances the updates across rows while preserving the overall size of each matrix update. AdamW continued to update the embeddings and normalization parameters. We kept both peak rates at their original values, 0.0008 for NorMuon and 0.0006 for AdamW. At update 6,000, NorMuon reached **3.330167 CE**, compared with **3.333985** for MiniPLE at the same point. We retained NorMuon for the subsequent comparisons.

Starting at update 6,001, we switched from 10,240 candidate tokens to all 32,768 vocabulary entries. We reduced both learning rates to zero over 2,750 updates using a square-root schedule. This brought the run to **3.101557 CE in 5:38:31** at update 8,750. We used this result as our short single-token reference.

## 3. Introducing temporary multi-token prediction (MTP)

We next asked whether each training position could teach the decoder more during the first part of training. We started a new run from scratch and used the existing output distribution to score the next three tokens with initial weights of 4:2:1. We excluded auxiliary targets that crossed a document or sequence boundary and normalized the remaining weights.

We gradually reduced the third token’s weight to zero by update 1,500 and the second token’s weight to zero by update 3,000. The model then trained exclusively on next-token prediction for 6,250 updates. Inference still used the original output head.

We also allowed 500 more updates before cooldown. At update 6,501, we switched to the full vocabulary and began the same 2,750-update cooldown. Original MTP finished at **3.084107 CE in 5:46:48**, an improvement of **0.017450 CE** over the short single-token run. Because we had changed both the supervision and the schedule, we needed one more comparison to separate their contributions.

## 4. Measuring the contribution of the extra targets

We returned to the single-token checkpoint at update 6,000 and continued it on the same schedule as Original MTP. Both models used the same optimizer, data order and cooldown over 9,250 updates. The control used next-token prediction throughout and finished at **3.093945 CE**.

Comparing the two single-token runs showed that the longer schedule improved CE by **0.007612**. Comparing Original MTP with the matched control showed a further **0.009838** improvement at exactly the same token count. Original MTP led at all 26 scheduled validations from update 3,000 through 9,250. The advantage persisted after the auxiliary targets disappeared.

## Measurement protocol

All training runs used seed **1337** and one RTX 3090 with 24 GiB. Unless a row states otherwise, each update consumed 163,840 ordinary positions (four microbatches of 20 sequences × 2,048 tokens). We used the reconstructed MiniPLE corpus in its original order. The shared validation window contains 128 sequences of 2,048 positions. We scored ordinary next-token CE across all 32,768 vocabulary entries in BF16 with batch size 20. Lower CE is better.

The original challenge code used the older course threshold of 3.0081611946225166. We checked the recorded validations against the current threshold above. **Target not reached** applies to every scored historical training run in this ledger. A failed launch, a diagnostic or an off-grid check has no eligible crossing. The supplied instructor reference, Fast16 and the separate 350 W matched-schedule runs are outside this history.

## Chronological run ledger

Dates refer to December 2026 in UTC. A training row gives the start date, power limit in watts where recorded, newly charged positions and the terminal update and CE. Rows with a letter suffix give additional checks or attempts. Diagnostic dates identify the study day. A dash means the setting was unavailable or inapplicable. **NR** means no reliable measurement. **Incl.** means the time is included in another row.

The GPU-hour column charges new work only. An inclusive study charge can cover the training process, preflights and endpoint scoring where the archived report grouped them. A resumed run inherits its earlier computation, and a replay consumes new tokens. Fixed-weight checks have zero training tokens even when they read examples. The last table instead gives cumulative tokens and elapsed time for each complete training path.

The **H** rows cover the MiniPLE baseline, architecture comparisons, Original MTP and related studies. They also appear in the accelerated ledger so that either history can be read independently. Count them only once across the project.

### 6–8 December · Baseline, schedule and optimizer

| ID | Day | Run | Change or setting | W | New tokens | GPU-h | Update · CE or status | Decision |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| H01 | 06 | Launch check | Scratch · 10 updates | 300 | 1,638,400 | 0.09639 | 10 · 10.335173 off grid | Verify the save and reload. |
| H02 | 06 | Stock timing | Stock trainer · 90 updates | 300 | 14,745,600 | Incl. | 90 · 6.505509 off grid | Timed together with H03. |
| H03 | 06 | Instrumented timing | Track C timer · 90 updates | 300 | 14,745,600 | 0.27417 | 90 · 6.505463 off grid | Compare H02 and H03 at equal work. |
| H04 | 06 | Recovery check | Resume H03 at 90 | 300 | 26,214,400 | 0.18611 | 250 · 5.439467 | Frozen reload agreed with online CE. |
| H05 | 06 | Repeat timing | Second stock run | 300 | 14,745,600 | 0.13917 | 90 · 6.505658 off grid | Measure timing variability. |
| H06 | 06 | Paired reload | Frozen scoring of H02 and H03 | 300 | 0 | 0.00385 | Diagnostic only | Retain the instrumented launcher. |
| H07 | 07 | MiniPLE baseline | Muon + AdamW · linear cooldown | 300 | 2,999,910,400 | 11.48910 | 18,310 · 3.009509 | Use as the local full-budget reference. |
| H08 | 07 | Baseline evaluation | Four zero-shot tasks | — | 0 | 0.06774 | All four scored | Keep independent of training time. |
| H09 | 07 | Square-root cooldown | Resume H07 at 12,817 · change decay shape | 300 | 899,973,120 | 3.88566 | 18,310 · 3.008457 (best 3.008440 at 18,250) | Small improvement over H07. Retain the shape for shorter runs. |
| H10 | 07 | Earlier vocabulary widening | Resume H07 at 9,155 · enlarge candidate set | 300 | 302,284,800 | 1.23283 | 11,000 · 3.208907 (best 3.208646 at 10,500) | Stop after the screen. No sustained gain. |
| H10a | 08 | NorMuon CUDA check | Compiled direction check | — | 0 | 0.00269 | Failed · numerical tolerance | Inspect row scaling before training. |
| H10b | 08 | NorMuon recheck | Compiled direction check | — | 0 | 0.00271 | Passed | Proceed with a bounded screen. |
| H11 | 08 | NorMuon | Balance matrix rows · scratch | 300 | 491,520,000 | 1.87500 | 3,000 · 3.473090 | Continue through 6,000. |
| H12 | 08 | NorMuon continuation | Resume H11 at 3,000 | 300 | 491,520,000 | 1.86385 | 6,000 · 3.330167 | Retain for the short dense comparison. |
| H13 | 08 | Middle stride 4 | Reduce middle-block update frequency | 300 | 2,999,910,400 | 7.55482 | 18,310 · 3.149637 | Faster execution, higher CE. Restore token-level states. |

### 9–11 December · Architecture and training efficiency

| ID | Day | Run | Change or setting | W | New tokens | GPU-h | Update · CE or status | Decision |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| H14 | 09 | Width 384 · first launch | N-grams and narrower layers | 300 | 163,840 | 0.11104 | Failed · first Muon step | Fix the compiler limit and charge the consumed batch. |
| H15 | 09 | Width 384 · n-grams | Restart at zero with prior exposure charged | 300 | 2,999,746,560 | 7.03350 | 18,309 · 3.090507 | Stop at exposure cap. Test context exchange. |
| H15a | 09 | Routed FFN launcher | `preflight.sh` | — | 0 | 0 | Failed before GPU use | Replace missing external timer. |
| H16 | 09 | Routed FFN preflight 1 | 16 experts · top 4 | — | NR | 0.01644 | Failed · stride assertion | Correct the layout check. |
| H17 | 09 | Routed FFN preflight 2 | 16 experts · top 4 | — | NR | 0.07612 | Gate not passed | Recheck the kernel and timing. |
| H18 | 09 | Routed FFN preflight 3 | 16 experts · top 4 | 300 | NR | 0.10942 | Preflight complete | Proceed with a bounded run. |
| H19 | 09 | Routed FFN | 16 experts · top 4 | 300 | 2,867,200,000 | 8.50756 | 17,500 · 3.067212 | Time budget stop. Faster updates did not offset slower learning per token. |
| H20 | 10 | Width 384 · exchange | H15 at 9,155 · add cross-block reads | 300 | 1,499,791,360 | 4.00248 | 18,309 · 3.088946 | Small CE gain over H15. Stop at exposure cap. |
| H20a | 10 | Multirate preflight | `multirate_preflight.py` | 300 | NR | Incl. | Timing passed | Proceed to H21. 484.873 s included there. |
| H21 | 10 | Multirate copy | Mix update rates and a copy path | 300 | 2,293,760,000 | 5.02099 | 14,000 · 3.223471 | Learning gate stopped the run at 14,000. |
| H21a | 11 | Word assignment · CPU | Initial checkpoint study | CPU | 0 | 0 | Interrupted | Use the completed GPU assessment. |
| H22 | 11 | Whole-row assignment | Frozen checkpoints · `da83829` | 300 | 0 | 0.00543 | Later context affects selection | Restrict matching to the prefix. |
| H23 | 11 | Prefix assignment | Frozen checkpoints · `28b5f01` | 300 | 0 | 0.00521 | No promotion | Skip a full run. |
| H24 | 11 | Short dense | H12 at 6,000 · 2,750 full-head updates | 310 | 450,560,000 | 2.01775 | 8,750 · 3.101557 | Adopt as the short single-token reference. |
| H24a | 11 | Gradient diagnostic | Full comparison | 310 | 0 | Incl. | Failed · GPU out of memory | Slice the computation. 5.814 s in H24. |
| H24b | 11 | Gradient diagnostic · retry | Sliced comparison | 310 | 0 | Incl. | Completed | Test earlier full softmax. 125.199 s in H24. |
| H25 | 11 | Early full vocabulary | H11 at 3,000 · switch to all tokens early | 310 | 942,080,000 | 4.05331 | 8,750 · 3.101658 | Slower than H24 with comparable CE. Keep sampled training. |
| H26 | 11 | Split batch · first launch | H11 · increase update frequency | 310 | 20,643,840 | 0.16280 | Failed · recompile limit | Repair compiler limit and restart from H11. |
| H27 | 11 | Split batch | H11 · two smaller steps at 0.7071× | 310 | 40,960,000 | 0.25030 | 3,250 · 3.465235 | Keep the original cadence. |
| H28 | 11 | Higher rate | H11 · one step at 1.4142× | 310 | 40,960,000 | 0.25349 | 3,250 · 3.465648 | Keep the original cadence. |
| H29 | 11 | Cadence rescoring | Independent reload and panel | — | 0 | 0.00531 | Control 3.459472 | Neither treatment improved CE. |

The first width-384 launch consumed 163,840 positions before the compiler stopped it. The retry and its context-exchange continuation therefore reached the 2,999,910,400-position cap at update 18,309. The failed cadence run includes 20,480,000 completed and 163,840 rejected positions. Both subsequent arms restarted from the same 3,000-update checkpoint.

### 11–12 December · Objective design and Original MTP

| ID | Day | Run | Change or setting | W | New tokens | GPU-h | Update · CE or status | Decision |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| H30 | 11 | Curvature launcher | `d5097ed` · bash attempt-0-timer/screen.sh | — | 0 | 0 | Failed before GPU use | Replace missing timer. |
| H31 | 11 | Curvature calibration | `d5097ed` · bash screen.sh | 310 | 0 | 0.13043 | Grid fit | Confirm interpolation. |
| H32 | 11 | Curvature confirmation | `f985c1b` · bash refined.sh | 310 | 0 | 0.03806 | Directional effect repeated | Check after a common finish. |
| H33 | 11 | Curvature transfer | `7dc97f7` · bash transfer.sh | 310 | 0 | 0.18394 | No sustained CE gain | Keep scalar updates. |
| H34 | 11 | Passage readout | `5cc068e` · bash run.sh | — | 0 | 0.01946 | Subtraction selected | Confirm on new passages. |
| H35 | 11 | Two coefficients | `0c56566` · bash geometry.sh | — | 0 | 0.00728 | Gain 0.000307 | Below 0.010 criterion. |
| H36 | 11 | Panel selection | `0c56566` · panel selection | — | 0 | 0 | 231 of 256 rows | Expand the source range before testing. |
| H37 | 11 | MTP preflight | `140cdac` · cold execution | 310 | 3,276,800 | 0.13061 | Timing passed | Confirm projected runtime. |
| H38 | 11 | MTP timing confirmation | `038d205` · final cost check | 310 | 2,621,440 | 0.03589 | Timing passed | Train for 9,250 updates. |
| H39 | 11 | **Original MTP** | Scratch · 4:2:1 on one head | 310 | 1,515,520,000 | 5.85161 | 9,250 · 3.084107 | Complete the matched single-token control. |
| H40 | 12 | Matched dense control | H12 · same schedule as H39 | 310 | 532,480,000 | 2.30587 | 9,250 · 3.093945 | Retain temporary MTP. Gain 0.009838 CE. |
| H41 | 12 | Paired passage check | 256 additional passages | 310 | 0 | 0.03045 | MTP wins 190/256 | Check transfer beyond the fixed window. |

### 12–13 December · Follow-up comparisons

| ID | Day | Run | Change or setting | W | New tokens | GPU-h | Update · CE or status | Decision |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| H42 | 12 | Token-family map | `study.py map` | — | 0 | 0.00858 | Diagnostic only | Measure context use. |
| H43 | 12 | Context reset | `study.py score` | — | 0 | 0.01905 | Diagnostic only | Check local directions. |
| H44 | 12 | Directional derivatives | `directions.py` | — | 0 | 0.01952 | Diagnostic only | Test rival losses. |
| H45 | 12 | Full-support rivals | `contrast.py` | — | 0 | 0.03224 | Diagnostic only | Restrict to sampled support. |
| H46 | 12 | Matched rivals | `contrast.py --in-support` | — | 0 | 0.02690 | Diagnostic only | Retain the original objective. |
| H47 | 12 | Preceding-token proposal | `local_proposal.py` | CPU | 0 | 0 | Diagnostic only | No new backbone training. |
| H48 | 12 | Conditional timing | Conditional values | 310 | 4,915,200 | 0.13444 | 235,520 conditional events | Share the graph. |
| H49 | 12 | Shared graph | Conditional values | 310 | 5,242,880 | 0.16028 | 163,840 conditional events | Check gradients before training. |
| H50 | 12 | Unfused gradient check | Conditional values | 310 | 0 | 0.00190 | Failed · GPU out of memory | Use matched kernels. |
| H51 | 12 | Matched gradient check | Conditional values | 310 | 0 | 0.00306 | Completed | Proceed from H39 at 3,000. |
| H52 | 12 | Conditional values | H39 at 3,000 · conditional targets | 310 | 573,440,000 | 2.25615 | 6,500 · 3.306966 | Stop at 6,500 under the learning rule. |
| H53 | 12 | Conditional evaluation | Frozen reload, tasks and resets | 310 | 0 | 0.08267 | Scored | Keep the simpler objective. |
| H54 | 12 | CPU objective checks | Horizon ratios, pooling and shared-trunk probes | CPU | 0 | 0 | Read-only FP32 | Test complementary supervision. |
| H55 | 12 | Complementary preflight | `48eef5d` · timing and math | 310 | 3,276,800 | 0.16137 | Completed | Train from scratch. |
| H56 | 12 | Complementary MTP | Shared trunk · complementary predictions | 310 | 1,515,520,000 | 5.91250 | 9,250 · 3.083027 | Small CE gain over H39 at a longer runtime. |
| H57 | 13 | Endpoint and panel | H56 checkpoint | 310 | 0 | 0.00434 | Scored | Evaluate the four tasks. |
| H58 | 13 | Zero-shot evaluation | H56 checkpoint | 310 | 0 | 0.06690 | Four tasks | Examine transfer. |
| H59 | 13 | Native pooling | H56 checkpoint | 310 | 0 | 0.01558 | Scored | Check scalar transfer. |
| H60 | 13 | Scalar transfer · first try | H56 checkpoint | 310 | 0 | 0.00087 | Failed · path argument | Correct the input path. |
| H61 | 13 | Scalar transfer · retry | H56 checkpoint | 310 | 0 | 0.01344 | Scored | Retain as a separate ablation. |

## Compute accounting

| Scope | Recorded seconds | GPU-host hours |
| --- | ---: | ---: |
| H01–H06 · launch, timing and restart checks | 2,518.860 | 0.69968 |
| H · 15 training studies, including associated work in their cost reports | 272,955.050 | 75.82085 |
| H · independent checks, diagnostics and timing outside those 15 reports | 5,177.095 | 1.43808 |
| **Shared historical work · H** | 280,651.004 | 77.95861 |

**Data preparation** took 7,710 seconds (2:08:30) on CPU and consumed **0 GPU-hours**. We prepared the corpus once. The figures above exclude that work, transfers, queueing and idle rental time.

One GPU-host hour means one hour of recorded activity on a host assigned one GPU. Process timers include setup and CPU work inside a measured run. We used the original timing phases for H01–H06 and the archived study reports, process exits and diagnostic receipts for later work. H02 and H03 share a 987-second timing phase charged to H03. H24 and H25 include their diagnostic retries and scoring. Hours use unrounded source times. These are accounted totals. Some supporting checks have no independent timer, so the exact rental total remains unknown.

The Original MTP comparison alone (H37–H41) accounts for **30,075.93 seconds or 8.35442 GPU-host hours**. That subtotal includes both timing checks, the scratch MTP run, the control continuation and endpoint scoring. The control inherited the first 6,000 updates from H11–H12. Their cost appears only in those earlier rows.

## Token accounting

Temporary MTP uses one distribution at each input position. The second and third labels add supervision and compute without adding positions to the training budget. We mask auxiliary targets across document and sequence boundaries. No additional corpus positions are read solely for these labels.

The table reports each run's cumulative exposure, including inherited events. Do not sum these rows across branches. H48 and H49 used 235,520 and 163,840 conditional events. H52 added 61,419,520 conditional events, distinct from its inherited second- and third-token labels.

| Run | Ordinary positions | Second token | Third token | Origin |
| --- | ---: | ---: | ---: | --- |
| H37 · preflight | 3,276,800 | 1,633,348 | 978,194 | Disposable timing work |
| H38 · timing | 2,621,440 | 1,305,972 | 814,694 | Disposable timing work |
| H39 · Original MTP | 1,515,520,000 | 489,707,143 | 244,361,269 | Scratch |
| H40 · matched control | 1,515,520,000 | 0 | 0 | Single-token control |
| H52 · conditional values | 1,064,960,000 | 489,707,143 | 244,361,269 | Both counts inherited from H39 at 3,000 |
| H55 · complementary pilot | 3,276,800 | 3,265,102 | 1,955,434 | Disposable timing work |
| H56 · complementary | 1,515,520,000 | 489,707,143 | 244,361,269 | Scratch |

## Reproducibility and checkpoint lineage

The principal runs used Python 3.12.3 and PyTorch 2.8.0+cu128. Revision identifiers refer to the training source at launch. A parent hash identifies the exact state used to resume a run. Saved hashes identify the retained historical artifact or the recorded checkpoint at that stage. Only selected checkpoints are distributed. A hash records identity even when the file is absent from the release.

Peak GPU memory uses the maximum allocated and reserved bytes reported by each training process, divided by 2³⁰. NR indicates that no reliable process peak was logged. Failed attempts can stop before reporting the full peak.

| ID | Development commit | Parent update | Save update | Peak GiB · allocated / reserved |
| --- | --- | ---: | ---: | ---: |
| H01 | `ee247630da` | Scratch | 10 | 19.16 / 19.21 |
| H02 | `ee247630da` | Scratch | 90 | NR |
| H03 | `ee247630da` | Scratch | 90 | 19.16 / 19.21 |
| H04 | `ee247630da` | 90 | 250 | 19.42 / 20.46 |
| H05 | `ee247630da` | Scratch | 90 | NR |
| H07 | `ee247630da` | Scratch | 18,310 | 19.25 / 20.15 |
| H09 | `a9a7f50322` | 12,817 | 18,310 | 19.48 / 20.59 |
| H10 | `365d41e0ce` | 9,155 | 11,000 | 19.42 / 20.44 |
| H11 | `93399b171f` | Scratch | 3,000 | 19.16 / 20.15 |
| H12 | `93399b171f` | 3,000 | 6,000 | 19.42 / 20.46 |
| H13 | `21f30cce15` | Scratch | 18,310 | 19.25 / 20.16 |
| H14 | `641686843e` | Scratch | No save | NR |
| H15 | `8972fcc2a8` | Restart | 18,309 | 13.63 / 14.71 |
| H19 | `6e5dc20be2` | Scratch | 17,500 | 12.32 / 12.49 |
| H20 | `0c03659829` | 9,155 | 18,309 | 14.07 / 15.14 |
| H21 | `9037f7d37c` | Scratch | 14,000 | 11.66 / 12.68 |
| H24 | `1925343563` | 6,000 | 8,750 | 19.48 / 20.59 |
| H25 | `5068f0cc5c` | 3,000 | 8,750 | 19.48 / 20.59 |
| H26 | `2440041378` | 3,000 | No save | 19.42 / 19.52 |
| H27 | `afdd316609` | 3,000 | 3,250 | 19.42 / 20.46 |
| H28 | `afdd316609` | 3,000 | 3,250 | 19.42 / 20.46 |
| H39 | `0f486f8302` | Scratch | 9,250 | 19.25 / 20.31 |
| H40 | `0f486f8302` | 6,000 | 9,250 | 19.42 / 20.46 |
| H52 | `6df146a941` | 3,000 | 6,500 | 19.87 / 21.31 |
| H56 | `1a74cfa992` | Scratch | 9,250 | 20.11 / 21.52 |

The H37 and H38 MTP preflights peaked at 19.42 / 19.53 GiB and 19.24 / 19.52 GiB allocated / reserved, respectively.

Tokenizer SHA256

`78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`

Frozen validation SHA256

`cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8`

The records below preserve the training arguments, full source revisions and checkpoint SHA256s. Paths identify the historical Linux host. The instrumented commands were run under the Track C launcher with its environment, data, caches and parent states. We replaced the rental identifier in two diagnostic paths with `<redacted-host>`. These commands document the original execution. Replaying a continuation requires the original parent state and environment.

<details>
<summary>H01–H21 · baseline, optimizer and architecture training records</summary>

```bash
# H01  Launch check
# revision  ee247630dabf8ece7006785c6a5f9ee5f5c447d4
# saved     922799e3d186fc09a974f0a55014eb7530ec8572c31381317431b6b5294b3658
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir data/ultrafineweb_3b --out-dir \
    runs/3090_pilot --stage1-tokens 2100000000 --decay-tokens 900000000 --mix-start-tokens \
    1500000000 --micro-batch 20 --grad-accum 4 --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 \
    --warmup-tokens 10000000 --attn flash --loss-backend liger --dtype bf16 --sampled-softmax pr360 \
    --full-softmax-at-decay --compile --compile-mode max-autotune-no-cudagraphs --log-interval 10 \
    --eval-interval 250 --eval-sequences 128 --save-interval 1000 --seed 1337 --track-c \
    --stop-after-update 10

# H02  Stock timing
# revision  ee247630dabf8ece7006785c6a5f9ee5f5c447d4
# saved     7af4f75634c3ed28a5b6a3eb1262b7fb56f574d550bd90f82ad3883b6166ba3a
OUT_DIR=runs/stock_timing_pilot bash scripts/train.sh --stop-after-update 90

# H03  Instrumented timing
# revision  ee247630dabf8ece7006785c6a5f9ee5f5c447d4
# saved     836d9b912c1145089255ca4967bd07aadad1597732e0f2a02aa550d511281835
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir data/ultrafineweb_3b --out-dir \
    runs/framework_timing_pilot --stage1-tokens 2100000000 --decay-tokens 900000000 \
    --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 --seq-len 2048 --lr 6e-4 \
    --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend liger --dtype bf16 \
    --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --stop-after-update 90

# H04  Recovery check
# revision  ee247630dabf8ece7006785c6a5f9ee5f5c447d4
# parent    836d9b912c1145089255ca4967bd07aadad1597732e0f2a02aa550d511281835  (update 90)
# saved     3cbcd5d3c74fe738e50f3bed92b108d3bc15ae46583a6708c55f5855bc27d7ca
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir data/ultrafineweb_3b --out-dir \
    runs/framework_timing_pilot --stage1-tokens 2100000000 --decay-tokens 900000000 \
    --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 --seq-len 2048 --lr 6e-4 \
    --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend liger --dtype bf16 \
    --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --resume runs/framework_timing_pilot/partial_90.pt \
    --stop-after-update 250

# H05  Repeat timing
# revision  ee247630dabf8ece7006785c6a5f9ee5f5c447d4
# saved     72cac68a65a8105dd76feb2ba15ece8769a7a6047108b3a3308a68c3a7f559cd
OUT_DIR=runs/stock_variability_90 bash scripts/train.sh --stop-after-update 90

# H07  MiniPLE baseline
# revision  ee247630dabf8ece7006785c6a5f9ee5f5c447d4
# saved     2aac4f94d8f53ebee57caf3c6fe71767f98da0a86665d91a0de7e121c230aea8
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir data/ultrafineweb_3b --out-dir \
    runs/control --stage1-tokens 2100000000 --decay-tokens 900000000 --mix-start-tokens 1500000000 \
    --micro-batch 20 --grad-accum 4 --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens \
    10000000 --attn flash --loss-backend liger --dtype bf16 --sampled-softmax pr360 \
    --full-softmax-at-decay --compile --compile-mode max-autotune-no-cudagraphs --log-interval 10 \
    --eval-interval 250 --eval-sequences 128 --save-interval 1000 --seed 1337 --track-c

# H09  Square-root cooldown
# revision  a9a7f50322d69c0bb60ed394fb6cc5bb63d645c5
# parent    86d09edfe37261c03cb1b11445f35f4814a5c31502dc2387dbaa7b5ceed8b325  (update 12,817)
# saved     7c35383acd23473cfbf92ec848245e9b901446da76ea233bbc85e9936bcb27a3
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir data/ultrafineweb_3b --out-dir \
    runs/exp_1_4_sqrt_cooldown --stage1-tokens 2100000000 --decay-tokens 900000000 \
    --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 --seq-len 2048 --lr 6e-4 \
    --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend liger --dtype bf16 \
    --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --cooldown-shape sqrt --branch-from \
    runs/control/stage1_end.pt

# H10  Earlier vocabulary widening
# revision  365d41e0cec371eb49a18fca316a51b5359eac66
# parent    6d1f366136f3bcc2dc7514fe25f39d43a9daeffac567b58c078febca1f79d305  (update 9,155)
# saved     a84bdd033d2faeb9bc6bed201e9877086eaeff9549f4bd9e69346f3d6e09fc8f
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir data/ultrafineweb_3b --out-dir \
    runs/exp_1_2_early_vocab_widening --stage1-tokens 2100000000 --decay-tokens 900000000 \
    --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 --seq-len 2048 --lr 6e-4 \
    --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend liger --dtype bf16 \
    --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --early-vocab-widening --branch-from \
    runs/control/mix_start.pt --stop-after-update 11000

# H11  NorMuon
# revision  93399b171f2666ee15130babfad59aea0e9500dd
# saved     63268891810c4ace1858796ff9e41afccc8e9cdc566dcc67e0afc2b10a111893
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir data/ultrafineweb_3b --out-dir \
    runs/exp_1_3_normuon --stage1-tokens 2100000000 --decay-tokens 900000000 --mix-start-tokens \
    1500000000 --micro-batch 20 --grad-accum 4 --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 \
    --warmup-tokens 10000000 --attn flash --loss-backend liger --dtype bf16 --sampled-softmax pr360 \
    --full-softmax-at-decay --compile --compile-mode max-autotune-no-cudagraphs --log-interval 10 \
    --eval-interval 250 --eval-sequences 128 --save-interval 1000 --seed 1337 --track-c --normuon \
    --stop-after-update 3000

# H12  NorMuon continuation
# revision  93399b171f2666ee15130babfad59aea0e9500dd
# parent    63268891810c4ace1858796ff9e41afccc8e9cdc566dcc67e0afc2b10a111893  (update 3,000)
# saved     4b2c49cec47df6394f811da34a7d83ed4c771a8cc40d01cd2d42740405089f6b
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir data/ultrafineweb_3b --out-dir \
    runs/exp_1_3_normuon --stage1-tokens 2100000000 --decay-tokens 900000000 --mix-start-tokens \
    1500000000 --micro-batch 20 --grad-accum 4 --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 \
    --warmup-tokens 10000000 --attn flash --loss-backend liger --dtype bf16 --sampled-softmax pr360 \
    --full-softmax-at-decay --compile --compile-mode max-autotune-no-cudagraphs --log-interval 10 \
    --eval-interval 250 --eval-sequences 128 --save-interval 1000 --seed 1337 --track-c --normuon \
    --resume runs/exp_1_3_normuon/partial_3000.pt --stop-after-update 6000

# H13  Middle stride 4
# revision  21f30cce1541973cec6746cf5976b01be5b26fa2
# saved     62284172eef97cc9d0c67c9df57aff6e1869b72553047103db15ab74780efb5e
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE/runs/track_c_middle_stride4 --stage1-tokens 2100000000 \
    --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 \
    --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend \
    liger --dtype bf16 --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --middle-stride4

# H14  Width 384 · first launch
# revision  641686843e3d34654fc327565554f7e8067ff7e4
# saved     no new checkpoint used
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE/runs/track_c_width384_ngram --stage1-tokens 2100000000 \
    --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 \
    --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend \
    liger --dtype bf16 --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --width384-ngram

# H15  Width 384 · n-grams
# revision  8972fcc2a86f6927210abab6dd2acaaddce6ce4b
# saved     ed2c9e72faf0d0a58ed3afaf9f06d815156f4b34f797d4afddab11af6ca32aa2
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE/runs/track_c_width384_ngram --stage1-tokens 2100000000 \
    --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 \
    --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend \
    liger --dtype bf16 --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --width384-ngram --retry-first-muon-step

# H19  Routed FFN
# revision  6e5dc20be2a1144c8a801544abcefd2a8334fec5
# saved     9e0ccfd70bace0f0da605c2eebc07d1330e62e696a822253764df0a13988eb0d
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE/runs/track_c_routed_ffn16x192_top4 --stage1-tokens 2100000000 \
    --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 \
    --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend \
    liger --dtype bf16 --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --routed-ffn

# H20  Width 384 · exchange
# revision  0c036598294ac5ac97a230b9f6b42ffac07553ff
# parent    014e06920da28629076184a6bf7a93eb1241e4b4a962a054e140c5615054a7a1  (update 9,155)
# saved     e75ad44c7d6bcf6284aced59cca093ce677654413991de949364102ee4664752
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE/runs/track_c_width384_context_exchange --stage1-tokens 2100000000 \
    --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 \
    --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend \
    liger --dtype bf16 --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --width384-ngram --context-exchange --branch-from \
    /workspace/MiniPLE/runs/track_c_width384_ngram/mix_start.pt

# H21  Multirate copy
# revision  9037f7d37cfae12c17a6711cee693c91f8e034a3
# saved     abe8c43a6435dcb50058f2cce1bec7f72127b332a322fcccdd101c7f14f74157
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE/runs/track_c_multirate_copy --stage1-tokens 2100000000 \
    --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 \
    --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --dtype bf16 \
    --loss-backend auto --sampled-softmax off --no-full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --recipe multirate-copy
```

</details>

<details>
<summary>H24–H56 · shortened schedules, MTP and control training records</summary>

```bash
# H24  Short dense
# revision  192534356370f099f61f8b1e524b281765a46c0b
# parent    4b2c49cec47df6394f811da34a7d83ed4c771a8cc40d01cd2d42740405089f6b  (update 6,000)
# saved     a96c788751f58b2d936c76c81cfdd0166811d6faeb2bda809a54ae2540c1f34c
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE/runs/track_c_short_dense --stage1-tokens 2100000000 --decay-tokens \
    900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 --seq-len 2048 --lr \
    6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend liger --dtype bf16 \
    --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --normuon --short-dense --branch-from \
    /workspace/MiniPLE/runs/exp_1_3_normuon/partial_6000.pt

# H25  Early full vocabulary
# revision  5068f0cc5c39dc134bb4f071256ba54f40284de0
# parent    63268891810c4ace1858796ff9e41afccc8e9cdc566dcc67e0afc2b10a111893  (update 3,000)
# saved     2b437c79b0f7e61c65cb4386e532ade1f35d3f5a37f055a5ec2a4dd1ebf5d56e
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE/runs/track_c_dense_exact_3000 --stage1-tokens 2100000000 \
    --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 \
    --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend \
    liger --dtype bf16 --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --normuon --short-dense --early-exact --branch-from \
    /workspace/MiniPLE/runs/exp_1_3_normuon/partial_3000.pt

# H26  Split batch · first launch
# revision  24400413781394bf29caedb552b17549e33748e5
# parent    63268891810c4ace1858796ff9e41afccc8e9cdc566dcc67e0afc2b10a111893  (update 3,000)
# saved     no new checkpoint used
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE/runs/track_c_cadence_screen/split --stage1-tokens 2100000000 \
    --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 \
    --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend \
    liger --dtype bf16 --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --normuon --cadence-screen=split --stop-after-update \
    3250 --branch-from /workspace/MiniPLE/runs/exp_1_3_normuon/partial_3000.pt

# H27  Split batch
# revision  afdd316609627a4db32fb6f3cbea2dffbc2511d5
# parent    63268891810c4ace1858796ff9e41afccc8e9cdc566dcc67e0afc2b10a111893  (update 3,000)
# saved     835c00d6ecfe2dd92b130f40e97c5b962e800c3ab8138390397d20308d575e3a
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE/runs/track_c_cadence_screen/split --stage1-tokens 2100000000 \
    --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 \
    --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend \
    liger --dtype bf16 --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --normuon --cadence-screen=split --stop-after-update \
    3250 --branch-from /workspace/MiniPLE/runs/exp_1_3_normuon/partial_3000.pt

# H28  Higher rate
# revision  afdd316609627a4db32fb6f3cbea2dffbc2511d5
# parent    63268891810c4ace1858796ff9e41afccc8e9cdc566dcc67e0afc2b10a111893  (update 3,000)
# saved     c5205e90f92b965b7430d175f14948715e7b416ccf0871a5d92b1eceba925d3c
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE/runs/track_c_cadence_screen/rate --stage1-tokens 2100000000 \
    --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 \
    --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend \
    liger --dtype bf16 --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --normuon --cadence-screen=rate --stop-after-update \
    3250 --branch-from /workspace/MiniPLE/runs/exp_1_3_normuon/partial_3000.pt

# H39  Original MTP
# revision  0f486f830212c91d18d0509df7aaa014ee5eb0e5
# saved     27bb21fc3d975c6fa86e104ba2f44a9a19c722dcb84ebfa669f7db1a552491b5
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE/runs/track_c_temporary_multitoken --stage1-tokens 2100000000 \
    --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 \
    --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend \
    liger --dtype bf16 --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --normuon --future-supervision candidate \
    --dense-endpoint 9250

# H40  Matched dense control
# revision  0f486f830212c91d18d0509df7aaa014ee5eb0e5
# parent    4b2c49cec47df6394f811da34a7d83ed4c771a8cc40d01cd2d42740405089f6b  (update 6,000)
# saved     31acd0fd4314fa1829ca9787478af60e8cce2e1485906fed0dc1cce68423ef24
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE/runs/track_c_temporary_multitoken_control --stage1-tokens \
    2100000000 --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum \
    4 --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend \
    liger --dtype bf16 --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --normuon --future-supervision control \
    --dense-endpoint 9250 --branch-from /workspace/MiniPLE/runs/exp_1_3_normuon/partial_6000.pt

# H52  Conditional values
# revision  6df146a9416c6d76e7c4cb3872d37c89e08ef0de
# parent    ebe36a40b41d52b911d8d5c440ac9c1954486d54bce5342c1b9c0d6e60d0276f  (update 3,000)
# saved     1d8d208f5a3ff5bbef1ba5102b214e4142a406c65ae735f071ae6403b67992e0
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE/runs/track_c_conditional_values --stage1-tokens 2100000000 \
    --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 \
    --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend \
    liger --dtype bf16 --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --normuon --future-supervision values \
    --dense-endpoint 9250 --branch-from \
    /workspace/MiniPLE/runs/track_c_temporary_multitoken/milestone_3000.pt

# H56  Complementary MTP
# revision  1a74cfa992b7fe9ba3560afa5d838c0b9a1818dd
# saved     29d293c1ba0cdd589517e448bde47a5f2d5f15cd46ada35a34866c7307663d66
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE/runs/track_c_single_trunk_complementary --stage1-tokens 2100000000 \
    --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 \
    --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend \
    liger --dtype bf16 --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --normuon --future-supervision complementary \
    --dense-endpoint 9250
```

</details>

<details>
<summary>Recorded preparation, diagnostic and evaluation commands</summary>

```bash
# CPU corpus preparation
.venv/bin/python -u prepare_data.py --out-dir data/ultrafineweb_3b

# H22 · whole-row check
.venv/bin/python -u runs/track_c_word_assignment/measure_word_assignment.py --project \
    /workspace/MiniPLE --out runs/track_c_word_assignment --device cuda --threads 4

# H23 · prefix check
.venv/bin/python -u runs/track_c_word_assignment/prefix-matching/measure_word_assignment.py \
    --project /workspace/MiniPLE --out runs/track_c_word_assignment/prefix-matching --device cuda \
    --threads 4

# H29 · cadence evaluation
/workspace/MiniPLE/.venv/bin/python score_transfer.py /workspace/MiniPLE-update-cadence \
    /workspace/MiniPLE/runs/track_c_cadence_screen /workspace/MiniPLE/data/ultrafineweb_3b

# H37 · MTP timing
/workspace/MiniPLE/.venv/bin/python -u scripts/time_future_supervision.py /workspace/MiniPLE /workspace/MiniPLE/runs/track_c_temporary_multitoken

# H38 · MTP timing
/workspace/MiniPLE/.venv/bin/python -u scripts/time_future_supervision.py /workspace/MiniPLE /workspace/MiniPLE/runs/track_c_temporary_multitoken --confirm-cost

# H24 · gradient-diagnostic
/workspace/MiniPLE/.venv/bin/python \
    '/workspace/MiniPLE/runs/<redacted-host>/short-dense-preservation/gradient_diagnostic.py' \
    /workspace/MiniPLE-short-dense /workspace/MiniPLE/runs /workspace/MiniPLE/data/ultrafineweb_3b \
    /workspace/MiniPLE/runs/track_c_short_dense/gradient-diagnostic.json

# H24 · gradient-diagnostic-sliced
/workspace/MiniPLE/.venv/bin/python \
    '/workspace/MiniPLE/runs/<redacted-host>/short-dense-preservation/gradient_diagnostic_sliced.py' \
    /workspace/MiniPLE-short-dense /workspace/MiniPLE/runs /workspace/MiniPLE/data/ultrafineweb_3b \
    /workspace/MiniPLE/runs/track_c_short_dense/gradient-diagnostic.json

# H39 · frozen CE
/workspace/MiniPLE/.venv/bin/python scripts/evaluate_loss.py --checkpoint \
    /workspace/MiniPLE/runs/track_c_temporary_multitoken/partial_9250.pt --data-dir \
    baselines/validation --out /workspace/MiniPLE/runs/track_c_temporary_multitoken/validation.json \
    --dtype bf16 --batch-size 20

# H39 · zero-shot evaluation
/workspace/miniple-eval-env/bin/python \
    /workspace/MiniPLE/runs/track_c_width384_context_exchange/benchmarks/endpoint/evaluate_paired.py \
    --checkpoint /workspace/MiniPLE/runs/track_c_temporary_multitoken/partial_9250.pt --data-dir \
    baselines/validation --out /workspace/MiniPLE/runs/track_c_temporary_multitoken/evaluation.json \
    --batch-size 8

# H40 · frozen CE
/workspace/MiniPLE/.venv/bin/python scripts/evaluate_loss.py --checkpoint \
    /workspace/MiniPLE/runs/track_c_temporary_multitoken_control/partial_9250.pt --data-dir \
    baselines/validation --out \
    /workspace/MiniPLE/runs/track_c_temporary_multitoken_control/validation.json --dtype bf16 \
    --batch-size 20

# H40 · zero-shot evaluation
/workspace/miniple-eval-env/bin/python \
    /workspace/MiniPLE/runs/track_c_width384_context_exchange/benchmarks/endpoint/evaluate_paired.py \
    --checkpoint /workspace/MiniPLE/runs/track_c_temporary_multitoken_control/partial_9250.pt \
    --data-dir baselines/validation --out \
    /workspace/MiniPLE/runs/track_c_temporary_multitoken_control/evaluation.json --batch-size 8

# H41 · paired passages
/workspace/MiniPLE/.venv/bin/python -u \
    /workspace/MiniPLE/runs/track_c_temporary_multitoken/report/score-passages.py \
    /workspace/MiniPLE /workspace/MiniPLE-temporary-multitoken
```

</details>

## Interpretation and limitations

These are **single-seed, development-set results**. We used the public validation window to make research decisions. The overlap audit found 3.43% exact overlap with training data in that window. We have no independent instructor-held-out score or across-seed uncertainty estimate. A paired passage comparison measures variation between passages for fixed models. It cannot measure variation from retraining. H39 and H40 isolate the supervision change at equal token exposure. Their power limits and restart histories differed, which limits conclusions about speed.

## Final comparison of historical runs

Original MTP used **49.5% fewer training tokens** and **49.7% less elapsed time** than the full MiniPLE run. MiniPLE retained a 0.074598 CE advantage at the end of its longer schedule. Original MTP also scored higher than the matched control on three of the four zero-shot tasks, with the largest gain on ARC-Easy.

All times include the work that produced inherited checkpoints, through the final save. HellaSwag and ARC-Challenge use length-normalized accuracy. PIQA and ARC-Easy use accuracy. CE differences use unrounded measurements.

| Metric | MiniPLE baseline | Short dense | Original MTP | Matched dense control |
| --- | ---: | ---: | ---: | ---: |
| Run ID | H07 | H24 | H39 | H40 |
| Updates | 18,310 | 8,750 | 9,250 | 9,250 |
| Consumed training tokens | 2,999,910,400 | 1,433,600,000 | 1,515,520,000 | 1,515,520,000 |
| Time through save | 11:29:14 | 5:38:31 | 5:46:48 | 5:58:26 |
| Peak GiB · allocated / reserved | 19.25 / 20.15 | 19.48 / 20.59 | 19.25 / 20.31 | 19.42 / 20.46 |
| **Validation CE ↓** | **3.009509** | **3.101557** | **3.084107** | **3.093945** |
| Target | Not reached | Not reached | Not reached | Not reached |
| HellaSwag | 32.50% | 30.75% | 31.41% | 31.27% |
| PIQA | 64.20% | 63.11% | 63.22% | 63.28% |
| ARC-Easy | 53.83% | 50.88% | 52.44% | 51.35% |
| ARC-Challenge | 26.45% | 25.26% | 25.34% | 24.49% |
