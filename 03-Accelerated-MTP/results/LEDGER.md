# Accelerated MTP · 72% experiment ledger


**Track C · Historical result · Target not reached.** The current course target is **CE ≤ 3.0082439556717873**. Accelerated MTP finished at **3.016630 CE** after **12,250 updates** in **5:44:26**. No scheduled validation qualified. The time shown runs through the final save. Time to target is undefined.

## 1. Establishing the MiniPLE baseline

We first trained the 18-block MiniPLE decoder from scratch on one RTX 3090. After 18,310 updates and nearly three billion training tokens, it reached **3.009509 validation cross-entropy (CE) in 11:29:14**. We wanted to approach that score in roughly half the time while keeping the same 146,496,016 parameters and inference architecture.

## 2. Setting the time budget with Original MTP

We replaced Muon with NorMuon to balance updates across the rows of each hidden weight matrix. We kept AdamW for embeddings and normalization parameters. With an earlier switch to full-vocabulary training and a 2,750-update square-root cooldown, the shorter single-token run reached **3.101557 CE in 8,750 updates**.

We then extended the schedule to 9,250 updates and introduced temporary multi-token prediction (MTP). The existing output head learned from the next three tokens with initial weights of 4:2:1. We reduced the third token’s weight to zero by update 1,500 and the second token’s weight to zero by update 3,000. Training continued with next-token prediction alone.

Original MTP reached **3.084107 CE in 5:46:48**. A single-token control with the same optimizer, data order and schedule scored 3.093945. The 0.009838 CE advantage at equal token exposure gave us a reason to keep the early multi-token objective. We used Original MTP’s elapsed time as the budget for the next stage.

## 3. Using faster execution to train for 12,000 updates

We compiled the decoder and moved its main matrix operations from BF16 to FP16. We kept the per-layer embedding projections and vocabulary head in BF16 and the master weights in FP32. To reduce the risk of overflow, we divided the squared-ReLU activations by 16 before storing them in FP16 and multiplied the following projection weights by 16. The two factors cancel in exact arithmetic.

During updates 3,001–6,000, median throughput rose from **78,263 to 104,600 tokens per second**. Both runs used next-token prediction with 10,240 candidates during this period. We used the time saved to train for 2,750 additional updates before starting the same 2,750-update full-vocabulary cooldown.

With the original peak learning rates, the first accelerated run finished at **3.045745 CE in 5:32:10**. It improved on Original MTP by 0.038362 CE and finished sooner. We next tested whether changing the learning rates could improve how much the model learned from the same number of tokens.

## 4. Testing higher learning rates at equal token exposure

We compared two 5,500-update schedules. The first retained the original peak learning rates of 0.0008 for NorMuon and 0.0006 for AdamW. The second doubled them to 0.0016 and 0.0012. Both used the same data, 62-update warmup and 1,250-update cooldown.

At update 4,250, just before cooldown, the higher rates led by 0.012847 CE. By update 5,500, the original rates had reached **3.175681 CE** and the doubled rates **3.139063 CE**. The lead grew to **0.036619 CE** during cooldown.

To use the stronger start for a longer run, we returned to the doubled-rate checkpoint at **update 4,250**, before the short cooldown began. We kept both rates at their peaks through update 6,000. At that point, the model scored 3.313568 CE against 3.318026 for the first accelerated run. The smaller lead of 0.004458 prompted us to examine how large the optimizer updates had become relative to the weights.

## 5. Selecting the 72% schedule and completing 12,250 updates

We compared the relative update sizes at update 6,000 with those measured just before cooldown in the first accelerated run. Matching that reference suggested scaling the current learning rates to 72.0% for the hidden matrices, 72.2% for the token table and 71.6% for the per-layer embeddings. The estimates were close enough to use **one multiplier of 0.72** for both optimizers.

At update 6,001, we reduced NorMuon to 0.001152 and AdamW to 0.000864, retaining their accumulated moments. At update 9,250, the elapsed time was below the cutoff we had set for extending the run. That left room for another 250 updates before cooldown, bringing the planned total from 12,000 to 12,250.

At update 9,501, we switched to all 32,768 vocabulary entries and began a 2,750-update square-root cooldown. At update 10,500, the model scored **3.070966 CE after 4:50:04**, the first scheduled validation below Original MTP’s final CE. It reached 3.019398 at update 12,000 and finished at **3.016630 CE in 5:44:26**.

## Measurement protocol

All training runs used seed **1337** and one RTX 3090 with 24 GiB. Unless a row states otherwise, each update consumed 163,840 ordinary positions (four microbatches of 20 sequences × 2,048 tokens). We used the reconstructed MiniPLE corpus in its original order. The shared validation window contains 128 sequences of 2,048 positions. We scored ordinary next-token CE across all 32,768 vocabulary entries in BF16 with batch size 20. Lower CE is better.

The original challenge code used the older course threshold of 3.0081611946225166. We checked the recorded validations against the current threshold above. **Target not reached** applies to every scored historical training run in this ledger. A failed launch, a diagnostic or an off-grid check has no eligible crossing. The supplied instructor reference, Fast16 and the separate 350 W matched-schedule runs are outside this history.

## Chronological run ledger

Dates refer to December 2026 in UTC. A training row gives the start date, power limit in watts where recorded, newly charged positions and the terminal update and CE. Rows with a letter suffix give additional checks or attempts. Diagnostic dates identify the study day. A dash means the setting was unavailable or inapplicable. **NR** means no reliable measurement. **Incl.** means the time is included in another row.

The GPU-hour column charges new work only. An inclusive study charge can cover the training process, preflights and endpoint scoring where the archived report grouped them. A resumed run inherits its earlier computation, and a replay consumes new tokens. Fixed-weight checks have zero training tokens even when they read examples. The last table instead gives cumulative tokens and elapsed time for each complete training path.

The **H** rows reproduce the original development history. The **A** rows cover the additional acceleration work. H39 was the design reference. A34 and A36 were separate scratch runs. The final model inherits A36 through update 4,250, A40 through 6,000 and A42 through 12,250.

<details>
<summary>Shared experimental history · H01–H61, including all earlier pilots and architecture comparisons</summary>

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

</details>

### 13 December · FP16 pilot and recovery

| ID | Day | Run | Change or setting | W | New tokens | GPU-h | Update · CE or status | Decision |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| A00 | 13 | Reference timer | Launch via external timer | — | 0 | 0 | Failed · missing timer | Use the working launch path. |
| A01 | 13 | Reference profile | `37704ca` · 12 MTP, 10 sampled, 24 full | 310 | 7,536,640 | Incl. | 46 timed updates | Measure reference throughput. |
| A01a | 13 | NorMuon test selection | Test class lookup | — | 0 | Incl. | Failed · wrong class | Select the recorded test case. |
| A01b | 13 | NorMuon CUDA test | Corrected selection | — | 0 | Incl. | Passed | Keep the checked optimizer. |
| A02 | 13 | Integrated profile | `48b0b1a` · 12 MTP, 10 sampled, 24 full | 310 | 7,536,640 | Incl. | 46 timed updates | Check FP16 throughput. |
| A03 | 13 | Selected profile | `daff4d5` · 12 MTP, 10 sampled, 24 full | 310 | 7,536,640 | Incl. | 46 timed updates | Verify the selected path. |
| A04 | 13 | One-update pilot | FP16 · save and reload | 310 | 163,840 | Incl. | 1 · 10.523650 off grid | Online and frozen CE agreed. |
| A05 | 13 | Prelaunch total | A01–A04 and supporting checks | 310 | — | 0.41143 | Pilot complete | Start a separate 12,500-update run. |
| A06 | 13 | FP16 scratch | `a128fde` · 1–3,500 applied | 310 | 573,603,840 | 1.55507 | Failed at 3,501 · overflow | Keep the last PLE projection in BF16. |
| A07 | 13 | Replay 3,001–3,500 | `3a27175` · 3,001–3,500 applied | 310 | 81,920,000 | 0.27096 | Saved at 3,500 | Use the durable replay checkpoint. |
| A08 | 13 | Resume at 3,500 | `30205f3` · 3,501–3,760 applied | 310 | 42,762,240 | 0.16946 | Failed at 3,761 · backward cast | Inspect compiled precision. |
| A09 | 13 | Replay 3,501–3,760 | `30205f3` · 3,501–3,760 applied | 310 | 42,598,400 | 0.17164 | Saved at 3,760 | Use explicit precision boundaries. |
| A10 | 13 | Resume at 3,760 | `f2287a9` · 3,761–4,979 applied | 310 | 199,925,760 | 0.59946 | Failed at 4,980 · nonfinite loss | Preserve 4,738. Diagnose the separate retry error. |
| A11 | 13 | Recovery diagnostics | Probe casts and saved tensors | 310 | 0 | 0.09995 | Includes log-based bounds | Keep outside the successful lineage. |

The pilot issued **940,810,240** training positions over five processes, including replays and rejected attempts. Its last durable checkpoint was update 4,738 at **3.605283 CE**. We kept it for diagnosis. The next complete accelerated run started from scratch.

At 3,501, reconstructing the last per-layer embedding (PLE) projection in FP32 exposed a value of −67,806, outside FP16 range. At 3,761, the compiled backward pass narrowed a saved operand. At 4,980, the primary loss became nonfinite. The diagnostic retry also sliced flattened labels as rows. These findings motivated BF16 projection boundaries, explicit control of autocast and separate checks for label alignment.

### 13 December · Numerical diagnosis and execution tests

| ID | Day | Run | Change or setting | W | New tokens | GPU-h | Update · CE or status | Decision |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| A12 | 13 | Forensics | `healthy-window` | 310 | 0 | 0.00742 | Completed | Establish a healthy reference. |
| A13 | 13 | Forensics | `label-both` | 310 | 0 | 0.00263 | Completed | Check row alignment. |
| A14 | 13 | Forensics | `ple-adjoint` | 310 | 0 | 0.00350 | Completed | Check projection gradients. |
| A15 | 13 | Forensics | `retry-fullshape` | 310 | 0 | 0.00278 | Completed | Test the corrected retry. |
| A16 | 13 | Forensics | `state-precision` | 310 | 0 | 0.00567 | Completed | Compare saved precision. |
| A17 | 13 | Forensics | `terminal-mlp-range` | 310 | 0 | 0.00196 | Completed | Inspect activation range. |
| A18 | 13 | Forensics | `timing-homogeneous` | 310 | 0 | 0.04982 | Completed | Measure fixed-weight cost. |
| A19 | 13 | Forensics | `timing-selective` | 310 | 0 | 0.01881 | Interrupted | Retry the interrupted probe. |
| A20 | 13 | Forensics | `timing-selective2` | 310 | 0 | 0.05039 | Completed | Retain selective timing. |
| A21 | 13 | Forensics | `timing-wide` | 310 | 0 | 0.04328 | Completed | Bound the cost of wider arithmetic. |
| A22 | 13 | Phased execution | `control` · fixed weights | 310 | 0 | 0.06376 | Replay only | Set the arithmetic control. |
| A23 | 13 | Phased execution | `both-packed` · fixed weights | 310 | 0 | 0.03653 | Replay only | Compare packed operands. |
| A24 | 13 | Phased execution | `faithful` · fixed weights | 310 | 0 | 0.06911 | Replay only | Check gradient fidelity. |
| A25 | 13 | Phased execution | `wide` · fixed weights | 310 | 0 | 0.06075 | Replay only | Compare wider reductions. |
| A26 | 13 | Phased execution | `parent` · fixed weights | 310 | 0 | 0.16171 | Replay only | Measure the healthy parent. |
| A27 | 13 | Phased execution | `phased` · fixed weights | 310 | 0 | 0.14272 | Replay only | 6.94% sampled time saving, negligible for full vocabulary. |
| A28 | 13 | Continuous decoder | `parent` · fixed weights | 310 | 0 | 0.16011 | Replay only | Time the BF16 parent. |
| A29 | 13 | Continuous decoder | `continuous` · fixed weights | 310 | 0 | 0.07897 | Replay only | Test one compiled decoder. |
| A30 | 13 | Continuous decoder | `fp16` · fixed weights | 310 | 0 | 0.07245 | Replay only | Retain FP16 for main matrix operations. |
| A31 | 13 | Continuous decoder | `fp32-head` · fixed weights | 310 | 0 | 0.01406 | Replay only | Compare against the higher-precision head. |
| A32 | 13 | Continuous decoder | `fp16-boundary` · fixed weights | 310 | 0 | 0.02832 | Replay only | Check head and label boundaries. |
| A33 | 13 | CUDA checks | Continuous decoder | 310 | 0 | 0.00580 | Completed | Select the range-scaled implementation. |

### 13–14 December · Full training and learning-rate comparisons

| ID | Day | Run | Change or setting | W | New tokens | GPU-h | Update · CE or status | Decision |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| A34 | 13 | Accelerated MTP · 12k | Scratch · original rates | 310 | 1,966,080,000 | 5.53686 | 12,000 · 3.045745 | Test higher learning rates at equal exposure. |
| A35 | 14 | 12k evaluation | Frozen reload, tasks and passages | 310 | 0 | 0.08646 | CE confirmed | Use as the original-rate reference. |
| A35a | 14 | Joint-rate CUDA tests | Optimizer displacement | — | 0 | 0.00415 | Five tests passed | Proceed to the paired study. |
| A36 | 14 | Double rates | Scratch · 0.0016 and 0.0012 | 310 | 901,120,000 | 2.54216 | 5,500 · 3.139063 | Compare after a 1,250-update cooldown. |
| A37 | 14 | Original rates | Resume A34 at 4,250 | 310 | 204,800,000 | 0.68611 | 5,500 · 3.175681 | Use identical cooldown and data. |
| A38 | 14 | Paired scoring | Two 5,500 endpoints | 310 | 0 | 0.01041 | Gain 0.036619 | Check generality across passages. |
| A39 | 14 | Optimizer probes | Scale and passage diagnostics | 310 | 0 | 0.03484 | 255 of 256 passage wins | Return to A36 before its cooldown. |
| A39a | 14 | Continuation checks | CUDA test suite | — | 0 | 0.00019 | Eight tests passed | Verify the 4,250 fork. |
| A40 | 14 | Continue at doubled rates | A36 at 4,250 · no short cooldown | 310 | 286,720,000 | 0.82972 | 6,000 · 3.313568 | Use the 6,000 state to calibrate rate changes. |
| A41 | 14 | 6,000 verification | Reload and paired development panel | 310 | 0 | 0.00646 | CE lead 0.004458 | Reduce both rates after 6,000. |
| A41a | 14 | Cooldown checks | CUDA test suite | — | 0 | 0.00567 | Twelve tests passed | Check the parent restore. |
| A41b | 14 | Restore check | 6,000 checkpoint · zero updates | — | 0 | 0.00168 | Verified | Launch the continuation. |
| A42 | 14 | **Accelerated MTP · 72%** | A40 at 6,000 · 0.72× then cooldown | 310 | 1,024,000,000 | 2.99800 | 12,250 · 3.016630 | Keep as the historical accelerated endpoint. |
| A43 | 14 | Final scoring | Frozen reload, four tasks and passage panel | 310 | 0 | 0.07815 | CE confirmed | Preserve as historical evidence. |

## Compute accounting

| Scope | Recorded seconds | GPU-host hours |
| --- | ---: | ---: |
| H01–H06 · launch, timing and restart checks | 2,518.860 | 0.69968 |
| H · 15 training studies, including associated work in their cost reports | 272,955.050 | 75.82085 |
| H · independent checks, diagnostics and timing outside those 15 reports | 5,177.095 | 1.43808 |
| **Shared historical work · H** | 280,651.004 | 77.95861 |
| A · failed FP16 training and recovery launches | 9,959.725 | 2.76659 |
| A · other training processes through exit | 45,334.251 | 12.59285 |
| A · prelaunch verification, recovery diagnostics and postmortem | 2,511.557 | 0.69765 |
| A · execution, numerical, CUDA and restore checks | 3,261.534 | 0.90598 |
| A · timed scoring and optimizer diagnostics | 778.750 | 0.21632 |
| **Additional accelerated work · A** | 61,845.817 | 17.17939 |
| **Combined historical work · H + A once** | 342,496.821 | 95.13801 |

**Data preparation** took 7,710 seconds (2:08:30) on CPU and consumed **0 GPU-hours**. We prepared the corpus once. The figures above exclude that work, transfers, queueing and idle rental time.

One GPU-host hour means one hour of recorded activity on a host assigned one GPU. Process timers include setup and CPU work inside a measured run. We used the original timing phases for H01–H06 and the archived study reports, process exits and diagnostic receipts for later work. H02 and H03 share a 987-second timing phase charged to H03. H24 and H25 include their diagnostic retries and scoring. Hours use unrounded source times. These are accounted totals. Some supporting checks have no independent timer, so the exact rental total remains unknown.

The Original MTP comparison alone (H37–H41) accounts for **30,075.93 seconds or 8.35442 GPU-host hours**. That subtotal includes both timing checks, the scratch MTP run, the control continuation and endpoint scoring. The control inherited the first 6,000 updates from H11–H12. Their cost appears only in those earlier rows.

A05 covers the entire prelaunch suite, including A04. A11 includes two recovery estimates derived from log boundaries. A06–A10 together cost 2.76659 GPU-host hours. The five subsequent training processes were charged once each through exit. A37, A40 and A42 pay only for their new work. The charge includes 42.111 seconds of separately timed CUDA and restore checks before the paired study and continuations. The shared H total already appears in the Original MTP ledger.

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
| A01–A03 · each profile | 7,536,640 | 1,959,206 | 1,955,771 | Per profile, three separate trials |
| A04 · one-update check | 163,840 | 163,273 | 162,990 | Disposable pilot |
| A06–A10 · failed trajectory | 940,810,240 | 489,707,143 | 244,361,269 | Issued positions including retries. All auxiliary events in A06 |
| A34 · accelerated 12k | 1,966,080,000 | 489,707,143 | 244,361,269 | Scratch |
| A36 · double rates | 901,120,000 | 489,707,143 | 244,361,269 | Scratch |
| A37 · original rates | 901,120,000 | 489,707,143 | 244,361,269 | Inherited from A34 at 4,250 |
| A40 · continuation | 983,040,000 | 489,707,143 | 244,361,269 | Inherited from A36 at 4,250 |
| A42 · final 72% | 2,007,040,000 | 489,707,143 | 244,361,269 | Inherited via A40 |

The FP16 pilot issued 940,810,240 positions including repeated and rejected work. Only 776,273,920 logical positions belonged to its last durable save. A07–A10 resumed after the auxiliary loss ended. For the final model, all auxiliary events occurred during A36. A40 and A42 added none.

## Reproducibility and checkpoint lineage

The principal runs used Python 3.12.3 and PyTorch 2.8.0+cu128. Revision identifiers refer to the training source at launch. A parent hash identifies the exact state used to resume a run. Saved hashes identify the retained historical artifact or the recorded checkpoint at that stage. Only selected checkpoints are distributed. A hash records identity even when the file is absent from the release.

Peak GPU memory uses the maximum allocated and reserved bytes reported by each training process, divided by 2³⁰. NR indicates that no reliable process peak was logged. Failed attempts can stop before reporting the full peak.

| ID | Development commit | Parent update | Save update | Peak GiB · allocated / reserved |
| --- | --- | ---: | ---: | ---: |
| A04 | `b0a3d43438` | Scratch | 1 | 18.94 / 19.01 |
| A06 | `a128fdeaec` | Scratch | 3,000 saved | 19.71 / 20.27 |
| A07 | `3a27175417` | 3,000 | 3,500 | 19.71 / 19.79 |
| A08 | `30205f382a` | 3,500 | No new save | 19.62 / 19.71 |
| A09 | `30205f382a` | 3,500 | 3,760 | 19.62 / 19.71 |
| A10 | `f2287a9e14` | 3,760 | 4,738 saved | 19.71 / 19.78 |
| A34 | `b99174e67f` | Scratch | 12,000 | 19.71 / 19.75 |
| A36 | `bccff6d7b1` | Scratch | 5,500 | 19.71 / 19.75 |
| A37 | `bccff6d7b1` | 4,250 | 5,500 | 19.64 / 19.80 |
| A40 | `9178e1e4b7` | 4,250 | 6,000 | 19.71 / 19.79 |
| A42 | `55c0438047` | 6,000 | 12,250 | 19.71 / 19.80 |

<details>
<summary>Earlier runs · source revisions, parent updates and peak memory</summary>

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

</details>

The H37 and H38 MTP preflights peaked at 19.42 / 19.53 GiB and 19.24 / 19.52 GiB allocated / reserved, respectively.

Tokenizer SHA256

`78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`

Frozen validation SHA256

`cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8`

The records below preserve the training arguments, full source revisions and checkpoint SHA256s. Paths identify the historical Linux host. The instrumented commands were run under the Track C launcher with its environment, data, caches and parent states. We replaced the rental identifier in two diagnostic paths with `<redacted-host>`. These commands document the original execution. Replaying a continuation requires the original parent state and environment.

<details>
<summary>A04–A42 · training commands, commits and checkpoint SHA256s</summary>

```bash
# A04  One-update pilot
# revision  b0a3d434383346636d4206b107fe5c0dc4a5104a
# saved     ed25ebd5fdcce294601faa564912b352f4edc35ac9834638969fd3aa0fa5de92
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE-mtp-3090/runs/execution/one-update --stage1-tokens 2100000000 \
    --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 \
    --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend \
    liger --dtype fp16 --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --normuon --fast-3090 --future-supervision candidate \
    --dense-endpoint 12500 --dense-cooldown-updates 3750 --stop-after-update 1

# A06  FP16 scratch
# revision  a128fdeaecbcd2038c39e057875e7e6fc877fa35
# saved     b0059d55241c3acadfb94c449fabe4d52c3ad5c9a2300f9ccf39a67e640b3d7a  (milestone 3,000)
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE-mtp-3090/runs/track_c_mtp_3090_12500 --stage1-tokens 2100000000 \
    --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 \
    --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend \
    liger --dtype fp16 --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --normuon --fast-3090 --future-supervision candidate \
    --dense-endpoint 12500 --dense-cooldown-updates 3750

# A07  Replay 3,001–3,500
# revision  3a27175417c4cea5bf98904b1775a28dbc0c12cf
# parent    b0059d55241c3acadfb94c449fabe4d52c3ad5c9a2300f9ccf39a67e640b3d7a  (update 3,000)
# saved     76fa66db5512d679feb8a10639b1c29d90077381aa78df26865672112a2b232b
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE-mtp-3090/runs/track_c_mtp_3090_12500 --stage1-tokens 2100000000 \
    --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 \
    --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend \
    liger --dtype fp16 --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --normuon --fast-3090 --future-supervision candidate \
    --dense-endpoint 12500 --dense-cooldown-updates 3750 --resume \
    /workspace/MiniPLE-mtp-3090/runs/track_c_mtp_3090_12500/milestone_3000.pt --stop-after-update \
    3500

# A08  Resume at 3,500
# revision  30205f382adc677e079727a045aba329de8a5aff
# parent    76fa66db5512d679feb8a10639b1c29d90077381aa78df26865672112a2b232b  (update 3,500)
# saved     no new checkpoint used
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE-mtp-3090/runs/track_c_mtp_3090_12500 --stage1-tokens 2100000000 \
    --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 \
    --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend \
    liger --dtype fp16 --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --normuon --fast-3090 --future-supervision candidate \
    --dense-endpoint 12500 --dense-cooldown-updates 3750 --resume \
    /workspace/MiniPLE-mtp-3090/runs/track_c_mtp_3090_12500/partial_3500.pt

# A09  Replay 3,501–3,760
# revision  30205f382adc677e079727a045aba329de8a5aff
# parent    76fa66db5512d679feb8a10639b1c29d90077381aa78df26865672112a2b232b  (update 3,500)
# saved     1fbf91442b49c541c00e09efbe66132b0aa1b213f7239feb187f3f5c2e5c3363
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE-mtp-3090/runs/track_c_mtp_3090_12500 --stage1-tokens 2100000000 \
    --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 \
    --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend \
    liger --dtype fp16 --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --normuon --fast-3090 --future-supervision candidate \
    --dense-endpoint 12500 --dense-cooldown-updates 3750 --resume \
    /workspace/MiniPLE-mtp-3090/runs/track_c_mtp_3090_12500/partial_3500.pt --stop-after-update \
    3760

# A10  Resume at 3,760
# revision  f2287a9e14aa8a26501fdd9fc1165d4fd3897ad1
# parent    1fbf91442b49c541c00e09efbe66132b0aa1b213f7239feb187f3f5c2e5c3363  (update 3,760)
# saved     dcd45b101abc1278ca637c1963f69178b63b797ab646d3fb89ce1377962b76ce  (last durable save 4,738)
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE-mtp-3090/runs/track_c_mtp_3090_12500 --stage1-tokens 2100000000 \
    --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 \
    --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend \
    liger --dtype fp16 --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --normuon --fast-3090 --future-supervision candidate \
    --dense-endpoint 12500 --dense-cooldown-updates 3750 --resume \
    /workspace/MiniPLE-mtp-3090/runs/track_c_mtp_3090_12500/partial_3760.pt

# A34  Accelerated MTP · 12k
# revision  b99174e67feed6393c68e65cb759cb95ef03b3eb
# saved     a3aeea7d1d9fd612aa2a7c82ea12ce14b2d3f021249f0a4a25ba393293fa3312
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE-mtp-continuous-v3/runs/track_c_mtp_fp16_12000 --stage1-tokens \
    2100000000 --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum \
    4 --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend \
    liger --dtype bf16 --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --normuon --future-supervision candidate \
    --range-scaled-mlp --accelerator fp16 --dense-endpoint 12000

# A36  Double rates
# revision  bccff6d7b15369ac4acac4ce8593668ec43f8d0c
# saved     750a4e88c4339b2c9097d83aa93a8824984ebc10743fcddcd176b7347a917654
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE-joint-rates-5500/runs/joint_rates_5500/double --stage1-tokens \
    2100000000 --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum \
    4 --seq-len 2048 --lr 0.0012 --muon-lr 0.0016 --warmup-tokens 10000000 --attn flash \
    --loss-backend liger --dtype bf16 --sampled-softmax pr360 --full-softmax-at-decay --compile \
    --compile-mode max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 \
    --eval-sequences 128 --save-interval 1000 --seed 1337 --track-c --normuon --future-supervision \
    candidate --range-scaled-mlp --accelerator fp16 --joint-study double --dense-endpoint 5500

# A37  Original rates
# revision  bccff6d7b15369ac4acac4ce8593668ec43f8d0c
# parent    c60f4c0b50b5b374ffae2ffb6ed9f2076d1afe9fbf4ae3bb80065ff26157f6ab  (update 4,250)
# saved     769dad480bbb191fa0d87301e0de66dddcfb8f94f392670a5d99d19632333c46
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE-joint-rates-5500/runs/joint_rates_5500/control --stage1-tokens \
    2100000000 --decay-tokens 900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum \
    4 --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --attn flash --loss-backend \
    liger --dtype bf16 --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --normuon --future-supervision candidate \
    --range-scaled-mlp --accelerator fp16 --joint-study control --dense-endpoint 5500 --branch-from \
    /workspace/MiniPLE-mtp-continuous-v3/runs/track_c_mtp_fp16_12000/milestone_4250.pt

# A40  Continue at doubled rates
# revision  9178e1e4b7c8e8216f35be9675d9053e77560eb5
# parent    348b7d0377b314a8003e707239455d9d7cf12d0df5ff69e731649217ebdd0e0a  (update 4,250)
# saved     40bc102de0820c20f98fdd2ce3e8fdc8d221aba5b7eefb94cd40d6c9760188e8
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /dev/shm/miniple-joint-6000-9178e1e --stage1-tokens 2100000000 --decay-tokens \
    900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 --seq-len 2048 --lr \
    0.0012 --muon-lr 0.0016 --warmup-tokens 10000000 --attn flash --loss-backend liger --dtype bf16 \
    --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --normuon --future-supervision candidate \
    --range-scaled-mlp --accelerator fp16 --joint-study extend --dense-endpoint 12000 \
    --stop-after-update 6000 --branch-from \
    /workspace/MiniPLE-joint-rates-5500/runs/joint_rates_5500/double/milestone_4250.pt

# A42  Accelerated MTP · 72%
# revision  55c043804786c5663a961d438f7d0c557a510c45
# parent    40bc102de0820c20f98fdd2ce3e8fdc8d221aba5b7eefb94cd40d6c9760188e8  (update 6,000)
# saved     350ca67a49cb44a131d376b1b288610d88a51a1bc228c6198aa9a49f50eb61fe
/workspace/MiniPLE/.venv/bin/python -u train.py --data-dir /workspace/MiniPLE/data/ultrafineweb_3b \
    --out-dir /workspace/MiniPLE-cool72/runs/cooldown72 --stage1-tokens 2100000000 --decay-tokens \
    900000000 --mix-start-tokens 1500000000 --micro-batch 20 --grad-accum 4 --seq-len 2048 --lr \
    0.0012 --muon-lr 0.0016 --warmup-tokens 10000000 --attn flash --loss-backend liger --dtype bf16 \
    --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode \
    max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 \
    --save-interval 1000 --seed 1337 --track-c --normuon --future-supervision candidate \
    --range-scaled-mlp --accelerator fp16 --joint-study cool72 --dense-endpoint 12000 --branch-from \
    /workspace/MiniPLE-cool72/runs/cooldown72/weights/parent/partial_6000.pt
```

</details>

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

# A35 · loss
/workspace/MiniPLE/.venv/bin/python scripts/evaluate_loss.py --checkpoint \
    /workspace/MiniPLE-mtp-continuous-v3/runs/track_c_mtp_fp16_12000/partial_12000.pt --data-dir \
    baselines/validation --out \
    /workspace/MiniPLE-mtp-continuous-v3/runs/track_c_mtp_fp16_12000/loss.json --batch-size 20

# A35 · evaluation
/workspace/miniple-eval-env/bin/python \
    /workspace/MiniPLE-mtp-continuous-v3/runs/track_c_mtp_fp16_12000/report/evaluate_paired.py \
    --checkpoint /workspace/MiniPLE-mtp-continuous-v3/runs/track_c_mtp_fp16_12000/partial_12000.pt \
    --data-dir baselines/validation --out \
    /workspace/MiniPLE-mtp-continuous-v3/runs/track_c_mtp_fp16_12000/evaluation.json --batch-size 8

# A35 · panel
/workspace/MiniPLE/.venv/bin/python -u \
    /workspace/MiniPLE-mtp-continuous-v3/runs/track_c_mtp_fp16_12000/report/score-passages.py \
    /workspace/MiniPLE /workspace/MiniPLE-mtp-continuous-v3

# A43 · zero-shot evaluation
/workspace/miniple-eval-env/bin/python \
    /workspace/MiniPLE-mtp-continuous-v3/runs/track_c_mtp_fp16_12000/report/evaluate_paired.py \
    --checkpoint /workspace/MiniPLE-cool72/runs/cooldown72/partial_12250.pt --data-dir \
    baselines/validation --out \
    /dev/shm/miniple-score-16884989d0d1479ea9c6e39767d5dc25/evaluation.json --batch-size 8
```

</details>

## Interpretation and limitations

These are **single-seed, development-set results**. We used the public validation window to make research decisions. The overlap audit found 3.43% exact overlap with training data in that window. We have no independent instructor-held-out score or across-seed uncertainty estimate. A paired passage comparison measures variation between passages for fixed models. It cannot measure variation from retraining. The final run changed the peak rates, the later multiplier and the number of updates together. Its endpoint difference cannot be attributed to the 72% multiplier alone.

## Final comparison of historical runs

The final model improved on the first accelerated run by **0.029115 CE**. That difference includes the higher early rates, the 72% transition and 250 additional updates. Compared with MiniPLE, it used **33.1% fewer tokens** and **50.0% less elapsed time**, finishing **0.007121 CE above** the baseline. Its zero-shot scores were slightly higher on HellaSwag and PIQA, while MiniPLE scored higher on both ARC tasks.

All times include the work that produced inherited checkpoints, through the final save. HellaSwag and ARC-Challenge use length-normalized accuracy. PIQA and ARC-Easy use accuracy. CE differences use unrounded measurements. Median throughput uses 300 steady reporting windows over updates 3,001–6,000 with 10,240 candidates.

| Metric | MiniPLE baseline | Original MTP | Accelerated MTP · 12k | Accelerated MTP · 72% |
| --- | ---: | ---: | ---: | ---: |
| Run ID | H07 | H39 | A34 | A42 |
| Updates | 18,310 | 9,250 | 12,000 | 12,250 |
| Consumed training tokens | 2,999,910,400 | 1,515,520,000 | 1,966,080,000 | 2,007,040,000 |
| Time through save | 11:29:14 | 5:46:48 | 5:32:10 | 5:44:26 |
| Peak GiB · allocated / reserved | 19.25 / 20.15 | 19.25 / 20.31 | 19.71 / 19.75 | 19.71 / 19.80 |
| Median training tokens/s | 76,958 | 78,263 | 104,600 | 105,264 |
| **Validation CE ↓** | **3.009509** | **3.084107** | **3.045745** | **3.016630** |
| Target | Not reached | Not reached | Not reached | Not reached |
| HellaSwag | 32.50% | 31.41% | 31.80% | 32.58% |
| PIQA | 64.20% | 63.22% | 64.25% | 64.47% |
| ARC-Easy | 53.83% | 52.44% | 52.10% | 52.95% |
| ARC-Challenge | 26.45% | 25.34% | 24.40% | 25.51% |
