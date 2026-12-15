# Accelerated MTP · 72% experiment ledger

[MiniPLE baseline][base] · [Original MTP][original] · [Accelerated 12k][prior] · [Final schedule][decision] · [Validation history][curve] · [Checkpoint][weights]

**How much could we improve next-token prediction within Original MTP's 5:46:48 runtime?** The accelerated multi-token prediction (MTP) run completed 3,000 more updates and lowered validation cross-entropy (CE) from 3.084107 to **3.016630**. It finished 142.7 seconds inside that budget, using the unrounded save times. The reproduced MiniPLE baseline retained a 0.007121 CE advantage after its full training schedule.

**[Track C][rules] · Target not reached.** The current target is CE ≤ 3.008244, rounded. Our best scheduled validation missed it by 0.008386 nats per token. The result also missed the original [v1.0.2 threshold][old] of 3.008161 and our research goal of 3.0000. There is no measured time to the official target.

## Results at a glance

| Run | Updates | Predicted tokens | Time through save | Validation CE ↓ | Median targets/s |
|---|---:|---:|---:|---:|---:|
| [MiniPLE baseline][base] | 18,310 | 2,999,910,400 | 11:29:14 | 3.009509 | 76,958 |
| [Original MTP][original] | 9,250 | 1,515,520,000 | 5:46:48 | 3.084107 | 78,263 |
| [Accelerated MTP · 12k][prior] | 12,000 | 1,966,080,000 | 5:32:10 | 3.045745 | 104,600 |
| **Accelerated MTP · 72%** | **12,250** | **2,007,040,000** | **5:44:26** | **3.016630** | **105,264** |

Each throughput median uses 300 steady reporting windows over updates 3,001–6,000. All four models used ordinary sampled next-token loss with 10,240 candidates in those windows. The accelerated 72% run processed **34.5% more targets per second** than Original MTP there. The final CE difference also includes changes to optimization and exposure.

All runs used seed 1337 and one 24 GB RTX 3090. The baseline ran at 300 W and the MTP runs at 310 W. Peak allocated / reserved memory was 19.25 / 20.15 GiB for MiniPLE, 19.25 / 20.31 GiB for Original MTP and 19.71 / 19.80 GiB for the final run. Times include process startup, compilation, validation, checkpoint writes and inherited work through each endpoint.

## What changed from MiniPLE?

The [decoder][model] retained all 146,496,016 parameters, 18 blocks, attention pattern, learned sinks, per-layer embeddings (PLE) and tied vocabulary head. Each update still consumed 4 × 20 × 2,048 ordinary targets. The [frozen scoring path][protocol] evaluated 128 sequences of 2,048 tokens with batch size 20 in BF16 over all 32,768 tokens.

| Component | MiniPLE baseline | Accelerated MTP · 72% |
|---|---|---|
| Supervision | One next-token target | Inherited [Original MTP's loss][loss]. Initial weights 4:2:1 on eligible positions. The third and second targets fade out by updates 1,500 and 3,000. |
| Matrix optimizer | Muon with AdamW for auxiliary parameters | Inherited NorMuon row scaling and AdamW. Both peak rates doubled for the final trajectory. |
| Training arithmetic | BF16 autocast and FP32 master parameters | [Compiled FP16 decoder][engine], fused normalization and squared ReLU, BF16 PLE projections and vocabulary head, FP32 master parameters |
| Vocabulary | 10,240 candidates through 10,437, then 14,336 through 12,817, then full | 10,240 through 9,500, then full for the final 2,750 updates |
| Learning-rate decay | Linear over the last 5,493 updates | Both rates fall to 72% of their doubled peaks after update 6,000. Square-root decay begins at update 9,501. |
| Data | L2 through 9,155, then two successive mixtures | Same order. The run ends during the first mixture of 75% L2, 12.5% QA and 12.5% style. |

## Experiment history and decisions

### 1. Diagnose the failed FP16 pilot

The first 12,500-update attempt stopped at **update 4,980**. Its last durable checkpoint at 4,738 already scored 3.605283 CE. We archived the trajectory and excluded it from the successful model's ancestry.

| Observation | Engineering decision |
|---|---|
| At 3,501, an FP32 reconstruction of the last PLE projection reached −67,806, beyond the finite FP16 range of ±65,504. | Keep PLE projections in BF16 and sensitive pointwise operations in FP32. Loss scaling cannot fix a forward overflow. |
| At 3,761, compiled backward narrowed a saved operand to FP16. | Enter the compiled decoder outside ambient autocast and control precision inside it. |
| At 4,980, the primary loss was nonfinite. A diagnostic retry also sliced flattened labels as sequence rows. | Separate the numerical failure from the retry error. Check row alignment, repeated labels and document boundaries explicitly. |

The [squared-ReLU kernel][mlp] forms the square in FP32, divides it by 16 before FP16 storage and multiplies the second projection weights by 16. The two factors cancel in exact arithmetic, allowing squared activations up to 1,048,064 before FP16 storage overflows. The backward pass restores the second weight gradient's scale in FP32. The shared head accumulates weight gradients in FP32. The fixed loss scale is 65,536, applied after dividing each microbatch loss by four.

### 2. Measure the effect of the new execution path

Fixed-weight tests on the same 310 W card compared the healthy Original MTP implementation with the new decoder. Each timing covers four forward/backward microbatches, gradient preparation, finite checks, norm calculation and synchronization. Optimizer work was timed separately.

| Objective | Original | Selected FP16 path | Time saved |
|---|---:|---:|---:|
| Early MTP | 1.9411 s | 1.4319 s | 26.2% |
| Sampled next-token | 1.9943 s | 1.5085 s | 24.4% |
| Full vocabulary | 2.2708 s | 1.7494 s | 23.0% |

An earlier implementation reduced sampled next-token time by 6.94% and left full-vocabulary time effectively unchanged. Keeping one compiled decoder across all three objectives addressed that limitation.

At initialization and four healthy saved states, the selected path's absolute loss difference from the higher-precision reference stayed below 0.000104. The lowest whole-gradient cosine was 0.998714. Individual small gradients were less consistent, so we retained [numerical health checks][health] during training. The first 12,000-update scratch run established **3.045745 CE** at the original peak rates.

### 3. Test the optimizer before extending the run

We doubled both peak rates together, from 0.0008 to 0.0016 for NorMuon and from 0.0006 to 0.0012 for AdamW. Both arms retained the 62-update warmup, data order and MTP schedule.

| Comparison | Original rates | Doubled rates | Interpretation |
|---|---:|---:|---|
| 4,250, before the short cooldown | 3.387173 | 3.374326 | Doubled rates led by 0.012847. |
| 5,500, after identical 1,250-update cooldowns | 3.175681 | 3.139063 | The lead grew to 0.036619. The doubled arm also won on 255 of 256 development passages. |
| 5,750, continuing the 4,250 states without that cooldown | 3.323252 | 3.324346 | Original rates briefly led. |
| 6,000, same continuation | 3.318026 | 3.313568 | Doubled rates led by 0.004458. |

The final trajectory branched from the doubled **4,250** state. The cooled 5,500 endpoint was a separate experiment. The average advantage over the two late plateau checks was only 0.001682. The short study therefore supported higher early rates but gave limited evidence for keeping them at peak indefinitely.

### 4. Select the 72% transition and stopping rule

By update 6,000, the last PLE projection RMS had risen from 98.446 to 126.883, near the warning threshold of 128. We compared the size of each proposed update relative to its parameter magnitude with the earlier 12k run just before cooldown. Matching that reference suggested multipliers of **0.7198** for NorMuon matrices, **0.7218** for the tied token table and **0.7160** for PLE embeddings. We selected one common factor of 0.72 and retained both optimizers' accumulated moments. The aim was to slow projection growth while preserving the original cooldown length.

| Updates | NorMuon | AdamW | Decision |
|---|---:|---:|---|
| 1–6,000 | Peak 0.001600 | Peak 0.001200 | Warm up for 62 updates and hold both peaks. |
| 6,001–9,500 | 0.001152 | 0.000864 | Reduce both rates. The last PLE projection RMS peaked at 127.411 during this continuation. |
| 9,501–12,250 | Decay to zero | Decay to zero | Switch to full vocabulary. For update $u$, multiply the reduced rates by $1-\sqrt{(u-9501)/2749}$. |

The original plan allowed 12,000 updates. At the 9,250 save, the [recorded clock][decision] was 15,187.28 seconds against a cutoff of 15,244.79. The model passed its health checks, so the predeclared rule allowed another 250 sampled updates while retaining the complete cooldown. We chose this limit to compare against Original MTP at the same runtime. The course allowed 18,310 updates. The run stopped when the schedule ended. CE was still falling, from 3.019398 at 12,000 to 3.016630 at 12,250.

## What the evidence supports

- **Against the first accelerated run**, the final recipe scored 3.019398 at update 12,000 versus 3.045745 for the earlier run. The earlier run had finished cooldown. The final recipe had 250 updates left, which lowered CE by another 0.002769. The total improvement was 0.029115. We did not isolate the effect of the 72% multiplier.
- **At equal token exposure**, MiniPLE scored 3.189806 at update 12,250 and Accelerated MTP scored 3.016630. MiniPLE had yet to begin cooldown. The difference reflects the combined training changes, including when each run entered cooldown.
- **At Original MTP's quality level**, the [accelerated curve][curve] first passed 3.084107 at update 10,500, scoring 3.070966 at 4:50:04. Original MTP reached its endpoint at 5:46:47 through validation. This retrospective comparison uses validation clocks and a secondary threshold.
- **Against the full baseline**, the final run used 33.1% fewer tokens and about half the elapsed time. The [baseline][basecurve] first scored at or below the accelerated endpoint CE at update 18,000 (11:16:39 through validation), compared with 5:44:23 for the accelerated run. The resulting 1.96× ratio uses a threshold chosen after seeing the results. Neither run qualified for the official target.

### Zero-shot evaluation

| Run | HellaSwag | PIQA | ARC-Easy | ARC-Challenge |
|---|---:|---:|---:|---:|
| Baseline | 32.50 | 64.20 | 53.83 | 26.45 |
| Original MTP | 31.41 | 63.22 | 52.44 | 25.34 |
| Accelerated 12k | 31.80 | 64.25 | 52.10 | 24.40 |
| Accelerated 72% | 32.58 | 64.47 | 52.95 | 25.51 |

[Scores][tasks] are percentages, using length-normalized accuracy for HellaSwag and ARC-Challenge and accuracy for PIQA and ARC-Easy. Only HellaSwag's [paired 95% interval][pairs] excluded zero against Original MTP. These intervals are unadjusted for multiple tasks. The final model trailed the baseline on both ARC tasks. The [separate passage panel][panel] supports a CE improvement over the 12k run, but all comparisons use one training seed.

## Lineage and cost accounting

The [saved model's lineage][lineage] includes only the steps inherited by the final checkpoint.

| Development revision | New updates | Seconds through stage save |
|---|---|---:|
| [`bccff6d`][double] | 1–4,250 | 6,891.21 |
| [`9178e1e`][continuation] | 4,251–6,000 | 2,984.30 |
| [`55c0438`][source] | 6,001–12,250 | 10,790.10 |
| **Total** | **12,250** | **20,665.62** |

The study consumed more compute than the successful trajectory. The following accounting counts each training process once through exit, including restarts and discarded branches. Parent prefixes receive no second charge.

| Accelerator study activity | Recorded seconds |
|---|---:|
| Failed 12,500 pilot, five processes including recovery | 9,959.72 |
| First accelerated 12k run | 19,932.68 |
| Doubled 5,500 run and original-rate 1,250-update suffix | 11,621.77 |
| Continuation from 4,250 to 6,000 | 2,986.99 |
| Final continuation from 6,000 to 12,250 | 10,792.82 |
| **Training processes** | **55,293.98 (15.36 GPU-hours)** |
| Pilot verification, recovery diagnostics and postmortem | 2,511.56 |
| Earlier execution checks and final precision checks | 3,219.42 |
| Timed scoring, passage and optimizer diagnostics | 778.75 |
| **Accounted study time** | **≈61,803.71 seconds (17.17 GPU-host hours)** |

Totals use unrounded records. The failed pilot issued 940,810,240 ordinary targets including repeated work and rejected attempts. Diagnostic timers include CPU work while the GPU host was assigned. Some recovery times are log-based estimates. This subtotal excludes untimed work, transfers, idle rental time and the separate baseline and Original MTP studies.

## Evidence map

- [Training configuration][config], [environment and invocation][execution], [training windows][windows], [checkpoint and digest][weights], [reproduction guide][guide].
- [Numerical tests][numerics] and [schedule and recovery tests][tests]. The [overlap audit][overlap] found 3.43% exact overlap on the frozen scoring window.
- Local records for the failure, hardware checks and rate selection include `forensics_4980/ledger.json`, `mtp_continuous_3090/REPORT.md`, `joint_rates_5500/report/summary.json`, `joint_6000/report/panel.json` and `schedule_6000_analysis/note.md`. The study cost combines process exits, verifier timers and scoring receipts. These records are separate from the published endpoint files.

[base]: https://github.com/marildoC/Bumble-C/tree/3e9392cae6db352ef8f16a88fb72e7d67436c020/01-Baseline-MiniPLE
[basecurve]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/01-Baseline-MiniPLE/results/validation.csv
[original]: https://github.com/marildoC/Bumble-C/tree/3e9392cae6db352ef8f16a88fb72e7d67436c020/03-Original-MTP
[prior]: https://github.com/marildoC/Bumble-C/tree/3e9392cae6db352ef8f16a88fb72e7d67436c020/05-All-Experiments/03-Accelerated-MTP-12k-CE3.045745-5h32m
[decision]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/02-Accelerated-MTP/configs/cooldown.json
[curve]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/02-Accelerated-MTP/results/validation.csv
[weights]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/02-Accelerated-MTP/checkpoints/manifest.json
[rules]: https://github.com/spindro/miniple-challenge/blob/main/docs/TRACKS.md#c-reach-the-same-loss-sooner-on-one-rtx-3090
[old]: https://github.com/spindro/miniple-challenge/blob/v1.0.2/docs/TRACKS.md#b-reach-the-same-loss-with-fewer-tokens
[model]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/02-Accelerated-MTP/src/model.py
[protocol]: https://github.com/spindro/miniple-challenge/blob/main/docs/PROTOCOL.md
[loss]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/02-Accelerated-MTP/src/future_supervision.py
[engine]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/02-Accelerated-MTP/src/range_execution.py
[mlp]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/02-Accelerated-MTP/src/range_mlp.py
[health]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/02-Accelerated-MTP/results/health.csv
[tasks]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/05-All-Experiments/results.csv
[pairs]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/02-Accelerated-MTP/results/paired-tasks.json
[panel]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/02-Accelerated-MTP/results/passage-panel.json
[lineage]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/02-Accelerated-MTP/configs/lineage.json
[double]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/resources/prefixes/double/configs/source.json
[continuation]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/resources/prefixes/continuation/configs/source.json
[source]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/02-Accelerated-MTP/configs/source.json
[config]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/02-Accelerated-MTP/configs/training.json
[execution]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/02-Accelerated-MTP/configs/execution.json
[windows]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/02-Accelerated-MTP/results/training.jsonl
[guide]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/resources/README.md
[numerics]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/tests/test_acceleration.py
[tests]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/tests/test_schedule.py
[overlap]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/resources/overlap_audit.json
