# Original MTP · Experiment ledger

[MiniPLE baseline][base] · [Matched control][control] · [Training configuration][config] · [Validation history][curve] · [Checkpoint][weights]

**Did temporary multi-token prediction (MTP) improve next-token prediction?** At the same token budget, Original MTP finished **0.009838 nats per token lower** in validation cross-entropy (CE) than the matched single-token control. The lead persisted through 6,250 further updates with only the next-token objective. The full-budget MiniPLE baseline still finished with lower loss.

## Which comparison answers which question?

| Run | Updates | Predicted tokens | Time through save | Validation CE ↓ |
|---|---:|---:|---:|---:|
| [MiniPLE baseline][base] | 18,310 | 2,999,910,400 | 11:29:14 | 3.009509 |
| [Short dense][short] | 8,750 | 1,433,600,000 | 5:38:31 | 3.101557 |
| [Matched dense control][control] | 9,250 | 1,515,520,000 | 5:58:26 | 3.093945 |
| **[Original MTP][model]** | **9,250** | **1,515,520,000** | **5:46:48** | **3.084107** |

**Against MiniPLE.** Original MTP used 49.48% fewer tokens than the baseline and finished 0.074598 CE higher. At the same 9,250 updates, the [baseline][basecurve] scored 3.260279. MiniPLE had yet to begin cooldown, while Original MTP had completed it. That comparison measures the combined effect of the training changes.

**Isolating the objective.** Moving from the 8,750-update single-token recipe to the 9,250-update control improved CE by 0.007612 before adding MTP. Only the final two rows match the horizon, optimizer, data order and cooldown. Their difference gives the most direct estimate of the contribution of future targets in this study.

**[Track C][rules] · Target not reached.** The current target is CE ≤ 3.008244, rounded. The run also missed the original [v1.0.2 threshold][old] of 3.008161. The figures above are endpoint times. There is no qualifying time to report.

## What changed from MiniPLE?

We retained the 18-block dense decoder, 146,496,016 parameters, per-layer embeddings, attention sinks and tied input/output table. All runs used seed 1337, a 32,768-token vocabulary and 163,840 ordinary targets per update (4 × 20 sequences × 2,048 positions). The deployed model predicts one next token.

| Component | Reproduced baseline | Original MTP |
|---|---|---|
| Supervision | One next-token target throughout | One distribution trained against up to three future positions early on |
| Hidden matrices | Muon | [NorMuon][muon] rescales rows using their moving second moments and preserves the matrix update norm |
| Learning rates | Muon 0.0008, AdamW 0.0006, 62-update warmup | Same peaks and warmup. AdamW still handles the embeddings and normalization parameters. |
| Training vocabulary | 10,240 candidates through update 10,437, then 14,336 through 12,817, then all tokens | 10,240 through update 6,500, then all tokens |
| Cooldown | Linear decay over the last 5,493 updates | Square-root decay over updates 6,501–9,250 |
| Data | L2 through 9,155, then two successive L2 and L3 mixtures | Same order. Only the final 95 updates use the first mixture, with 75% L2, 12.5% QA and 12.5% style. |

### How the auxiliary loss works

For a prefix ending at position $t$, the [training objective][loss] uses one probability distribution $p_t$ and a weighted average of negative log probabilities.

$$
L_t = -\frac{\log p_t(x_{t+1}) + a_t\log p_t(x_{t+2}) + b_t\log p_t(x_{t+3})}{1+a_t+b_t}
$$

The initial relative weights are 4:2:1 wherever all targets are available. The auxiliary coefficients $a_t$ and $b_t$ start at 0.5 and 0.25. We omit auxiliary targets that cross a document or sequence boundary and renormalize the remaining weights. The ordinary next-token target stays intact. The third-token weight decreases linearly to zero at update 1,500. The second-token weight stays at 0.5 through update 1,501, then decreases linearly to zero at update 3,000. Since all three terms share a softmax denominator, the implementation adds a sparse correction to ordinary cross-entropy. This avoids extra output heads and vocabulary projections.

The run recorded 489,707,143 second-token and 244,361,269 third-token contributions. They add computation at existing positions. The ordinary token count remains 1,515,520,000.

## What the experiments showed

**Optimizer check.** Across the first 24 [baseline][basecurve] and [NorMuon control][controlcurve] validations, NorMuon had lower CE at 19 points. At update 6,000 the scores were 3.333985 and 3.330167 respectively. The NorMuon prefix took longer to reach that validation. We retained NorMuon in both 9,250-update arms so that this comparison held the optimizer fixed.

**Matched objective check.** Both arms used ordinary full-vocabulary next-token validation. A negative difference favors MTP. Differences use unrounded scores.

| Update | Single-token CE | MTP CE | MTP minus control |
|---:|---:|---:|---:|
| 750 | 4.039914 | 4.379482 | +0.339568 |
| 2,750 | 3.493558 | 3.540279 | +0.046720 |
| 3,000 | 3.473090 | 3.469107 | −0.003983 |
| 6,000 | 3.330167 | 3.317534 | −0.012633 |
| 6,500 | 3.311551 | 3.304052 | −0.007499 |
| 9,250 | 3.093945 | 3.084107 | **−0.009838** |

The early penalty was substantial. A single distribution initially had to allocate probability to several different future tokens. The first observed lead came at update 3,000. MTP then led at all 26 scheduled validations through the finish. The lead was already present before full-vocabulary cooldown.

We continued past the update 6,000 review because MTP led at 5,750 and 6,000 and on the separate development panel (3.332020 versus 3.345788). A subsequent paired comparison on 256 other passages favored MTP on 190 rows. Mean CE improved by 0.011052, with a 95% paired bootstrap interval of 0.009006–0.013065. This interval describes passage variation for these fixed models. We have one training seed.

### Zero-shot evaluation

| Run | HellaSwag | PIQA | ARC-Easy | ARC-Challenge |
|---|---:|---:|---:|---:|
| Baseline | 32.50 | 64.20 | 53.83 | 26.45 |
| Matched control | 31.27 | 63.28 | 51.35 | 24.49 |
| Original MTP | 31.41 | 63.22 | 52.44 | 25.34 |

[Scores][tasks] are percentages, using length-normalized accuracy for HellaSwag and ARC-Challenge and accuracy for PIQA and ARC-Easy. Relative to the matched control, the largest gain was 1.09 percentage points on ARC-Easy. PIQA was essentially flat. The full-budget baseline scored higher on all four tasks.

## Timing, memory and compute

We trained Original MTP from scratch on one RTX 3090 at 310 W. The matched control reused a 6,000-update prefix from two 300 W processes and finished at 310 W. Its elapsed time includes both earlier processes and the continuation. Different power limits and restart costs prevent attributing the 698-second difference to MTP.

| Run | Median targets/s, updates 3,001–6,000 | Peak allocated / reserved GPU memory |
|---|---:|---:|
| Baseline | 76,958 | 19.25 / 20.15 GiB |
| Matched control | 77,295 | 19.42 / 20.46 GiB |
| Original MTP | 78,263 | 19.25 / 20.31 GiB |

Each median uses 300 steady reporting windows with 10,240 candidates. Memory figures are maxima in the [training logs][windows]. Endpoint time runs from launch through the final save, including initialization, compilation and validation. The last MTP validation completed at 5:46:47.

| New work charged to this study | Active process seconds |
|---|---:|
| Cold preflight and timing confirmation | 599.38 |
| MTP training through process exit | 20,814.90 |
| Matched control continuation, updates 6,001–9,250 | 8,052.31 |
| Endpoint rescoring, benchmarks and passage comparison | 609.34 |
| **Total** | **30,075.93 (8.3544 GPU-hours)** |

The [control lineage][lineage] includes 13,459.86 seconds of previously paid prefix work. We count that cost in its endpoint comparison and exclude it from new spend. The earlier baseline and short-dense runs are separate experiments. The study total comes from the preserved process ledger, including both timing pilots.

## Reproduction and limits

The [frozen evaluator][protocol] scores 128 × 2,048 targets with a batch size of 20 in BF16. The [overlap audit][overlap] identified 8,987 exact training matches among 262,144 scored targets (3.43%). This is development evidence. The matched loss improvement is preliminary and does not establish a general speed advantage.

| Evidence | Record |
|---|---|
| Source | Baseline `ee24763` · NorMuon prefix `93399b1` · [Original MTP `0f486f8`][source] |
| Invocation and environment | [Candidate][execution] · [Matched control][controlrun] · [Configuration and data][data] |
| Integrity | [Checkpoint manifest][weights] · [Loss, boundary and gradient tests][tests] |
| Preserved local records | `track_c_temporary_multitoken/report/ledger.tsv` and `paired-results.json` hold the cost and passage analyses. The published curves and scores are linked above. |

[base]: https://github.com/marildoC/Bumble-C/tree/3e9392cae6db352ef8f16a88fb72e7d67436c020/01-Baseline-MiniPLE
[basecurve]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/01-Baseline-MiniPLE/results/validation.csv
[control]: https://github.com/marildoC/Bumble-C/tree/3e9392cae6db352ef8f16a88fb72e7d67436c020/05-All-Experiments/08-Matched-Dense-Control-CE3.093945-5h58m
[controlcurve]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/05-All-Experiments/08-Matched-Dense-Control-CE3.093945-5h58m/results/validation.csv
[controlrun]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/05-All-Experiments/08-Matched-Dense-Control-CE3.093945-5h58m/configs/execution.json
[lineage]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/05-All-Experiments/08-Matched-Dense-Control-CE3.093945-5h58m/configs/lineage.json
[short]: https://github.com/marildoC/Bumble-C/tree/3e9392cae6db352ef8f16a88fb72e7d67436c020/05-All-Experiments/09-Short-Dense-CE3.101557-5h38m
[model]: https://github.com/marildoC/Bumble-C/tree/3e9392cae6db352ef8f16a88fb72e7d67436c020/03-Original-MTP
[config]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/03-Original-MTP/configs/training.json
[execution]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/03-Original-MTP/configs/execution.json
[curve]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/03-Original-MTP/results/validation.csv
[windows]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/03-Original-MTP/results/training.jsonl
[tasks]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/05-All-Experiments/results.csv
[muon]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/03-Original-MTP/src/muon.py
[loss]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/03-Original-MTP/src/future_supervision.py
[source]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/03-Original-MTP/configs/source.json
[weights]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/03-Original-MTP/checkpoints/manifest.json
[tests]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/tests/test_mtp.py
[data]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/resources/corpus.json
[overlap]: https://github.com/marildoC/Bumble-C/blob/3e9392cae6db352ef8f16a88fb72e7d67436c020/resources/overlap_audit.json
[rules]: https://github.com/spindro/miniple-challenge/blob/main/docs/TRACKS.md#c-reach-the-same-loss-sooner-on-one-rtx-3090
[old]: https://github.com/spindro/miniple-challenge/blob/v1.0.2/docs/TRACKS.md#b-reach-the-same-loss-with-fewer-tokens
[protocol]: https://github.com/spindro/miniple-challenge/blob/main/docs/PROTOCOL.md
