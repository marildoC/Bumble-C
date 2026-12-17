# All experiments

The first row is the baseline trained on the reconstructed corpus. The sixteen remaining models are ordered by validation cross-entropy, lowest first. Follow a model name to read its implementation and measurements.

[Project](../) · [Download the comparison CSV](results.csv) · [Measurement protocol](../resources/)

| Run | CE ↓ | Time | Updates | Tokens | HellaSwag | PIQA | ARC-E | ARC-C |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| [MiniPLE baseline](../01-Baseline-MiniPLE/) | 3.009509 | 11:29:14 | 18,310 | 2,999,910,400 | 32.50 | 64.20 | 53.83 | 26.45 |
| [Reference accelerated MTP](15-Reference-Accelerated-MTP-CE3.002041-7h39m/) ‡ § | 3.002041 | 7:39:53 | 17,500 | 2,867,200,000 | 33.30 | 65.23 | 53.75 | 26.28 |
| [Fast16](../04-Fast16/) ‡ § | 3.002137 | 7:17:06 | 17,750 | 2,908,160,000 | 33.64 | 63.98 | 53.87 | 25.34 |
| [Reference original MTP](16-Reference-Original-MTP-CE3.003684-10h33m/) ‡ § | 3.003684 | 10:33:21 | 18,000 | 2,949,120,000 | 33.11 | 64.91 | 54.04 | 25.26 |
| [Reference baseline](17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/) § | 3.009984 | 10:41:04 | 18,310 | 2,999,910,400 | 33.19 | 64.04 | 53.75 | 25.26 |
| [Accelerated MTP · 72%](../02-Accelerated-MTP/) | 3.016630 | 5:44:26 | 12,250 | 2,007,040,000 | 32.58 | 64.47 | 52.95 | 25.51 |
| [Accelerated MTP · 12k](04-Accelerated-MTP-12k-CE3.045745-5h32m/) | 3.045745 | 5:32:10 | 12,000 | 1,966,080,000 | 31.80 | 64.25 | 52.10 | 24.40 |
| [Complementary MTP](05-Complementary-MTP-CE3.083027-5h54m/) | 3.083027 | 5:54:38 | 9,250 | 1,515,520,000 | 31.31 | 62.40 | 51.52 | 26.54 |
| [Original MTP](../03-Original-MTP/) | 3.084107 | 5:46:48 | 9,250 | 1,515,520,000 | 31.41 | 63.22 | 52.44 | 25.34 |
| [Width 384 · exchange](07-Width384-Context-Exchange-CE3.088946-7h13m/) | 3.088946 | 7:13:18 | 18,309 | 2,999,910,400 | 31.40 | 63.49 | 52.15 | 25.09 |
| [Width 384 · n-grams](08-Width384-Ngram-CE3.090507-7h01m/) | 3.090507 | 7:01:42 | 18,309 | 2,999,910,400 | 31.53 | 63.66 | 52.44 | 25.85 |
| [Matched dense control](09-Matched-Dense-Control-CE3.093945-5h58m/) | 3.093945 | 5:58:26 | 9,250 | 1,515,520,000 | 31.27 | 63.28 | 51.35 | 24.49 |
| [Short dense](10-Short-Dense-CE3.101557-5h38m/) | 3.101557 | 5:38:31 | 8,750 | 1,433,600,000 | 30.75 | 63.11 | 50.88 | 25.26 |
| [Early full vocabulary](11-Early-Full-Vocabulary-CE3.101658-5h50m/) | 3.101658 | 5:50:02 | 8,750 | 1,433,600,000 | 30.67 | 63.17 | 50.80 | 25.09 |
| [Middle stride 4](12-Middle-Stride4-CE3.149637-7h28m/) | 3.149637 | 7:28:49 | 18,310 | 2,999,910,400 | 30.38 | 61.86 | 50.67 | 24.23 |
| [Multirate copy](13-Multirate-Copy-CE3.223471-4h47m/) † | 3.223471 | 4:47:33 | 14,000 | 2,293,760,000 | 30.70 | 61.75 | 47.52 | 24.15 |
| [Conditional values](14-Conditional-Values-CE3.306966-4h07m/) † | 3.306966 | 4:07:00 | 6,500 | 1,064,960,000 | 30.20 | 62.19 | 48.44 | 26.11 |

† Training stopped early. The controller ended multirate copy during cooldown and conditional supervision before cooldown. The width-384 runs include the first failed batch in their exposure totals.

‡ Training stopped at the first scheduled validation below the upstream v1.1.0 reference loss of 3.008244. Fast16 stopped 560 updates before the scheduled end, reference accelerated MTP 810 and reference original MTP 310.

§ [Reference runs](../resources/reference-runs/). All four train on the 18,310-update schedule of the baseline at 350 W and stop at the first scheduled validation at or below the target. Fast16 ran first, on its own RTX 3090. The other three ran later, one after another on a second RTX 3090. The reference baseline did not reach the target.

Times are hours, minutes and seconds. Benchmark scores are percentages. HellaSwag and ARC-Challenge use length-normalized accuracy. PIQA and ARC-Easy use raw accuracy. Source folders include the recorded training arguments and commit identifiers. Four numbered index entries point to the principal implementations at the root.

## Comparisons worth making

- **Same GPU, same schedule.** Compare [reference accelerated MTP](15-Reference-Accelerated-MTP-CE3.002041-7h39m/), [reference original MTP](16-Reference-Original-MTP-CE3.003684-10h33m/) and the [reference baseline](17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/). Only the recipe differs. Both MTP runs reached the target and the baseline did not.
- **Training target alone.** Compare [reference original MTP](16-Reference-Original-MTP-CE3.003684-10h33m/) with the [reference baseline](17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/). Throughput is equal, and MTP leads at every validation from update 3,000.
- **Two fast recipes.** Compare [reference accelerated MTP](15-Reference-Accelerated-MTP-CE3.002041-7h39m/) with [Fast16](../04-Fast16/). They share the schedule, peak rates and power limit, but not the GPU.
- **Execution and rates.** Compare [Fast16](../04-Fast16/) with the [baseline](../01-Baseline-MiniPLE/). They share the architecture, data order and schedule. FP16 execution and doubled peak rates changed together.
- **Supervision at a short horizon.** Compare [original MTP](../03-Original-MTP/) with the [matched control](09-Matched-Dense-Control-CE3.093945-5h58m/). Their token budget and cooldown agree.
- **Scoring cost.** Compare the [short dense model](10-Short-Dense-CE3.101557-5h38m/) with [earlier exact scoring](11-Early-Full-Vocabulary-CE3.101658-5h50m/) at the same 8,750 updates.
- **Optimization.** Compare [12,000 updates](04-Accelerated-MTP-12k-CE3.045745-5h32m/) with the [72% schedule](../02-Accelerated-MTP/). Rate and horizon both changed.
- **Architecture.** Compare [context exchange](07-Width384-Context-Exchange-CE3.088946-7h13m/) with its [narrow parent](08-Width384-Ngram-CE3.090507-7h01m/). The branches share 9,155 updates.
