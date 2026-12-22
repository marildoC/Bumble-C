# All experiments


[Project](../) · [Download results.csv](results.csv) · [Reproduction guide](../resources/)

Master index of all **17 recorded runs**. Row 1 is the local 300 W baseline control; the remaining 16 runs are sorted by validation CE (lowest first). Click any run name for its code, curve, and detailed metrics.

**Status.** Only the four reference runs are Track C results. Every other row is an **exploratory run, not a Track C result**. These runs used code with the earlier course target (3.0081611946225166), power limits of 300–310 W, mostly schedules shortened to a time budget of about six hours (the reproduced baseline, the width-384 and the stride-4 runs used the full token budget) and, in several cases, branches from shared parent checkpoints. None saved a first-crossing checkpoint under the current rule, and none reached 3.008244. They explain how the final recipes were chosen ([details](../README.md#which-results-count-for-track-c)).

| Run | Val CE ↓ | Wall time | Updates | Tokens | HellaSwag | PIQA | ARC-E | ARC-C |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| [MiniPLE baseline](../01-Baseline-MiniPLE/) | 3.009509 | 11:29:14 | 18,310 | 3.00B | 32.50 | 64.20 | 53.83 | 26.45 |
| [Reference accelerated MTP](15-Reference-Accelerated-MTP-CE3.002041-7h39m/) `Track C` ‡ | **3.002041** | 7:39:53 | 17,500 | 2.87B | 33.30 | **65.23** | 53.75 | 26.28 |
| [Fast16](../04-Fast16/) `Track C` ‡ | 3.002137 | 7:17:06 | 17,750 | 2.91B | **33.64** | 63.98 | 53.87 | 25.34 |
| [Reference original MTP](16-Reference-Original-MTP-CE3.003684-10h33m/) `Track C` ‡ | 3.003684 | 10:33:21 | 18,000 | 2.95B | 33.11 | 64.91 | **54.04** | 25.26 |
| [Reference baseline](17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/) `Track C` | 3.009984 | 10:41:04 | 18,310 | 3.00B | 33.19 | 64.04 | 53.75 | 25.26 |
| [Accelerated MTP · 72%](../02-Accelerated-MTP/) | 3.016630 | **5:44:26** | 12,250 | 2.01B | 32.58 | 64.47 | 52.95 | 25.51 |
| [Accelerated MTP · 12k](04-Accelerated-MTP-12k-CE3.045745-5h32m/) | 3.045745 | 5:32:10 | 12,000 | 1.97B | 31.80 | 64.25 | 52.10 | 24.40 |
| [Complementary MTP](05-Complementary-MTP-CE3.083027-5h54m/) | 3.083027 | 5:54:38 | 9,250 | 1.52B | 31.31 | 62.40 | 51.52 | **26.54** |
| [Original MTP](../03-Original-MTP/) | 3.084107 | 5:46:48 | 9,250 | 1.52B | 31.41 | 63.22 | 52.44 | 25.34 |
| [Width 384 · exchange](07-Width384-Context-Exchange-CE3.088946-7h13m/) | 3.088946 | 7:13:18 | 18,309 | 3.00B | 31.40 | 63.49 | 52.15 | 25.09 |
| [Width 384 · n-grams](08-Width384-Ngram-CE3.090507-7h01m/) | 3.090507 | 7:01:42 | 18,309 | 3.00B | 31.53 | 63.66 | 52.44 | 25.85 |
| [Matched dense control](09-Matched-Dense-Control-CE3.093945-5h58m/) | 3.093945 | 5:58:26 | 9,250 | 1.52B | 31.27 | 63.28 | 51.35 | 24.49 |
| [Short dense](10-Short-Dense-CE3.101557-5h38m/) | 3.101557 | 5:38:31 | 8,750 | 1.43B | 30.75 | 63.11 | 50.88 | 25.26 |
| [Early full vocabulary](11-Early-Full-Vocabulary-CE3.101658-5h50m/) | 3.101658 | 5:50:02 | 8,750 | 1.43B | 30.67 | 63.17 | 50.80 | 25.09 |
| [Middle stride 4](12-Middle-Stride4-CE3.149637-7h28m/) | 3.149637 | 7:28:49 | 18,310 | 3.00B | 30.38 | 61.86 | 50.67 | 24.23 |
| [Multirate copy](13-Multirate-Copy-CE3.223471-4h47m/) † | 3.223471 | 4:47:33 | 14,000 | 2.29B | 30.70 | 61.75 | 47.52 | 24.15 |
| [Conditional values](14-Conditional-Values-CE3.306966-4h07m/) † | 3.306966 | 4:07:00 | 6,500 | 1.06B | 30.20 | 62.19 | 48.44 | 26.11 |

**Legend:** `Track C` = [Reference runs](../resources/reference-runs/) (18,310-update schedule, 350 W; Fast16 on GPU A, the other three sequentially on GPU B). **‡** Stopped early at first validation `≤ 3.008244` (Fast16 −560 updates, Ref. Accel. MTP −810, Ref. Orig. MTP −310). **†** Stopped early by training controller. Zero-shot scores are `%` (length-normalized for HellaSwag/ARC-C, raw for PIQA/ARC-E); bold marks the best score per column. Exact token counts are in [results.csv](results.csv) (width-384 totals include one failed batch).

## Key pairwise comparisons

- **Same GPU, same schedule:** [Reference accelerated MTP](15-Reference-Accelerated-MTP-CE3.002041-7h39m/), [Reference original MTP](16-Reference-Original-MTP-CE3.003684-10h33m/), and [Reference baseline](17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/) isolate the recipe on one RTX 3090 — both MTP runs beat the target; the baseline misses it.
- **MTP objective:** [Original MTP](../03-Original-MTP/) vs. [Matched dense control](09-Matched-Dense-Control-CE3.093945-5h58m/) isolates it (both NorMuon, short horizon, −0.0098 CE). [Reference original MTP](16-Reference-Original-MTP-CE3.003684-10h33m/) vs. [Reference baseline](17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/) tests MTP together with NorMuon on the full horizon at identical throughput.
- **Two fast recipes:** [Fast16](../04-Fast16/) vs. [Reference accelerated MTP](15-Reference-Accelerated-MTP-CE3.002041-7h39m/) (same schedule, peak LRs, and 350 W limit; different physical GPUs).
- **Execution & LRs vs. baseline:** [Fast16](../04-Fast16/) vs. [Reference baseline](17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/) (identical model, data order, schedule, stopping rule and 350 W limit; FP16 kernels + 2× LRs; different physical GPUs).
- **6h-budget schedule tuning:** [Accelerated MTP · 72%](../02-Accelerated-MTP/) vs. [Accelerated MTP · 12k](04-Accelerated-MTP-12k-CE3.045745-5h32m/) (−0.0291 CE from doubled peak rates, the 72% stage and +250 updates, changed together).
- **Vocabulary scoring cost:** [Short dense](10-Short-Dense-CE3.101557-5h38m/) vs. [Early full vocabulary](11-Early-Full-Vocabulary-CE3.101658-5h50m/) (+11m 31s for negligible CE change).
- **Narrow middle blocks:** [Width 384 · exchange](07-Width384-Context-Exchange-CE3.088946-7h13m/) vs. [Width 384 · n-grams](08-Width384-Ngram-CE3.090507-7h01m/) (forked at update 9,155).
