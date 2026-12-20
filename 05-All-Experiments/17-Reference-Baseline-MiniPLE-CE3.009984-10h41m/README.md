# Reference baseline

[Project](../../) · [All experiments](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Config](configs/training.json)

**Dense decoder · MiniPLE reference recipe** · 146.5M parameters · RTX 3090 · 350 W limit

> One of the four 350 W [reference runs](../../resources/reference-runs/) — repeats the [MiniPLE baseline](../../01-Baseline-MiniPLE/) on the same GPU and schedule as the two reference MTP runs. Finished at **3.009984 CE** in **10:41:04** (`0.001740 CE` above target).

## Recipe

Unchanged MiniPLE architecture, data order, BF16 execution, Muon (`0.0008`) / AdamW (`0.0006`) peak rates, 62-update warmup, 18,310-update schedule, and `10,240 → 14,336 → 32,768` vocabulary stages. [`matched-schedule.patch`](configs/matched-schedule.patch) only adds target-stopping instrumentation at `3.008244` without changing training.

## Validation & throughput

| Val CE ↓ | Perplexity | Wall time | Updates | Tokens |
|--:|--:|--:|--:|--:|
| **3.009984** | 20.287 | 10:41:04 | 18,310 | 3.00B |

Primary timer (process launch → saved endpoint checkpoint) as shown; secondary timer (training start → same checkpoint) `10:40:58`. Parameters: `146,496,016` total, trainable, active per token and deployed. Single seed (1337), development-set result on the public validation set.

![Validation CE over training time](results/learning.png)

**Course plots:** [CE vs consumed tokens](results/plots/ce-vs-tokens.png) · [CE vs elapsed time](results/plots/ce-vs-time.png) · [Training objectives by type and candidate count](results/plots/training-loss.png). Each plot marks the target and the schedule and data boundaries, overlays the reference baseline, and is drawn from `results/validation.csv` and `results/training.jsonl` by `resources/figures.py`.

Ended `0.000475 CE` above the local 300 W [reproduced baseline](../../01-Baseline-MiniPLE/) (`3.009509` in `11:29:14`), running 48 minutes faster. The recipe is identical, so the difference reflects the GPU and its 350 W power limit. Frozen evaluation reproduced trainer CE exactly ([evaluation](results/evaluation.json)).

| Vocabulary phase | Ref. baseline (350 W) | Local baseline (300 W) | Ratio |
|:--|--:|--:|--:|
| 10,240 candidates | 82,949 tok/s | 76,970 tok/s | 1.08× |
| 14,336 candidates | 82,067 tok/s | 75,847 tok/s | 1.08× |
| Full 32,768 | 73,202 tok/s | 68,454 tok/s | 1.07× |

Peak memory: 19.24 GiB allocated (20.15 GiB reserved).

## Zero-shot evaluation

| Task | Score | Δ vs local control |
|:--|--:|--:|
| HellaSwag | 33.19% | +0.69 pp |
| PIQA | 64.04% | -0.16 pp |
| ARC-Easy | 53.75% | -0.08 pp |
| ARC-Challenge | 25.26% | -1.19 pp |

Comparison against the identical-recipe local 300 W baseline illustrates run-to-run variance (SEs 0.47–1.27 pp).

[Validation CSV](results/validation.csv) · [Training events](results/training.jsonl) · [Raw metrics](results/metrics.jsonl) · [Endpoint record](results/target.json) · [Benchmarks](results/benchmarks.json) · [Course result metadata](results/result.json) · [Suite ledger](../../resources/reference-runs/LEDGER.md)

---

**Records:** [Source (`ee247630da`)](src/) + [patch](configs/matched-schedule.patch) · [Execution](configs/execution.json) · [Lineage](configs/lineage.json) · [Integrity](configs/source.json) · [Reproduce this run](../../resources/README.md#reproduce-the-reference-runs)  
**Checkpoint:** [Download `reference-baseline-miniple-18310.pt`](https://github.com/marildoC/Bumble-C/releases/download/models-v1.0/reference-baseline-miniple-18310.pt) · [Load & verify](checkpoints/)
