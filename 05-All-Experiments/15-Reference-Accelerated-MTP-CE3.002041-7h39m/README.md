# Reference accelerated MTP

[Project](../../) · [All experiments](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Config](configs/training.json)

**Dense decoder · temporary MTP + FP16 execution on reference schedule** · 146.5M parameters · RTX 3090 · 350 W limit

> One of the four 350 W [reference runs](../../resources/reference-runs/) — **lowest validation CE (`3.002041`)** across all Bumble-C models (0.0001 below Fast16, within noise), reaching the `3.008244` target 810 updates early in **7:39:53**.

## Recipe

Applies the [accelerated MTP](../../02-Accelerated-MTP/) decoder, FP16 range-scaled execution, NorMuon, and temporary 3-token supervision (through update 3,000) to the baseline's 18,310-update schedule via [`matched-schedule.patch`](configs/matched-schedule.patch) (no 72% mid-run drop). NorMuon (`0.0016`) and AdamW (`0.0012`) warm up for 62 updates, stay flat through update 12,817, then decay linearly; vocabulary expands `10,240 → 14,336` (10,437) `→ 32,768` (12,817).

## Validation & throughput

| Val CE ↓ | Perplexity | Wall time | Updates | Tokens |
|--:|--:|--:|--:|--:|
| **3.002041** | 20.127 | 7:39:53 | 17,500 | 2.87B |

Primary timer (process launch → saved target checkpoint) as shown; secondary timer (training start → same checkpoint) `7:39:48`. Parameters: `146,496,016` total, trainable, active per token and deployed. MTP adds no parameters. Single seed (1337), development-set result on the public validation set.

![Validation CE over training time](results/learning.png)

**Course plots:** [CE vs consumed tokens](results/plots/ce-vs-tokens.png) · [CE vs elapsed time](results/plots/ce-vs-time.png) · [Training objectives by type and candidate count](results/plots/training-loss.png). Each plot marks the target and the schedule and data boundaries, overlays the reference baseline, and is drawn from `results/validation.csv` and `results/training.jsonl` by `resources/figures.py`.

Crossed the target at update 17,500 (up from `3.010061` at 17,250) and led the [reference baseline](../17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/) at every validation from update 3,000 onward (`−0.024569 CE` at 17,500). Frozen evaluation reproduced trainer CE exactly ([evaluation](results/evaluation.json)).

| Vocabulary phase | Ref. accelerated MTP | Ref. baseline (same GPU) | Speedup |
|:--|--:|--:|--:|
| 10,240 candidates | **110,712 tok/s** | 82,949 tok/s | 1.33× |
| 14,336 candidates | **107,513 tok/s** | 82,067 tok/s | 1.31× |
| Full 32,768 | **96,034 tok/s** | 73,202 tok/s | 1.31× |

Peak memory: 19.71 GiB allocated (19.75 GiB reserved).

## Zero-shot evaluation

| Task | Score | Δ vs reference baseline |
|:--|--:|--:|
| HellaSwag | 33.30% | +0.11 pp |
| PIQA | **65.23%** | +1.20 pp |
| ARC-Easy | 53.75% | +0.00 pp |
| ARC-Challenge | **26.28%** | +1.02 pp |

Matched or beat the reference baseline on all four tasks (highest PIQA in Bumble-C; single-seed SEs 0.47–1.29 pp).

[Validation CSV](results/validation.csv) · [Training events](results/training.jsonl) · [Raw metrics](results/metrics.jsonl) · [Target crossing](results/target.json) · [Benchmarks](results/benchmarks.json) · [Course result metadata](results/result.json) · [Suite ledger](../../resources/reference-runs/LEDGER.md)

---

**Records:** [Source (`55c0438047`)](src/) + [patch](configs/matched-schedule.patch) · [Execution](configs/execution.json) · [Lineage](configs/lineage.json) · [Integrity](configs/source.json) · [Reproduce this run](../../resources/README.md#reproduce-the-reference-runs)  
**Checkpoint:** [Download `reference-accelerated-mtp-17500.pt`](https://github.com/marildoC/Bumble-C/releases/download/models-v1.0/reference-accelerated-mtp-17500.pt) · [Load & verify](checkpoints/)
