# Reference original MTP

[Project](../../) · [All experiments](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Config](configs/training.json)

**Dense decoder · temporary MTP on reference schedule** · 146.5M parameters · RTX 3090 · 350 W limit

> One of the four 350 W [reference runs](../../resources/reference-runs/) — tests **temporary MTP with NorMuon** at baseline throughput and learning rates (the baseline uses Muon; the short-horizon [MTP vs. control pair](../09-Matched-Dense-Control-CE3.093945-5h58m/) isolates MTP), reaching the `3.008244` target at update 18,000 (**3.003684 CE** in **10:33:21**).

## Recipe

Applies the [original MTP](../../03-Original-MTP/) recipe (BF16 execution, NorMuon, temporary 3-token weights fading out at updates 1,500 and 3,000) to the baseline's 18,310-update schedule via [`matched-schedule.patch`](configs/matched-schedule.patch). Uses baseline peak learning rates (NorMuon `0.0008`, AdamW `0.0006`), 62-update warmup, linear decay from update 12,817, and `10,240 → 14,336 → 32,768` vocabulary stages.

## Validation & throughput

| Val CE ↓ | Perplexity | Wall time | Updates | Tokens |
|--:|--:|--:|--:|--:|
| **3.003684** | 20.160 | 10:33:21 | 18,000 | 2.95B |

Primary timer (process launch → saved target checkpoint) as shown; secondary timer (training start → same checkpoint) `10:33:15`. Parameters: `146,496,016` total, trainable, active per token and deployed. MTP adds no parameters. Single seed (1337), development-set result on the public validation set.

![Validation CE over training time](results/learning.png)

**Course plots:** [CE vs consumed tokens](results/plots/ce-vs-tokens.png) · [CE vs elapsed time](results/plots/ce-vs-time.png) · [Training objectives by type and candidate count](results/plots/training-loss.png). Each plot marks the target and the schedule and data boundaries, overlays the reference baseline, and is drawn from `results/validation.csv` and `results/training.jsonl` by `resources/figures.py`.

Crossed the target 310 updates early (up from `3.009226` at 17,750). After trailing while auxiliary targets were active, it led the [reference baseline](../17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/) at every validation from update 3,000 onward (`−0.010905 CE` at 18,000) at identical throughput. Frozen evaluation reproduced trainer CE exactly ([evaluation](results/evaluation.json)).

| Vocabulary phase | Ref. original MTP | Ref. baseline (same GPU) | Ratio |
|:--|--:|--:|--:|
| 10,240 candidates | 83,004 tok/s | 82,949 tok/s | 1.00× |
| 14,336 candidates | 81,456 tok/s | 82,067 tok/s | 0.99× |
| Full 32,768 | 72,808 tok/s | 73,202 tok/s | 0.99× |

Peak memory: 19.25 GiB allocated (20.41 GiB reserved).

## Zero-shot evaluation

| Task | Score | Δ vs reference baseline |
|:--|--:|--:|
| HellaSwag | 33.11% | -0.08 pp |
| PIQA | 64.91% | +0.87 pp |
| ARC-Easy | **54.04%** | +0.29 pp |
| ARC-Challenge | 25.26% | +0.00 pp |

Highest ARC-Easy score in Bumble-C (single-seed SEs 0.47–1.27 pp).

[Validation CSV](results/validation.csv) · [Training events](results/training.jsonl) · [Raw metrics](results/metrics.jsonl) · [Target crossing](results/target.json) · [Benchmarks](results/benchmarks.json) · [Course result metadata](results/result.json) · [Suite ledger](../../resources/reference-runs/LEDGER.md)

---

**Records:** [Source (`0f486f8302`)](src/) + [patch](configs/matched-schedule.patch) · [Execution](configs/execution.json) · [Lineage](configs/lineage.json) · [Integrity](configs/source.json) · [Reproduce this run](../../resources/README.md#reproduce-the-reference-runs)  
**Checkpoint:** [Download `reference-original-mtp-18000.pt`](https://github.com/marildoC/Bumble-C/releases/download/models-v1.0/reference-original-mtp-18000.pt) · [Load & verify](checkpoints/)
