# Reference runs

[Project](../../) · [All experiments](../../05-All-Experiments/) · [Suite report](MATCHED_REPORT.md) · [Suite summary](matched_summary.json) · [Ledger](LEDGER.md)

The four reference runs train **Baseline**, **Fast16**, **Original MTP**, and **Accelerated MTP** from scratch on the 18,310-update baseline schedule at **350 W** on an RTX 3090, stopping at the first scheduled validation at or below the course target (**3.008244 CE**, upstream v1.1.0 reference loss).

| Run | Target | Update | Val CE ↓ | Wall time | HellaSwag | PIQA | ARC-E | ARC-C |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| [Fast16](../../04-Fast16/) | reached | 17,750 | 3.002137 | **7:17:06** | **33.64** | 63.98 | 53.87 | 25.34 |
| [Reference accelerated MTP](../../05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/) | reached | 17,500 | **3.002041** | 7:39:53 | 33.30 | **65.23** | 53.75 | **26.28** |
| [Reference original MTP](../../05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m/) | reached | 18,000 | 3.003684 | 10:33:21 | 33.11 | 64.91 | **54.04** | 25.26 |
| [Reference baseline](../../05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/) | missed | 18,310 | 3.009984 | 10:41:04 | 33.19 | 64.04 | 53.75 | 25.26 |

## Suite procedure (`rtx3090_matched_all`)

[Fast16](../../04-Fast16/) ran first on one rented RTX 3090. The other three ran sequentially (~31 h total) on a second rented RTX 3090 with cold compiler caches and a shared corpus ([suite plan](suite.json)):

1. Ran the repository unit tests on GPU ([log](gpu-unit-tests.txt)).
2. Materialized each published snapshot, verified SHA-256 digests, and applied `configs/matched-schedule.patch` (`--stop-on-target` + `--matched-schedule`; [record](materialized.json)).
3. Prepared the 3B corpus once and verified stream/tokenizer/validation digests against published hashes ([verification](data-verify.json)).
4. Ran a 250-update pilot before each full run.
5. Installed the pinned evaluation harness without modifying PyTorch ([record](harness.json)) and scored each submission checkpoint (`target.pt` or endpoint) on frozen CE (BF16, batch 20) and all four zero-shot tasks (batch 8, full sets).
6. Verified all acceptance gates (frozen CE within `1e-3` of trainer CE, complete benchmarks, clean completion).

## Comparability

All four runs share schedule, stopping rule, data order, seed (`1337`), 350 W power limit, and evaluation protocol, while keeping each recipe's precision, batch geometry, and peak learning rates. The three suite runs share the exact same physical GPU, corpus preparation, and compiler setup (4 Inductor compile threads vs. 8 for Fast16). Fast16 vs. suite timing comparisons therefore include cross-GPU variance; all runs are single-seed.
