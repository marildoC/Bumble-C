# Original MTP


[Project](../) · [All experiments](../05-All-Experiments/) · [Model](src/model.py) · [Trainer](src/train.py) · [Config](configs/training.json) · [Ledger](LEDGER.md) · [Demonstration](DEMONSTRATION.md)

**Dense decoder · temporary multi-token supervision** · 146.5M parameters · RTX 3090 · 310 W limit

> Principal **short-horizon (9,250-update)** MTP study validating the training objective against a matched single-token control. **Exploratory run, not a Track C result.** It used the earlier target and did not save a first-crossing checkpoint. For the full 350 W schedule that reached the course target (**3.003684 CE** in **10:33:21**), see [Reference original MTP](../05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m/).

## Method

One shared softmax output scores the next three tokens at each eligible position with initial relative weights `4:2:1`, masking unavailable labels at boundaries ([objective](src/future_supervision.py), [run controls](src/future_run.py)). The third-token weight decays linearly to zero by update 1,500 and the second-token weight by update 3,000; the final 6,250 updates and all inference use standard next-token prediction.

Uses NorMuon for hidden matrices, 10,240 sampled candidates through update 6,500, and a 2,750-update full-vocabulary square-root cooldown (with synthetic Q&A/style data in the final 95 updates).

## Validation

| Val CE ↓ | Perplexity | Wall time | Updates | Tokens |
|--:|--:|--:|--:|--:|
| **3.084107** | 21.848 | 5:46:48 | 9,250 | 1.52B |

![Validation CE over training time](results/learning.png)

Beat the [matched single-token control](../05-All-Experiments/09-Matched-Dense-Control-CE3.093945-5h58m/) by **`0.009838 CE`** at identical horizon and token count, leading at every validation from update 3,000 onward. It also scored slightly higher on HellaSwag, ARC-Easy and ARC-Challenge, by margins within the standard errors. Both runs use NorMuon, so this pair isolates the MTP objective.

## Zero-shot evaluation

| Task | Score | Δ vs local control |
|:--|--:|--:|
| HellaSwag | 31.41% | -1.10 pp |
| PIQA | 63.22% | -0.98 pp |
| ARC-Easy | 52.44% | -1.39 pp |
| ARC-Challenge | 25.34% | -1.11 pp |

[Validation CSV](results/validation.csv) · [Training events](results/training.jsonl) · [Benchmarks](results/benchmarks.json) · [Item scores](results/item-scores.csv)

---

**Records:** [Source (`0f486f8302`)](src/) · [Execution](configs/execution.json) · [Lineage](configs/lineage.json) · [Integrity](configs/source.json) · [Reproduction guide](../resources/)  
**Checkpoint:** Weights of this local run are not released; closest released state is [Reference original MTP](../05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m/) — [Download `reference-original-mtp-18000.pt`](https://github.com/marildoC/Bumble-C/releases/download/models-v1.0/reference-original-mtp-18000.pt) · [Load & verify](../05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m/checkpoints/)
