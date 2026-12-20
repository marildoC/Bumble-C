# Width 384 · n-grams

[Project](../../) · [All experiments](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Config](configs/training.json)

**Narrow central blocks · hashed n-grams** · 146.4M parameters · RTX 3090 · 300 W limit

## What it tests

Tests architectural narrowing to train the full 3.00B-token schedule in ~7 hours: blocks 3–16 process 384 of 640 channels (4 query heads, MLP width 1,536) while 256 channels bypass and rejoin before the last two blocks, supplemented by hashed bigram/trigram embeddings. Uses the baseline vocabulary and cooldown schedule.

## Results

| Val CE ↓ | Perplexity | Wall time | Updates | Tokens |
|--:|--:|--:|--:|--:|
| **3.090507** | 21.988 | 7:01:42 | 18,309 | 3.00B |

![Validation CE over training time](results/learning.png)

| Task | Score | Δ vs local control |
|:--|--:|--:|
| HellaSwag | 31.53% | -0.98 pp |
| PIQA | 63.66% | -0.54 pp |
| ARC-Easy | 52.44% | -1.39 pp |
| ARC-Challenge | 25.85% | -0.60 pp |

**Takeaway:** Finished the full token budget in 7h 02m but ended `0.080999 CE` worse than the dense baseline—[Original MTP](../../03-Original-MTP/) achieved better CE using half as many tokens. *(Total includes one failed initial batch: 163,840 tokens / 400 s; see [first-attempt patch](configs/first-attempt.patch).)*

---

**Records:** [Source (`8972fcc2a8`)](src/) · [Validation](results/validation.csv) · [Events](results/training.jsonl) · [Benchmarks](results/benchmarks.json) · [Execution](configs/execution.json) · [Lineage](configs/lineage.json) · [Integrity](configs/source.json) · [Guide](../../resources/)  
*Weights are outside the 4-model reference release.*
