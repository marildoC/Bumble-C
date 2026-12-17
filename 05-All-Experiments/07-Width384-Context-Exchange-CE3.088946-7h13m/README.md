# Width 384 · exchange

[Project](../../) · [All experiments](../) · [Model](src/model.py) · [Trainer](src/train.py) · [Config](configs/training.json)

**Narrow central blocks · context exchange** · 147.0M parameters · RTX 3090 · 300 W limit

## What it tests

Forks [Width 384 · n-grams](../08-Width384-Ngram-CE3.090507-7h01m/) at update 9,155 (14 middle blocks narrowed to 384 active / 256 bypassed channels, 4 query heads, MLP width 1,536, plus hashed bigram/trigram embeddings) and inserts six zero-initialized projections in blocks 6, 10, and 14 so active and bypassed channels can exchange information without perturbing the initial function.

## Results

| Val CE ↓ | Perplexity | Wall time | Updates | Tokens |
|--:|--:|--:|--:|--:|
| **3.088946** | 21.954 | 7:13:18 | 18,309 | 3.00B |

![Validation CE over training time](results/learning.png)

| Task | Score | Δ vs local control |
|:--|--:|--:|
| HellaSwag | 31.40% | -1.11 pp |
| PIQA | 63.49% | -0.71 pp |
| ARC-Easy | 52.15% | -1.68 pp |
| ARC-Challenge | 25.09% | -1.37 pp |

**Takeaway:** Recovered only `0.001562 CE` over its narrow parent at +11m 36s cost (including cold restart), while all four zero-shot scores dropped. *(Total includes one failed initial batch: 163,840 tokens / 400 s.)*

---

**Lineage:** [First attempt](../08-Width384-Ngram-CE3.090507-7h01m/configs/first-attempt.patch) → 1–9,155 ([parent](../08-Width384-Ngram-CE3.090507-7h01m/src/)) → 9,156–18,309 ([`0c03659829`](src/)).  
**Records:** [Validation](results/validation.csv) · [Events](results/training.jsonl) · [Benchmarks](results/benchmarks.json) · [Execution](configs/execution.json) · [Lineage](configs/lineage.json) · [Integrity](configs/source.json) · [Guide](../../resources/)  
*Weights and intermediate parent states are outside the 4-model reference release.*
