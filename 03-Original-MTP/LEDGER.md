# Original MTP · Experiment ledger

MiniPLE trains the decoder to predict the next token at each position. We tested whether asking it to anticipate two additional tokens early in training would improve next-token prediction later. We kept MiniPLE’s 18 decoder blocks, 146,496,016 parameters and single output head.

With multi-token prediction (MTP), we used the same output distribution to score the next three tokens with initial weights of 4:2:1. We excluded auxiliary targets that crossed a document or sequence boundary and normalized the remaining weights. We gradually reduced the third token’s weight to zero by update 1,500 and the second token’s weight to zero by update 3,000. For the remaining 6,250 updates, the model trained exclusively on next-token prediction. Inference still uses the original next-token prediction head.

We replaced Muon with NorMuon for the hidden weight matrices. NorMuon adjusts the size of each row’s update while preserving the overall update norm. We kept AdamW for embeddings and normalization parameters. Both optimizers retained MiniPLE’s 62-update warmup and peak learning rates of 0.0008 for the matrices and 0.0006 for AdamW.

To fit the shorter training budget, we moved the switch to the full 32,768-token vocabulary from update 12,818 to 6,501. We replaced MiniPLE’s 5,493-update linear cooldown with a 2,750-update square-root cooldown. This allowed the model to complete its learning-rate schedule within 9,250 updates.

## Results against MiniPLE

Both runs used the same data order, random seed and batch size of 163,840 tokens per update. We measured validation cross-entropy (CE) on the same 262,144 next-token targets using the full vocabulary. Each run used one RTX 3090, with a 300 W power limit for MiniPLE and 310 W for Original MTP. Elapsed time includes validation and the final checkpoint save.

| Metric | MiniPLE baseline | Original MTP |
|---|---:|---:|
| Updates | 18,310 | 9,250 |
| Training tokens | 2,999,910,400 | 1,515,520,000 |
| Elapsed time | 11:29:14 | 5:46:48 |
| Final validation CE ↓ | 3.009509 | 3.084107 |
| HellaSwag | 32.50% | 31.41% |
| PIQA | 64.20% | 63.22% |
| ARC-Easy | 53.83% | 52.44% |
| ARC-Challenge | 26.45% | 25.34% |

Original MTP used **49.5% fewer training tokens** and **49.7% less time**. At update 9,250, MiniPLE scored 3.260279 CE and Original MTP scored 3.084107. Original MTP had completed cooldown, while MiniPLE was still training at its peak learning rates. MiniPLE reached 3.009509 after its full schedule.

To measure the contribution of multi-token prediction itself, we trained a single-token control with the same optimizer, data order and 9,250-update schedule as Original MTP. The control finished at 3.093945 CE. Original MTP scored lower at every scheduled validation from update 3,000 onward and finished **0.009838 CE lower**. This comparison provides the clearest evidence that the benefit of the extra targets persisted after we removed them.
