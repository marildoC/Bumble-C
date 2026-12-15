# Accelerated MTP · 72% experiment ledger

Our goal was to approach MiniPLE’s validation loss in less time on a single RTX 3090. We kept MiniPLE’s 18-block dense decoder, all 146,496,016 parameters and the single output head. The changes affected training only.

MiniPLE predicts the next token at each position. With multi-token prediction (MTP), we used the same output distribution to score the next three tokens with initial weights of 4:2:1. The third token’s weight reached zero at update 1,500 and the second token’s weight reached zero at update 3,000. The remaining 9,250 updates used ordinary next-token prediction.

To process more tokens per second, we compiled the decoder and moved its main matrix operations from BF16 to FP16. We kept the per-layer embedding projections and vocabulary head in BF16 and the master weights in FP32. We divided the squared-ReLU activations by 16 before storing them in FP16 and multiplied the following projection weights by 16. The two factors cancel in exact arithmetic and give the activations more room within the FP16 range.

We replaced Muon with NorMuon to balance updates across the rows of each hidden weight matrix. We kept AdamW for embeddings and normalization parameters. After a 62-update warmup, the peak rates were 0.0016 for NorMuon and 0.0012 for AdamW, twice MiniPLE’s rates. We held these rates through update 6,000.

At update 6,000, we measured the size of each proposed update relative to the weights it would change. Matching the relative update sizes observed just before cooldown in our earlier 12,000-update run gave us nearly the same multiplier for the hidden matrices, token table and per-layer embeddings. We therefore reduced both learning rates to **72% of their peaks** at update 6,001, preserving the optimizer state. NorMuon continued at 0.001152 and AdamW at 0.000864.

At update 9,501, we switched from 10,240 candidate tokens to the full 32,768-token vocabulary. A 2,750-update square-root cooldown brought both rates to zero at update 12,250. MiniPLE began its 5,493-update linear cooldown at update 12,818.

## Results against MiniPLE

Both runs used the same data order, seed and batch size of 163,840 tokens per update. We measured validation cross-entropy (CE) on the same 262,144 next-token targets using the full vocabulary. Elapsed time includes all training stages, validation and the final checkpoint save.

| Metric | MiniPLE baseline | Accelerated MTP · 72% |
|---|---:|---:|
| Updates | 18,310 | 12,250 |
| Training tokens | 2,999,910,400 | 2,007,040,000 |
| Elapsed time | 11:29:14 | 5:44:26 |
| Median training tokens/s | 76,958 | 105,264 |
| Final validation CE ↓ | 3.009509 | 3.016630 |
| HellaSwag | 32.50% | 32.58% |
| PIQA | 64.20% | 64.47% |
| ARC-Easy | 53.83% | 52.95% |
| ARC-Challenge | 26.45% | 25.51% |

Training throughput rose by **36.8%** across 300 steady measurement windows between updates 3,001 and 6,000. Both runs used next-token prediction with 10,240 candidates during this period. Each used one RTX 3090, with a 300 W power limit for MiniPLE and 310 W for Accelerated MTP.

At update 12,250, MiniPLE scored 3.189806 CE and Accelerated MTP scored 3.016630. Only Accelerated MTP had completed cooldown at that point. Over their full schedules, Accelerated MTP used **33.1% fewer training tokens** and **50.0% less time**, finishing **0.007121 CE above** MiniPLE. Its zero-shot scores were slightly higher on HellaSwag and PIQA, while MiniPLE scored higher on both ARC tasks.
