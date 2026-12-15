# Accelerated MTP · 72% experiment ledger

## 1. Establishing the MiniPLE baseline

We first trained the 18-block MiniPLE decoder from scratch on one RTX 3090. After 18,310 updates and nearly three billion training tokens, it reached **3.009509 validation cross-entropy (CE) in 11:29:14**. We wanted to approach that score in roughly half the time while keeping the same 146,496,016 parameters and inference architecture.

Throughout the study, we measured ordinary next-token CE over the same 262,144 validation positions using the full vocabulary. Lower CE indicates better predictions.

## 2. Setting the time budget with Original MTP

We replaced Muon with NorMuon to balance updates across the rows of each hidden weight matrix. We kept AdamW for embeddings and normalization parameters. With an earlier switch to full-vocabulary training and a 2,750-update square-root cooldown, the shorter single-token run reached **3.101557 CE in 8,750 updates**.

We then extended the schedule to 9,250 updates and introduced temporary multi-token prediction (MTP). The existing output head learned from the next three tokens with initial weights of 4:2:1. We reduced the third token’s weight to zero by update 1,500 and the second token’s weight to zero by update 3,000. Training continued with next-token prediction alone.

Original MTP reached **3.084107 CE in 5:46:48**. A single-token control with the same optimizer, data order and schedule scored 3.093945. The 0.009838 CE advantage at equal token exposure gave us a reason to keep the early multi-token objective. We used Original MTP’s elapsed time as the budget for the next stage.

## 3. Using faster execution to train for 12,000 updates

We compiled the decoder and moved its main matrix operations from BF16 to FP16. We kept the per-layer embedding projections and vocabulary head in BF16 and the master weights in FP32. To reduce the risk of overflow, we divided the squared-ReLU activations by 16 before storing them in FP16 and multiplied the following projection weights by 16. The two factors cancel in exact arithmetic.

During updates 3,001–6,000, median throughput rose from **78,263 to 104,600 tokens per second**. Both runs used next-token prediction with 10,240 candidates during this period. We used the time saved to train for 2,750 additional updates before starting the same 2,750-update full-vocabulary cooldown.

With the original peak learning rates, the first accelerated run finished at **3.045745 CE in 5:32:10**. It improved on Original MTP by 0.038362 CE and finished sooner. We next tested whether changing the learning rates could improve how much the model learned from the same number of tokens.

## 4. Testing higher learning rates at equal token exposure

We compared two 5,500-update schedules. The first retained the original peak learning rates of 0.0008 for NorMuon and 0.0006 for AdamW. The second doubled them to 0.0016 and 0.0012. Both used the same data, 62-update warmup and 1,250-update cooldown.

At update 4,250, just before cooldown, the higher rates led by 0.012847 CE. By update 5,500, the original rates had reached **3.175681 CE** and the doubled rates **3.139063 CE**. The lead grew to **0.036619 CE** during cooldown.

To use the stronger start for a longer run, we returned to the doubled-rate checkpoint at **update 4,250**, before the short cooldown began. We kept both rates at their peaks through update 6,000. At that point, the model scored 3.313568 CE against 3.318026 for the first accelerated run. The smaller lead of 0.004458 prompted us to examine how large the optimizer updates had become relative to the weights.

## 5. Selecting the 72% schedule and completing 12,250 updates

We compared the relative update sizes at update 6,000 with those measured just before cooldown in the first accelerated run. Matching that reference suggested scaling the current learning rates to 72.0% for the hidden matrices, 72.2% for the token table and 71.6% for the per-layer embeddings. The estimates were close enough to use **one multiplier of 0.72** for both optimizers.

At update 6,001, we reduced NorMuon to 0.001152 and AdamW to 0.000864, retaining their accumulated moments. At update 9,250, the elapsed time was below the cutoff we had set for extending the run. That left room for another 250 updates before cooldown, bringing the planned total from 12,000 to 12,250.

At update 9,501, we switched to all 32,768 vocabulary entries and began a 2,750-update square-root cooldown. At update 10,500, the model scored **3.070966 CE after 4:50:04**, the first scheduled validation below Original MTP’s final CE. It reached 3.019398 at update 12,000 and finished at **3.016630 CE in 5:44:26**.

## Final comparison

The final model improved on the first accelerated run by **0.029115 CE**. That difference includes the higher early rates, the 72% transition and 250 additional updates. Compared with MiniPLE, it used **33.1% fewer tokens** and **50.0% less elapsed time**, finishing **0.007121 CE above** the baseline. Its zero-shot scores were slightly higher on HellaSwag and PIQA, while MiniPLE scored higher on both ARC tasks.

The table compares the four main runs. Elapsed time covers training from initialization through the final checkpoint save. For resumed runs, we counted the earlier training stages once. Throughput is the median across 300 steady measurement windows from updates 3,001–6,000. MiniPLE ran at 300 W and the MTP models at 310 W. We calculated CE differences before rounding.

| Metric | MiniPLE baseline | Original MTP | Accelerated MTP · 12k | Accelerated MTP · 72% |
|---|---:|---:|---:|---:|
| Updates | 18,310 | 9,250 | 12,000 | 12,250 |
| Training tokens | 2,999,910,400 | 1,515,520,000 | 1,966,080,000 | 2,007,040,000 |
| Elapsed time | 11:29:14 | 5:46:48 | 5:32:10 | 5:44:26 |
| Median training tokens/s | 76,958 | 78,263 | 104,600 | 105,264 |
| **Final validation CE ↓** | **3.009509** | **3.084107** | **3.045745** | **3.016630** |
| HellaSwag | 32.50% | 31.41% | 31.80% | 32.58% |
| PIQA | 64.20% | 63.22% | 64.25% | 64.47% |
| ARC-Easy | 53.83% | 52.44% | 52.10% | 52.95% |
| ARC-Challenge | 26.45% | 25.34% | 24.40% | 25.51% |
