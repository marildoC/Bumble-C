# Original MTP · Experiment ledger

## 1. Establishing the MiniPLE baseline

We first trained MiniPLE from scratch on one RTX 3090. Its 18-block dense decoder used a single output head to predict the next token at each position. After 18,310 updates and nearly three billion training tokens, it reached **3.009509 validation cross-entropy (CE) in 11:29:14**.

We wanted to find out how much of that performance we could recover in roughly half the time. We kept the decoder and all 146,496,016 parameters unchanged. Throughout the study, we measured ordinary next-token CE over the same 262,144 validation positions using the full vocabulary. Lower CE indicates better predictions.

## 2. Completing a shorter single-token run

Halfway through training, MiniPLE was still using its peak learning rates. Its 5,493-update linear cooldown began only at update 12,818. For a shorter run, we wanted to give the model a complete cooldown within the available time. We first tested a change to the optimizer, then built the shorter schedule around that checkpoint.

We replaced Muon with NorMuon for the hidden weight matrices. NorMuon balances the updates across rows while preserving the overall size of each matrix update. We kept AdamW for embeddings and normalization parameters and retained the original peak learning rates of 0.0008 for the matrices and 0.0006 for AdamW. At update 6,000, NorMuon reached **3.330167 CE**, compared with **3.333985** for MiniPLE at the same point. We retained NorMuon for the subsequent comparisons.

Starting at update 6,001, we switched from 10,240 candidate tokens to all 32,768 vocabulary entries. We reduced both learning rates to zero over 2,750 updates using a square-root schedule. This brought the run to **3.101557 CE in 5:38:31** at update 8,750. We used this result as our short single-token reference.

## 3. Introducing temporary multi-token prediction (MTP)

We next asked whether each training position could teach the decoder more during the first part of training. We started a new run from scratch and used the existing output distribution to score the next three tokens with initial weights of 4:2:1. We excluded auxiliary targets that crossed a document or sequence boundary and normalized the remaining weights.

We gradually reduced the third token’s weight to zero by update 1,500 and the second token’s weight to zero by update 3,000. The model then trained exclusively on next-token prediction for 6,250 updates. Inference still used the original output head.

We also allowed 500 more updates before cooldown. At update 6,501, we switched to the full vocabulary and began the same 2,750-update cooldown. Original MTP finished at **3.084107 CE in 5:46:48**, an improvement of **0.017450 CE** over the short single-token run. Because we had changed both the supervision and the schedule, we needed one more comparison to separate their contributions.

## 4. Measuring the contribution of the extra targets

We returned to the single-token checkpoint at update 6,000 and continued it on the same schedule as Original MTP. Both models used the same optimizer, data order and cooldown over 9,250 updates. The control used next-token prediction throughout and finished at **3.093945 CE**.

Comparing the two single-token runs showed that the longer schedule improved CE by **0.007612**. Comparing Original MTP with the matched control showed a further **0.009838** improvement at exactly the same token count. Original MTP led at all 26 scheduled validations from update 3,000 through 9,250. The advantage persisted after the auxiliary targets disappeared.

## Final comparison

Original MTP used **49.5% fewer training tokens** and **49.7% less elapsed time** than the full MiniPLE run. MiniPLE retained a 0.074598 CE advantage at the end of its longer schedule. Original MTP also scored higher than the matched control on three of the four zero-shot tasks, with the largest gain on ARC-Easy.

Times include all training stages through the final checkpoint save. The short dense run and the matched control share the same first 6,000 updates. Both times include that work. Power limits and restart counts differed, so we cannot attribute the time difference between the two 9,250-update runs to MTP alone. We calculated CE differences before rounding.

| Metric | MiniPLE baseline | Short dense | Original MTP | Matched single-token control |
|---|---:|---:|---:|---:|
| Updates | 18,310 | 8,750 | 9,250 | 9,250 |
| Training tokens | 2,999,910,400 | 1,433,600,000 | 1,515,520,000 | 1,515,520,000 |
| Elapsed time | 11:29:14 | 5:38:31 | 5:46:48 | 5:58:26 |
| **Final validation CE ↓** | **3.009509** | **3.101557** | **3.084107** | **3.093945** |
| HellaSwag | 32.50% | 30.75% | 31.41% | 31.27% |
| PIQA | 64.20% | 63.11% | 63.22% | 63.28% |
| ARC-Easy | 53.83% | 50.88% | 52.44% | 51.35% |
| ARC-Challenge | 26.45% | 25.26% | 25.34% | 24.49% |
