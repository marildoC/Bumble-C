# Matched-schedule report

Every arm uses the Fast16 schedule and stops at the first scheduled validation with CE <= 3.0082439556717873. Times are the primary Track C clock, from process launch to the saved target checkpoint. Runs that miss the target report their endpoint.

| Model | Target | Qualifying update | CE | Preceding CE | Time to target | Secondary | Peak alloc / reserved GiB | HellaSwag | PIQA | ARC-E | ARC-C | Gates |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--|
| MiniPLE baseline | not reached | – | 3.009984 | – | – | – | 19.24 / 20.15 | 33.19 | 64.04 | 53.75 | 25.26 | PASS |
| Original MTP | reached | 18,000 | 3.003684 | 3.009226 | 10:33:21 | 10:33:15 | 19.25 / 20.41 | 33.11 | 64.91 | 54.04 | 25.26 | PASS |
| Accelerated MTP | reached | 17,500 | 3.002041 | 3.010061 | 7:39:53 | 7:39:48 | 19.71 / 19.75 | 33.30 | 65.23 | 53.75 | 26.28 | PASS |
| Fast16 (separate instance, 350 W) | reached | 17,750 | 3.002137 | 3.008384 | 7:17:06 | 7:17:01 | 19.73 / 20.29 | 33.64 | 63.98 | 53.87 | 25.34 | reference |

For a run that misses the target, CE is its last scheduled validation and the scores belong to its endpoint checkpoint.
