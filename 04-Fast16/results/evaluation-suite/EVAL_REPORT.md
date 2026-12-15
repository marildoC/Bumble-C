# Evaluation suite report

- Gates: **PASS**
- Checkpoint SHA256: `c0752f898a0b169653d7725399141ce4a1256de3da7cc298e3d666ca3de5f523` (update 17,750)
- Frozen CE: `3.002137` (recorded `3.002137`, delta `+0.00e+00`, tolerance `1e-03`)
- Zero-shot device `cuda:0`, harness `0.4.14.dev0`

| Task | Metric | Score | Std. error | Questions |
|:--|:--|--:|--:|--:|
| HellaSwag | acc_norm | 33.64% | 0.47 | 10,042 |
| PIQA | acc | 63.98% | 1.12 | 1,838 |
| ARC-Easy | acc | 53.87% | 1.02 | 2,376 |
| ARC-Challenge | acc_norm | 25.34% | 1.27 | 1,172 |
