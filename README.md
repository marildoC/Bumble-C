# Bumble-C · Faster training for MiniPLE


Based on the [MiniPLE challenge](https://github.com/spindro/miniple-challenge) · **Track C** · Single-GPU training speed (RTX 3090 24 GB) · Joint work by [@marildoC](https://github.com/marildoC), [@CiottoloMaggico](https://github.com/CiottoloMaggico), and [@AlessioCavedal](https://github.com/AlessioCavedal)

![Python 3.12](assets/badges/python.svg) ![PyTorch 2.8.0](assets/badges/pytorch.svg) ![NVIDIA CUDA 12.8](assets/badges/cuda.svg) ![Linux x86_64](assets/badges/linux.svg)

We studied how quickly the 146,496,016-parameter MiniPLE decoder can reach the course target of **3.008244 validation cross-entropy (CE)** from scratch on one RTX 3090. Every submission deploys the exact same dense decoder and single next-token head (0 auxiliary parameters): **Original MTP** adds temporary 3-token supervision (4:2:1 fading to next-token by update 3,000) with NorMuon; **Fast16** accelerates execution via FP16 tensor-core accumulation, fused Triton kernels, split compilation, and 2× peak learning rates; **Accelerated MTP** combines temporary MTP and NorMuon with FP16 accumulation, range-scaled/fused MLP and norm kernels, and 2× peak learning rates.

## Headline results · Track C reference runs

All four reference runs train from scratch on the baseline's 18,310-update (3.00B-token) schedule at 350 W with cold compiler caches, seed 1337, and identical data order, stopping at the first scheduled validation `≤ 3.0082439556717873` CE.

| Folder / Run | Target | Update | Val CE ↓ | Wall time (primary / secondary) | Tok/s (10k) | Peak VRAM | HellaSwag | PIQA | ARC-E | ARC-C |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| [`01-Baseline-MiniPLE`](01-Baseline-MiniPLE/) (control) | missed | 18,310 | 3.009984 | 10:41:04 / 10:40:58 | 82,949 | 19.24 / 20.15 GiB | 33.19 | 64.04 | 53.75 | 25.26 |
| [`02-Original-MTP`](02-Original-MTP/) | reached | 18,000 | 3.003684 | 10:33:21 / 10:33:15 | 83,004 | 19.25 / 20.41 GiB | 33.11 | 64.91 | **54.04** | 25.26 |
| [`03-Accelerated-MTP`](03-Accelerated-MTP/) | reached | 17,500 | **3.002041** | 7:39:53 / 7:39:48 | 110,712 | 19.71 / 19.75 GiB | 33.30 | **65.23** | 53.75 | **26.28** |
| [`04-Fast16`](04-Fast16/) *(separate 3090)* | reached | 17,750 | 3.002137 | **7:17:06** / 7:17:01 | **117,675** | 19.73 / 20.29 GiB | **33.64** | 63.98 | 53.87 | 25.34 |

![Validation loss and training throughput against elapsed time for the four reference runs.](assets/reference-runs.png)

- **Matched GPU (`01`–`03`):** **Accelerated MTP** reaches the target in **7:39:53** (update 17,500, 1.31–1.33× baseline throughput) and **Original MTP** in **10:33:21** (update 18,000, leading the baseline from update 3,000 onward), while the control misses by `0.001740 CE`.
- **Fast16 (`04`):** Reaches **3.002137 CE** in **7:17:06** on a second rented RTX 3090 (unmatched timing under course rules).
- **Scope:** Single seed (1337), development-set validation; all zero-shot differences are within ~1 SE. All 13 earlier exploratory runs live in [`experiments/`](experiments/) and are not Track C results.

## Repository map

| Path | Contents |
|:--|:--|
| [`01-Baseline-MiniPLE/`](01-Baseline-MiniPLE/) · [`02-Original-MTP/`](02-Original-MTP/) · [`03-Accelerated-MTP/`](03-Accelerated-MTP/) · [`04-Fast16/`](04-Fast16/) | Official Track C runs with identical layout: `src/` (immutable SHA-256 verified code), `configs/` (training, execution, lineage, source digests, pinned `constraints.txt`, patches/upstream), `checkpoints/manifest.json`, and `results/` (`result.json`, `summary.json`, `target.json`, `evaluation.json`, `benchmarks.json`, `validation.csv`, `training.jsonl`, `metrics.jsonl`, `plots/`, `LEDGER.md`). |
| [`experiments/`](experiments/) | All 13 exploratory runs (300–310 W development studies, ablations, and negative results; source stored as SHA-256 verified `configs/changes.patch` against `01-Baseline-MiniPLE/src`), shared [`prefixes/`](experiments/prefixes/), and the 17-run master CSV [`experiments/results.csv`](experiments/results.csv). |
| [`scripts/`](scripts/) | Repository tooling: offline verifier (`verify.py`), checkpoint downloader/CPU decoder (`model_release.py`), layout staging (`prepare_layout.py`), exploratory-source rebuilder (`reconstruct.py`), and figure generator (`figures.py`). |
| [`reference/`](reference/) | Frozen course validation set & tokenizer (`validation/`), raw Track C suite evidence (`final-run-logs/`), and release/corpus/audit manifests (`manifests/`). |
| [`assets/`](assets/) | Documentation figures (`reference-runs.png`, `paired-ce.png`, `learning.png`) and environment badges (`badges/`). |
| [`docs/`](docs/) | Course submission PDFs: paper report ([`MiniPLE_Project_2026_Report.pdf`](docs/MiniPLE_Project_2026_Report.pdf)) and presentation slides ([`MiniPLE_Project_2026_Presentation.pdf`](docs/MiniPLE_Project_2026_Presentation.pdf)). |
| [`tests/`](tests/) | Unit tests for baseline causality/CE, MTP objectives, FP16 range scaling, cooldown/recovery schedules, and release artifact verification. |

## Documentation index

| Document | Description |
|:--|:--|
| [`PROPOSAL.md`](PROPOSAL.md) | Course proposal: research question, hypotheses, protocol, controls, and summary ledger |
| [`REPORT.md`](REPORT.md) | Full technical report: methods, results, ablations, failure analysis, cost, and limitations |
| [`DEMONSTRATIONS.md`](DEMONSTRATIONS.md) | Reproducible evaluations, fixed-prompt greedy samples, and failure cases for all 4 models |
| [`NOTICE.md`](NOTICE.md) | Upstream attributions, datasets, evaluation harness, and third-party terms |
| [`01-Baseline-MiniPLE/results/LEDGER.md`](01-Baseline-MiniPLE/results/LEDGER.md) | Reference suite (`rtx3090_matched_all`) chronological ledger and compute totals |
| [`02-Original-MTP/results/LEDGER.md`](02-Original-MTP/results/LEDGER.md) | Original MTP development ledger (H01–H61), token accounting, and lineage |
| [`03-Accelerated-MTP/results/LEDGER.md`](03-Accelerated-MTP/results/LEDGER.md) | Accelerated MTP development ledger (H01–H61, A00–A43), FP16 failures, and compute |
| [`04-Fast16/results/LEDGER.md`](04-Fast16/results/LEDGER.md) | Fast16 development ledger (pilots, profiling, 3B run row 87, evaluation row 88) |
| [`04-Fast16/results/CHANGELOG.md`](04-Fast16/results/CHANGELOG.md) | Fast16 implementation changelog and kernel verification history |
| [`experiments/README.md`](experiments/README.md) | Master 17-run comparison table, pairwise analyses, and summaries of all 13 exploratory runs |
| [`REPRODUCTION.md`](REPRODUCTION.md) | Complete reproduction guide: data, environment, training, CUDA evaluation, prefixes, and caveats |
| [`docs/MiniPLE_Project_2026_Report.pdf`](docs/MiniPLE_Project_2026_Report.pdf) | Concise PDF report summarizing the Track C methods, results, and zero-shot evaluation |
| [`docs/MiniPLE_Project_2026_Presentation.pdf`](docs/MiniPLE_Project_2026_Presentation.pdf) | Course project presentation slides |

## Verify, test, and run CPU inference

From a git clone of this repository, on Linux x86-64 with Python 3.12. A CPU-only environment is enough for everything in this section; versions match the recorded runs:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.5.5 tokenizers==0.23.3 huggingface_hub==1.33.0
```

```bash
python scripts/verify.py                                   # Offline check (stdlib only): 20 snapshots, 17 runs, manifests, constraints & all MD links
python -m unittest discover -s tests -v                    # Core, MTP, FP16, schedule & resource unit tests (CUDA-only cases are skipped)
python scripts/prepare_layout.py 04-Fast16                 # Stage validation & upstream reference files for Fast16
(cd 04-Fast16/src && python -m unittest discover -s tests) # Fast16 CPU/CUDA unit tests
```

Download any of the four [released checkpoints (`models-v1.0`)](https://github.com/marildoC/Bumble-C/releases/tag/models-v1.0) over HTTPS (`fast16`, `reference-accelerated`, `reference-original`, `reference-baseline` — stdlib only, about 1.4 GB each, full SHA-256 verification) and run portable FP32 greedy generation on CPU:

```bash
python scripts/model_release.py fetch reference-accelerated
python scripts/model_release.py generate reference-accelerated --prompt "The history of science" --tokens 16
```

Expected output: `The history of science is a fascinating and complex subject that spans centuries. From ancient civilizations to modern science`. The 40-token outputs of all four models for three fixed prompts are in [`DEMONSTRATIONS.md`](DEMONSTRATIONS.md).

For full 3B corpus download, CUDA training, and zero-shot scoring, follow [`REPRODUCTION.md`](REPRODUCTION.md).
