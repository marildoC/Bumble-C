# Bumble-C · Model Demonstrations


[Project](README.md) · [Proposal](PROPOSAL.md) · [Report](REPORT.md) · [Reproduction guide](REPRODUCTION.md)

This document covers Deliverable 6 for all four Track C reference checkpoints hosted in [release `models-v1.0`](https://github.com/marildoC/Bumble-C/releases/tag/models-v1.0): each model's hypothesis, reproducible evaluation (frozen validation CE and full zero-shot benchmarks), fixed-prompt greedy generation outputs, and a meaningful failure case. All results come from one seed (`1337`) and are development-set results on the public validation set.

## Shared reproducible evaluation protocol

Every command runs from the repository root. Pick a model from the table below:

| Model folder (`$model`) | CLI key (`$key`) | Checkpoint asset (`$asset`) | SHA-256 |
|:--|:--|:--|:--|
| [`01-Baseline-MiniPLE`](01-Baseline-MiniPLE/) | `reference-baseline` | [`reference-baseline-miniple-18310.pt`](https://github.com/marildoC/Bumble-C/releases/download/models-v1.0/reference-baseline-miniple-18310.pt) | `f59d25b1d85a1e0661dcf8552cb9eaaf270418784c61b5bbd9a661e051b7b90d` |
| [`02-Original-MTP`](02-Original-MTP/) | `reference-original` | [`reference-original-mtp-18000.pt`](https://github.com/marildoC/Bumble-C/releases/download/models-v1.0/reference-original-mtp-18000.pt) | `5d5501c720c566e7ba16fdd2e5709f50ceb5b3149d0cb93f1f5a6bce546716ca` |
| [`03-Accelerated-MTP`](03-Accelerated-MTP/) | `reference-accelerated` | [`reference-accelerated-mtp-17500.pt`](https://github.com/marildoC/Bumble-C/releases/download/models-v1.0/reference-accelerated-mtp-17500.pt) | `9bd22b0dcd5df201d3b2ce41062ecedf2b2dc8b67bac4b93f20bbed0cc744b80` |
| [`04-Fast16`](04-Fast16/) | `fast16` | [`reference-fast16-17750.pt`](https://github.com/marildoC/Bumble-C/releases/download/models-v1.0/reference-fast16-17750.pt) | `c0752f898a0b169653d7725399141ce4a1256de3da7cc298e3d666ca3de5f523` |

### 1. Download and verify (stdlib HTTPS, no external CLI)

```bash
python scripts/model_release.py fetch "$key"
python scripts/model_release.py verify "$key"
```

Expected output: `Verified <asset>  <sha256>`. Only deserialize trusted checkpoints: full training states include Python objects and are SHA-256 verified before unpickling.

### 2. Frozen validation CE & zero-shot benchmarks (CUDA)

```bash
python scripts/prepare_layout.py "$model"
export PIP_CONSTRAINT="$PWD/$model/configs/constraints.txt"   # recorded package versions
bash "$model/src/scripts/install.sh"
source "$model/src/.venv/bin/activate"
python "$model/src/scripts/evaluate_loss.py" --checkpoint "$model/checkpoints/$asset" \
  --data-dir reference/validation --device cuda --dtype bf16 --batch-size 20 \
  --out "runs/$key-validation.json"
python -m pip install -r "$model/src/requirements-eval.txt"
python "$model/src/scripts/evaluate.py" --checkpoint "$model/checkpoints/$asset" \
  --data-dir reference/validation --batch-size 8 --out "runs/$key-zero-shot.json"
```

All four frozen evaluations used BF16, batch 20, FlashAttention, and the Liger loss path on an RTX 3090 with PyTorch 2.8.0+cu128 over 262,144 targets and reproduced the trainer's scheduled validation CE exactly (difference `0.000000`). All four zero-shot evaluations scored the complete task sets without `--limit`.

### 3. Fixed-prompt greedy generation (portable CPU path)

Loads the full state in FP32 with PyTorch scaled dot-product attention and decodes greedily (deterministic for a given checkpoint and PyTorch version). Settings: 40 new tokens, no sampling, no temperature, no repetition penalty, `<|bos|>` prepended to each prompt. Recorded on 17 December 2026 with PyTorch 2.8.0 on CPU, and reproduced byte for byte for all twelve samples on 23 December 2026 in the CPU environment of the [README](README.md#verify-test-and-run-cpu-inference). Without a GPU, the frozen CE can also be recomputed in FP32 on CPU (see [REPRODUCTION.md](REPRODUCTION.md#4-evaluate)).

Fixed prompts:
1. `The history of science`
2. `The capital of Italy is`
3. `Question: Why do leaves change color in autumn?\nAnswer:`

```bash
python scripts/model_release.py generate "$key" --prompt "The history of science" --tokens 40
python scripts/model_release.py generate "$key" --prompt "The capital of Italy is" --tokens 40
python scripts/model_release.py generate "$key" --prompt $'Question: Why do leaves change color in autumn?\nAnswer:' --tokens 40
```

All samples below are base-model continuations, not answers from an instruction-tuned assistant.

---

## 1. Reference Baseline (`01-Baseline-MiniPLE`)

[Manifest](01-Baseline-MiniPLE/checkpoints/manifest.json) · [Evaluation](01-Baseline-MiniPLE/results/evaluation.json) · [Benchmarks](01-Baseline-MiniPLE/results/benchmarks.json) · [Suite ledger](01-Baseline-MiniPLE/results/LEDGER.md)

**Hypothesis & result.** The baseline is the control, not a candidate. It tests whether the unchanged MiniPLE recipe reaches the `3.008244` course target on the reference schedule when run on the same RTX 3090, 350 W power limit, and stopping rule as the two MTP candidates. The run did **not reach** the target: it finished at **3.009984 CE** after all 18,310 updates in **10:41:04** (no qualifying validation; scores belong to the endpoint checkpoint `reference-baseline-miniple-18310.pt`).

| Task | Metric | Score | Standard error |
|:--|:--|--:|--:|
| HellaSwag | `acc_norm` | 33.19% | 0.47 |
| PIQA | `acc` | 64.04% | 1.12 |
| ARC-Easy | `acc` | 53.75% | 1.02 |
| ARC-Challenge | `acc_norm` | 25.26% | 1.27 |

**Fixed-prompt samples:**

- **Prompt 1** (`The history of science`):
  ```text
  The history of science is a fascinating one, and it is a fascinating one. The history of science is a fascinating one, and it is a fascinating one. The history of science is a fascinating one. The history of
  ```
- **Prompt 2** (`The capital of Italy is`):
  ```text
  The capital of Italy is the capital of the United States. The capital of the United Kingdom is the capital of the United Kingdom. The capital of the United States is the capital of the United States. The capital of the United
  ```
- **Prompt 3** (`Question: Why do leaves change color in autumn?\nAnswer:`):
  ```text
  Question: Why do leaves change color in autumn?
  Answer: Leaves change color in autumn because the leaves are not as green as they were in the past. The leaves change color because the leaves are not as green as they were in the past. The leaves change
  ```

**Failure case.** The control missed the target by `0.001740 CE`, and the target sits within run-to-run spread: the same recipe produced `3.008244` (supplied run), `3.009509` (our 300 W reproduction), and `3.009984` (this reference run) — a `0.001740 CE` span across the target line. A single-seed pass/miss close to the target can therefore flip with GPU, kernels, or run noise, making equal-update gaps (e.g. `0.024569 CE` for accelerated MTP at update 17,500) stronger evidence than crossing alone. Under greedy decoding, prompts 1 and 2 loop and prompt 2 states that Italy's capital is the capital of the United States.

---

## 2. Reference Original MTP (`02-Original-MTP`)

[Manifest](02-Original-MTP/checkpoints/manifest.json) · [Evaluation](02-Original-MTP/results/evaluation.json) · [Benchmarks](02-Original-MTP/results/benchmarks.json) · [Ledger](02-Original-MTP/results/LEDGER.md)

**Hypothesis & result.** Scoring the next three tokens under one shared distribution during the first 3,000 updates (weights 4:2:1, fading to next-token only) yields a better early representation while keeping decoder, BF16 execution, and peak rates unchanged (using NorMuon instead of Muon), so throughput matches the baseline and any time saving comes from reaching the target in fewer updates. **Result:** target **reached** at update 18,000 with **3.003684 CE** in **10:33:21** (preceding scheduled validation: `3.009226` at update 17,750), while the reference baseline on the same GPU did not reach it.

| Task | Metric | Score | Standard error |
|:--|:--|--:|--:|
| HellaSwag | `acc_norm` | 33.11% | 0.47 |
| PIQA | `acc` | 64.91% | 1.11 |
| ARC-Easy | `acc` | 54.04% | 1.02 |
| ARC-Challenge | `acc_norm` | 25.26% | 1.27 |

**Fixed-prompt samples:**

- **Prompt 1** (`The history of science`):
  ```text
  The history of science and technology is a complex and multifaceted endeavor. It encompasses the development of new technologies, the creation of new knowledge, and the pursuit of knowledge. The history of science and technology is a continuous and dynamic
  ```
- **Prompt 2** (`The capital of Italy is`):
  ```text
  The capital of Italy is the city of Pisa. It is located in the province of Pisa, and is situated in the province of Pisa. The capital city is Pisa, and it is located in the province
  ```
- **Prompt 3** (`Question: Why do leaves change color in autumn?\nAnswer:`):
  ```text
  Question: Why do leaves change color in autumn?
  Answer: Leaves change color in autumn because of the change in the amount of chlorophyll in the leaves. The chlorophyll in leaves is responsible for the color change. The chlorophyll in leaves is responsible for the color change.
  ```

**Failure case.** While auxiliary targets are active, next-token CE is much worse than the baseline's (by up to `+0.337899 CE` at update 750). It only takes the lead at update 3,000 and then leads every subsequent validation (`−0.010905 CE` at update 18,000). Because throughput matches the baseline, the wall-clock saving is modest: 310 updates early, or 7 min 43 s before the baseline's endpoint. In greedy decoding, prompt 2 names Pisa as Italy's capital and loops; prompt 3 mentions chlorophyll correctly before repeating itself.

---

## 3. Reference Accelerated MTP (`03-Accelerated-MTP`)

[Manifest](03-Accelerated-MTP/checkpoints/manifest.json) · [Evaluation](03-Accelerated-MTP/results/evaluation.json) · [Benchmarks](03-Accelerated-MTP/results/benchmarks.json) · [Ledger](03-Accelerated-MTP/results/LEDGER.md)

**Hypothesis & result.** Temporary multi-token prediction improves learning per update, FP16 range-scaled matrix execution raises throughput by ~1/3, and doubled peak rates (NorMuon `0.0016`, AdamW `0.0012`) maintain or improve loss per update, reaching `3.008244` sooner than both the baseline and original MTP on the same RTX 3090. **Result:** target **reached** at update 17,500 with **3.002041 CE** in **7:39:53** (preceding scheduled validation: `3.010061` at update 17,250) — our lowest CE, 2 h 53 min faster than original MTP while the matched baseline missed the target.

| Task | Metric | Score | Standard error |
|:--|:--|--:|--:|
| HellaSwag | `acc_norm` | 33.30% | 0.47 |
| PIQA | `acc` | 65.23% | 1.11 |
| ARC-Easy | `acc` | 53.75% | 1.02 |
| ARC-Challenge | `acc_norm` | 26.28% | 1.29 |

**Fixed-prompt samples:**

- **Prompt 1** (`The history of science`):
  ```text
  The history of science is a fascinating and complex subject that spans centuries. From ancient civilizations to modern science, the field has evolved over time, with each passing year bringing new discoveries and innovations. This article aims to provide a
  ```
- **Prompt 2** (`The capital of Italy is`):
  ```text
  The capital of Italy is the city of Pisa, which is located in the city of Pisa. The capital city of Pisa is Pisa, which is also known as Pisa. The capital city of Pisa
  ```
- **Prompt 3** (`Question: Why do leaves change color in autumn?\nAnswer:`):
  ```text
  Question: Why do leaves change color in autumn?
  Answer: Leaves change color in autumn because of the sun’s heat. The leaves of a plant are exposed to the sun’s heat, which causes the leaves to turn yellow. The leaves of a plant are exposed
  ```

**Failure case.** Higher rates hurt mid-training CE per update: accelerated MTP trails `02-Original-MTP` at 33 of the 34 validations from update 7,000 through 15,250 (by up to `+0.014233 CE` at update 10,250), overtaking only during linear decay to lead by `−0.013679 CE` at update 17,500. Because FP16 execution and doubled rates changed together, this run cannot separate their effects. During development ([ledger](03-Accelerated-MTP/results/LEDGER.md) rows A06–A10), the first FP16 attempt failed three times (PLE projection overflow to `−67,806` at update 3,501, narrowed compiled backward operand at 3,761, nonfinite loss at 4,980; 2.77 GPU-hours lost), motivating the BF16 precision boundaries. In greedy decoding, prompt 3 is fluent but factually wrong (*"because of the sun's heat"*) and prompt 2 names Pisa as Italy's capital.

---

## 4. Fast16 (`04-Fast16`)

[Manifest](04-Fast16/checkpoints/manifest.json) · [Evaluation](04-Fast16/results/evaluation.json) · [Benchmarks](04-Fast16/results/benchmarks.json) · [Ledger](04-Fast16/results/LEDGER.md) · [Changelog](04-Fast16/results/CHANGELOG.md)

**Hypothesis & result.** FP16 matrix work with FP16 accumulation, fused Triton kernels for squared-ReLU and normalization, split decoder/head compilation, and doubled peak rates (Muon `0.0016`, AdamW `0.0012`) accelerate the unchanged next-token objective enough to reach `3.008244` well before the baseline's scheduled end. **Result:** target **reached** at update 17,750 with **3.002137 CE** in **7:17:06** (preceding scheduled validation: `3.008384` at update 17,500) — our shortest recorded wall time, though run on a different RTX 3090 without a matched baseline.

| Task | Metric | Score | Standard error |
|:--|:--|--:|--:|
| HellaSwag | `acc_norm` | 33.64% | 0.47 |
| PIQA | `acc` | 63.98% | 1.12 |
| ARC-Easy | `acc` | 53.87% | 1.02 |
| ARC-Challenge | `acc_norm` | 25.34% | 1.27 |

**Fixed-prompt samples:**

- **Prompt 1** (`The history of science`):
  ```text
  The history of science and technology is a fascinating journey through time and space. From the earliest civilizations to the present day, scientists have explored the universe, explored the cosmos, and developed new technologies. From the earliest civilizations to
  ```
- **Prompt 2** (`The capital of Italy is`):
  ```text
  The capital of Italy is located in the province of Pisa, which is situated in the province of Sicily. The capital of Italy is Pisa, and the capital of Sicily is Pisa. The capital of Sic
  ```
- **Prompt 3** (`Question: Why do leaves change color in autumn?\nAnswer:`):
  ```text
  Question: Why do leaves change color in autumn?
  Answer: Leaves change color in autumn because the leaves are still green and the leaves are still green. The leaves are still green because the leaves are still green. The leaves are still green because the leaves are still
  ```

**Failure case.** The first full FP16 pilot ([ledger](04-Fast16/results/LEDGER.md) rows 77–78) diverged silently with zero loss-scale overflows (validation CE rose from `10.71` to `13.17` while training loss fell) because the fused Liger head stored `(softmax − one-hot)/N` in FP16 before scaling, rounding every probability below ~`1.2e-3` to zero; rows 79 and 81 isolated the bug and moved the head to BF16. During the 3B run, Fast16 also trails `01-Baseline-MiniPLE` at 22 of 25 validations from update 7,750 to 13,750 (up to `+0.008544 CE` at update 11,750) before overtaking during decay. Under greedy decoding, prompt 3 loops (*"the leaves are still green"*) and prompt 2 places Italy's capital in Pisa and Pisa in Sicily.
