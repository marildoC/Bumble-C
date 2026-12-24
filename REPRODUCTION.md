# Reproduction guide


[Project](README.md) · [Report](REPORT.md) · [Demonstrations](DEMONSTRATIONS.md) · [All experiments](experiments/README.md) · [Release manifests](reference/manifests/models.json) · [Source credits](NOTICE.md)

## Verify results offline & run tests

From the repository root, inside the CPU environment created in the [README](README.md#verify-test-and-run-cpu-inference) (Python 3.12, PyTorch 2.8.0, NumPy; `verify.py` alone needs only the standard library):

```bash
python scripts/verify.py                                   # Offline integrity check (stdlib only): snapshots, curves, scores, manifests & all MD links
python -m unittest discover -s tests -v                    # Core, MTP, FP16, schedule & resource unit tests (PyTorch 2.8, NumPy)
python scripts/prepare_layout.py 04-Fast16                 # Stage frozen validation & upstream reference files for Fast16
(cd 04-Fast16/src && python -m unittest discover -s tests) # Fast16 CPU/CUDA unit tests
python scripts/figures.py                                  # Optional: rebuild figures (requires matplotlib==3.11.2)
```

`figures.py` overwrites the committed PNGs. The rebuilt figures have the same data, layout and labels, but are not byte-identical: text anti-aliasing depends on the local FreeType/font build. Restore the committed files with `git checkout -- '*.png'`.

The unit tests and `prepare_layout.py` leave `__pycache__/` and staged validation files inside the run folders' `src/`. These files are git-ignored, and `verify.py` only compares the files listed in each `configs/source.json`, so the commands above can run in any order and be repeated.

The repo includes the [frozen validation set](reference/validation/), [corpus recipe](reference/manifests/corpus.json), [historical training digests](reference/manifests/track_c_manifest.json), and [raw reference-suite records](reference/final-run-logs/). Each run directory records:

| File | Contents |
|:--|:--|
| `configs/source.json` (+ `changes.patch` in `experiments/` & `prefixes/`) | Original commit revision, SHA-256 digests of `src/`, and unified diff against `01-Baseline-MiniPLE/src` for patched runs |
| `configs/training.json` / `execution.json` | Model config, launch args, hardware, and package versions |
| `configs/constraints.txt` (reference runs `01`–`04`) | The `execution.json` package versions as a pip constraints file for `install.sh` |
| `configs/lineage.json` | Stage boundaries, source paths, and elapsed seconds |
| `results/summary.json` / `validation.csv` / `training.jsonl` | Final metrics, scheduled validation curve, and 10-update training windows |
| `results/benchmarks.json` (+ `item-scores.csv` where logged) | Zero-shot accuracies, SEs, sample counts, and dataset revisions |

Track C reference runs (`01`–`04`) also include `results/result.json`, `results/target.json`, `results/evaluation.json`, `results/metrics.jsonl`, `results/LEDGER.md`, `results/plots/`, and `checkpoints/manifest.json`; suite runs (`01`–`03`) include `configs/matched-schedule.patch`, and `04-Fast16` includes `configs/upstream/`, `results/CHANGELOG.md`, `results/data-verify.json`, `results/evaluation-suite/`, and `results/plots/diagnostics/`.

## Reproduce the reference runs

Exact commands to download the data, build the environment, train each of the four reference runs, and evaluate and use the result. Run every block from the **repository root** unless it starts with `cd`. One RTX 3090 (24 GB) at 350 W, about 12 GB of free disk for the data download and about 1.4 GB per saved checkpoint.

> **Checked on 17 December 2026 and again on 23 December 2026 from a fresh clone, without a GPU** (Linux x86-64, Python 3.12).
> - **Data:** the course download at tag `data-3b-v1`, its checksums against [`data.sha256`](reference/manifests/data.sha256), `prepare_layout.py`, `scripts/verify_artifacts.py --checkpoints none` and `train.py --validate-data-only` passed for all four runs, and the launcher's `freeze` and `verify` passed for the three suite runs. `prepare_data.py --check-validation-only` rebuilt the validation stream from the pinned Hugging Face revisions with the frozen SHA-256.
> - **Environment:** `install.sh` with `PIP_CONSTRAINT=../configs/constraints.txt` installed the exact recorded packages of `configs/execution.json` (71 packages for `01`–`03`, 70 for `04-Fast16`; it stops only at its final `torch.cuda.is_available()` assertion), and the pinned evaluation harness resolves on top of it without changing any of them.
> - **Commands:** the training arguments below equal the recorded `command` of each run's `configs/execution.json` and `results/result.json`. For Fast16, `scripts/train.sh` with the variables below produced the recorded argument list (dry run with a stub `nvidia-smi`).
> - **Inference and evaluation:** `fetch` and `verify` passed for all four checkpoints, and `generate` reproduced all twelve fixed-prompt outputs of [DEMONSTRATIONS.md](DEMONSTRATIONS.md) byte for byte. The CPU FP32 frozen evaluation of `reference-accelerated` gave 3.001783 (recorded BF16/CUDA value 3.002041, tolerance 1e-3).
> - **Not run here:** training, CUDA evaluation, zero-shot scoring and native generation need the RTX 3090 stack.

### 1. Data

The course's prepared 3B corpus has the same training bytes, tokenizer and validation file as our runs. It is 6.02 GB in three parts.

```bash
REPO="$PWD"
DATA="$REPO/data/ultrafineweb_3b"
git clone --branch data-3b-v1 https://github.com/spindro/miniple-challenge.git ../miniple-challenge
python3 ../miniple-challenge/scripts/download_data.py --data-dir "$DATA"
(cd "$DATA" && sha256sum --check "$REPO/reference/manifests/data.sha256")
```

The tag `data-3b-v1` pins the downloader and its part checksums; the course `main` branch may move. All six lines must print `OK`. The downloaded `metadata.json` differs from the one written by our own preparation. Only the training streams, tokenizer and validation bytes are compared, as in the course protocol.

*Alternative:* rebuild the corpus from the pinned upstream datasets. This needs network access and several CPU hours, and it must pass the same checksum command. Run it inside a run's environment from step 2, after `prepare_layout.py` (the defaults read the staged `src/baselines/validation/` files):

```bash
(cd 01-Baseline-MiniPLE/src && python -u prepare_data.py --out-dir "$DATA")
```

### 2. Environment, once per run folder

Use a **git clone** of this repository, not a ZIP download: the suite launcher records `git rev-parse HEAD` and a `git diff` of the source at every launch.

All run folders share the same `src/requirements.txt`, but it only gives lower bounds for most packages. The exact versions of every run's environment are recorded in `configs/execution.json` and provided as a pip constraints file, [`configs/constraints.txt`](03-Accelerated-MTP/configs/constraints.txt). Passing it through `PIP_CONSTRAINT` makes the unchanged `install.sh` rebuild the recorded environment (`01`–`03` share one; Fast16 omits `pip` and differs only in `idna`, `PyYAML` and `urllib3` patch versions). `scripts/verify.py` checks that each constraints file matches its `execution.json`. Pick the folder of the run to reproduce:

| Run | `model=` |
|:--|:--|
| Reference baseline (control) | `01-Baseline-MiniPLE` |
| Reference original MTP | `02-Original-MTP` |
| Reference accelerated MTP | `03-Accelerated-MTP` |
| Fast16 | `04-Fast16` |

```bash
model=03-Accelerated-MTP
python3 scripts/prepare_layout.py "$model"     # installs the frozen validation set and tokenizer into src/
cd "$model/src"
export PIP_CONSTRAINT="$PWD/../configs/constraints.txt"  # recorded package versions; keep it set for step 4
bash scripts/install.sh                          # Python 3.12 venv: PyTorch 2.8.0 + CUDA 12.8, FlashAttention, Liger
source .venv/bin/activate
CUDA_VISIBLE_DEVICES="" python -u train.py --data-dir "$DATA" --validate-data-only
```

The last line must print `Prepared data and frozen validation/tokenizer verified`. For the three suite runs (`01`–`03`), also record and check the corpus digests used by the launcher:

```bash
python scripts/track_c_launch.py freeze "$DATA"  # first time only
python scripts/track_c_launch.py verify "$DATA"
```

### 3. Train

Use a fresh output directory. Training stops at the first scheduled validation with CE ≤ 3.0082439556717873 and saves that checkpoint. A run that misses the target ends at update 18,310. The launcher starts the primary clock at process launch and gives every process fresh compiler caches. It records the source, environment and exit of each segment under `OUT/segments/`.

**Reference accelerated MTP**, from `03-Accelerated-MTP/src`, about 7 h 40 min:

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 PYTHONUNBUFFERED=1
OUT="$REPO/runs/reference-accelerated" && mkdir -p "$OUT"
python scripts/track_c_launch.py launch "$DATA" --out "$OUT" -- \
  python -u train.py --data-dir "$DATA" --out-dir "$OUT" \
  --stage1-tokens 2100000000 --decay-tokens 900000000 --mix-start-tokens 1500000000 \
  --micro-batch 20 --grad-accum 4 --seq-len 2048 --lr 0.0012 --muon-lr 0.0016 --warmup-tokens 10000000 \
  --attn flash --loss-backend liger --dtype bf16 --sampled-softmax pr360 --full-softmax-at-decay \
  --compile --compile-mode max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 \
  --eval-sequences 128 --save-interval 1000 --seed 1337 --track-c --normuon --future-supervision candidate \
  --range-scaled-mlp --accelerator fp16 --matched-schedule --stop-on-target
```

**Reference original MTP**, from `02-Original-MTP/src`, about 10 h 33 min:

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 PYTHONUNBUFFERED=1
OUT="$REPO/runs/reference-original" && mkdir -p "$OUT"
python scripts/track_c_launch.py launch "$DATA" --out "$OUT" -- \
  python -u train.py --data-dir "$DATA" --out-dir "$OUT" \
  --stage1-tokens 2100000000 --decay-tokens 900000000 --mix-start-tokens 1500000000 \
  --micro-batch 20 --grad-accum 4 --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 \
  --attn flash --loss-backend liger --dtype bf16 --sampled-softmax pr360 --full-softmax-at-decay \
  --compile --compile-mode max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 \
  --eval-sequences 128 --save-interval 1000 --seed 1337 --track-c --normuon --future-supervision candidate \
  --matched-schedule --stop-on-target
```

**Reference baseline**, from `01-Baseline-MiniPLE/src`, about 10 h 41 min:

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 PYTHONUNBUFFERED=1
OUT="$REPO/runs/reference-baseline" && mkdir -p "$OUT"
python scripts/track_c_launch.py launch "$DATA" --out "$OUT" -- \
  python -u train.py --data-dir "$DATA" --out-dir "$OUT" \
  --stage1-tokens 2100000000 --decay-tokens 900000000 --mix-start-tokens 1500000000 \
  --micro-batch 20 --grad-accum 4 --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 \
  --attn flash --loss-backend liger --dtype bf16 --sampled-softmax pr360 --full-softmax-at-decay \
  --compile --compile-mode max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 \
  --eval-sequences 128 --save-interval 1000 --seed 1337 --track-c --stop-on-target
```

**Fast16**, from `04-Fast16/src`, about 7 h 17 min. Its launcher reads the recipe from environment variables, checks the data, and waits for an idle GPU:

```bash
cache="$(mktemp -d)"                            # cold compiler caches, as in the recorded run
GPU_ID=0 DATA_DIR="$DATA" OUT_DIR="$REPO/runs/fast16" \
DTYPE=fp16 FP16_ACCUM=1 LIGER_FP16_MODE=bf16 EVAL_DTYPE=bf16 MLP_BACKEND=fused_fp16acc NORM_BACKEND=fused \
ATTN_SINK_ROWSUM=flash SPLIT_COMPILE=1 LIGER_CHUNK_MEM_CONST=8 MUON_LR=1.6e-3 ADAMW_LR=1.2e-3 \
TARGET_VAL_LOSS=3.0082439556717873 STOP_ON_TARGET=1 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=8 \
TORCHINDUCTOR_CACHE_DIR="$cache/inductor" TRITON_CACHE_DIR="$cache/triton" \
bash scripts/train.sh
```

#### Fast16 launcher variables

Recorded in [`04-Fast16/configs/execution.json`](04-Fast16/configs/execution.json):

| Variable | Value | Effect |
|:--|:--|:--|
| `DTYPE` | `fp16` | FP16 autocast with dynamic loss scaling |
| `FP16_ACCUM` | `1` | cuBLAS FP16 accumulation for training GEMMs |
| `LIGER_FP16_MODE` / `EVAL_DTYPE` | `bf16` | Vocabulary loss head and validation in BF16 |
| `MLP_BACKEND` | `fused_fp16acc` | Fused squared-ReLU Triton GEMMs |
| `NORM_BACKEND` | `fused` | One-pass residual add + RMSNorm backward |
| `ATTN_SINK_ROWSUM` | `flash` | Sink gradient reused from FlashAttention row sum |
| `SPLIT_COMPILE` | `1` | Separate decoder / loss-head compilation |
| `LIGER_CHUNK_MEM_CONST` | `8` | Fewer, larger loss-head chunks |
| `MUON_LR` / `ADAMW_LR` | `1.6e-3` / `1.2e-3` | 2× peak learning rates |
| `TARGET_VAL_LOSS` / `STOP_ON_TARGET` | `3.0082439556717873` / `1` | Stop and save at first qualifying validation |

**Outputs.**
- `metrics.jsonl`: every training window, validation and checkpoint event, on the primary clock.
- The qualifying checkpoint: `target.pt` with `partial_<update>.pt` for the suite runs (`01`–`03`), `target_reached.pt` for `04-Fast16`.
- `final_l3_mix.pt` instead, if the target is missed.
- Milestones and the corpus-boundary states `mix_start.pt` and `stage1_end.pt`.

The published runs are indexed in [`experiments/README.md`](experiments/README.md). Timings depend on the GPU, driver and cooling; CE at the same update should agree up to numerical noise.

### 4. Evaluate

From the run's `src/` with its environment active. Replace `CKPT` with the trained checkpoint, or with a released one fetched in step 5.

```bash
CKPT="$OUT/target.pt"  # target_reached.pt for 04-Fast16 (with OUT="$REPO/runs/fast16"); final_l3_mix.pt if missed
python scripts/evaluate_loss.py --checkpoint "$CKPT" --data-dir "$REPO/reference/validation" \
  --device cuda --dtype bf16 --batch-size 20 --out "$OUT/frozen-validation.json"
python -m pip install -r requirements-eval.txt  # pinned lm-evaluation-harness; PyTorch must stay unchanged
python scripts/evaluate.py --checkpoint "$CKPT" --data-dir "$REPO/reference/validation" \
  --batch-size 8 --out "$OUT/benchmarks.json"
```

The frozen CE must match the trainer's qualifying validation within 1e-3. For the four released checkpoints it matches exactly. The zero-shot run scores all 15,428 questions. Leave `--limit` unset. It needs network access or cached datasets. With `PIP_CONSTRAINT` from step 2 still set, the harness install keeps every recorded package version.

*Without a GPU*, the same frozen evaluation runs in FP32 on CPU (about 10 minutes on 16 CPU cores). It is not bit-identical to the BF16 CUDA value, but stays within the 1e-3 tolerance (`reference-accelerated`: 3.001783 against 3.002041):

```bash
python scripts/evaluate_loss.py --checkpoint "$CKPT" --data-dir "$REPO/reference/validation" \
  --device cpu --dtype fp32 --batch-size 4 --out "$OUT/frozen-validation-cpu.json"
```

### 5. Use a checkpoint

**Download and verify** a released state over HTTPS (Python standard library `urllib.request`, no external CLI required; the file lands in `<model>/checkpoints/`):

```bash
python scripts/model_release.py fetch reference-accelerated     # or fast16, reference-original, reference-baseline
python scripts/model_release.py verify reference-accelerated
```

| CLI key | Model folder | Checkpoint file |
|:--|:--|:--|
| `reference-baseline` | [`01-Baseline-MiniPLE/checkpoints/`](01-Baseline-MiniPLE/checkpoints/) | `reference-baseline-miniple-18310.pt` |
| `reference-original` | [`02-Original-MTP/checkpoints/`](02-Original-MTP/checkpoints/) | `reference-original-mtp-18000.pt` |
| `reference-accelerated` | [`03-Accelerated-MTP/checkpoints/`](03-Accelerated-MTP/checkpoints/) | `reference-accelerated-mtp-17500.pt` |
| `fast16` | [`04-Fast16/checkpoints/`](04-Fast16/checkpoints/) | `reference-fast16-17750.pt` |

Manual downloads from [release `models-v1.0`](https://github.com/marildoC/Bumble-C/releases/tag/models-v1.0) go in `<model>/checkpoints/` without renaming (or pass `--checkpoint PATH`).

**CPU generation**, portable FP32 path with greedy decoding (needs `torch==2.8.0`, `numpy==2.5.5`, `tokenizers==0.23.3`, `huggingface_hub==1.33.0`; see the [README](README.md#verify-test-and-run-cpu-inference) for the install commands):

```bash
python scripts/model_release.py generate reference-accelerated --prompt "The history of science" --tokens 40
```

**CUDA generation**, native KV-cache path. Run from the run's `src/` with its environment active; `--temperature 0` selects greedy decoding.

```bash
python scripts/generate.py --checkpoint ../checkpoints/reference-accelerated-mtp-17500.pt \
  --data-dir ../../reference/validation --prompt "The history of science" \
  --max-new-tokens 64 --temperature 0
```

[DEMONSTRATIONS.md](DEMONSTRATIONS.md) lists fixed prompts and recorded outputs for all four checkpoints. Load only trusted checkpoints: full training states are unpickled.

## CUDA environment & scoring from repository root

Archived stack: **Linux x86-64, Python 3.12, PyTorch 2.8.0 (CUDA 12.8), FlashAttention 2.8.3.post1, Liger 0.8.4**. Example scoring flow after fetching a checkpoint:

```bash
model=03-Accelerated-MTP
ckpt="$model/checkpoints/reference-accelerated-mtp-17500.pt"
python scripts/prepare_layout.py "$model"
export PIP_CONSTRAINT="$PWD/$model/configs/constraints.txt"
bash "$model/src/scripts/install.sh"
source "$model/src/.venv/bin/activate"
python scripts/model_release.py verify reference-accelerated
python "$model/src/scripts/evaluate_loss.py" --checkpoint "$ckpt" \
  --data-dir reference/validation --device cuda --dtype bf16 --batch-size 20 \
  --out runs/accelerated-validation.json
python -m pip install -r "$model/src/requirements-eval.txt"
python "$model/src/scripts/evaluate.py" --checkpoint "$ckpt" \
  --data-dir reference/validation --batch-size 8 --out runs/accelerated-zero-shot.json
```

Evaluation requires network access or cached datasets (leave `--limit` unset; use a separate venv if harness dependencies conflict with training).

## Preparing a new training run

Reconstruct training shards and freeze a local manifest (requires network access, disk space, and CPU time):

```bash
python scripts/prepare_layout.py 01-Baseline-MiniPLE
cd 01-Baseline-MiniPLE/src
PIP_CONSTRAINT="$PWD/../configs/constraints.txt" bash scripts/install.sh && source .venv/bin/activate
python scripts/verify_artifacts.py --checkpoints none
python prepare_data.py --out-dir data/ultrafineweb_3b
python scripts/track_c_launch.py freeze data/ultrafineweb_3b
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
```

Launch training from `01-Baseline-MiniPLE/src`:

```bash
GPU_ID=0 OUT_DIR=runs/new-control bash scripts/train.sh --track-c
```

- `prepare_layout.py` stages frozen validation bytes and distribution metadata without overwriting differing files. For `04-Fast16` (built on upstream v1.1.0), it stages `04-Fast16/configs/upstream/` automatically.
- `configs/execution.json` logs exact Python flags; `scripts/train.sh` and `track_c_launch.py` handle locking and provenance. Use `model_release.py` for the four released Bumble-C reference states.

## Shared prefixes & training constraints

Exploratory branches inside [`experiments/`](experiments/) inherit from three archived prefix snapshots in [`experiments/prefixes/`](experiments/prefixes/) (each stored as `configs/changes.patch` against `01-Baseline-MiniPLE/src`; rebuild any of them with `python scripts/reconstruct.py <folder> <new-dir>`, see [reconstruction instructions](experiments/README.md#reconstructing-exploratory-code-configschangespatch)):

| Prefix | Updates | Role |
|:--|:--|:--|
| [`prefixes/normuon/`](experiments/prefixes/normuon/) | 1–6,000 | NorMuon single-token prefix feeding [`08-Matched-Dense-Control`](experiments/08-Matched-Dense-Control-CE3.093945-5h58m/) and [`09-Short-Dense`](experiments/09-Short-Dense-CE3.101557-5h38m/) (after 6,000), and [`10-Early-Full-Vocabulary`](experiments/10-Early-Full-Vocabulary-CE3.101658-5h50m/) (after 3,000). |
| [`prefixes/double/`](experiments/prefixes/double/) | 1–4,250 | Doubled-rate FP16 MTP prefix; only updates 1–4,250 feed [`02-Accelerated-MTP-72pct`](experiments/02-Accelerated-MTP-72pct-CE3.016630-5h44m/). |
| [`prefixes/continuation/`](experiments/prefixes/continuation/) | 4,251–6,000 | Continuation inheriting the 4,250 checkpoint before the 72% learning-rate drop in [`02-Accelerated-MTP-72pct`](experiments/02-Accelerated-MTP-72pct-CE3.016630-5h44m/) (see [cooldown.json](experiments/02-Accelerated-MTP-72pct-CE3.016630-5h44m/configs/cooldown.json) and [lineage.json](experiments/02-Accelerated-MTP-72pct-CE3.016630-5h44m/configs/lineage.json)). |

- **Released checkpoints vs. intermediate states:** The four release files are final endpoints of the reference runs; reproducing exact historical mid-run forks requires recreating intermediate parent states and receipts (for example, `python scripts/reconstruct.py experiments/05-Original-MTP-CE3.084107-5h46m /tmp/05` followed by `python scripts/prepare_layout.py /tmp/05 --receipts NEW_DIR` stages the archived `preflight.json` and `gate-reference.json` of [`05-Original-MTP`](experiments/05-Original-MTP-CE3.084107-5h46m/); exploratory folders hold only a patch, so `prepare_layout.py` needs the reconstructed copy).
- **From-scratch reference runs:** `01`–`04` train from scratch on training streams matching the SHA-256 digests in [track_c_manifest.json](reference/manifests/track_c_manifest.json) (their metadata fingerprints differ because shards were prepared separately; see [data-verify.json](reference/final-run-logs/data-verify.json)). Each suite run (`01`–`03`) already has `configs/matched-schedule.patch` applied (`--stop-on-target`, `--matched-schedule`).
- **Sanitized machine bindings:** Hardware GPU UUIDs were removed from published code. Launchers checking a specific GPU read `MINIPLE_GPU_UUID` (`export MINIPLE_GPU_UUID="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"`). Multirate evaluation respects `EVAL_PYTHON`.

## Measurement limits

- **Validation metric:** Average natural-log next-token CE over `128 × 2,048` fixed full-vocabulary targets (`perplexity = exp(CE)`). Auxiliary MTP labels never inflate token counts. Sampled training losses are comparable only within matching objectives. An audit flagged **8,987 exact-matched targets (3.43%)** overlapping training data ([overlap_audit.json](reference/manifests/overlap_audit.json)).
- **Wall clock:** Includes process startup, compilation, scheduled validations, inherited prefix time, and checkpoint writes to the endpoint; excludes idle gaps and post-hoc benchmarks.
- **Comparability:** All runs use a single seed (`1337`). Exploratory runs used 300 W / 310 W limits and mostly shorter horizons; the four Track C reference runs standardize on 350 W and the 18,310-update schedule.
- **Zero-shot scoring:** HellaSwag (10,042) and ARC-Challenge (1,172) use length-normalized accuracy; PIQA (1,838) and ARC-Easy (2,376) use raw accuracy. Deltas are computed from unrounded values; paired analysis reflects evaluation variance for fixed checkpoints, not training-seed variance.
