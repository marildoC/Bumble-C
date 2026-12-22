# Reproduction guide


[Project](../) · [All experiments](../05-All-Experiments/) · [Release manifests](models.json) · [Source credits](../NOTICE.md)

## Verify results offline

From the repository root (Python 3.12, stdlib only):

```bash
python resources/verify.py               # Verify manifests, curves, scores, source digests & links
python resources/figures.py              # Optional: rebuild figures (requires matplotlib)
```

The repo includes the [frozen validation set](validation/), [corpus recipe](corpus.json), and [historical training digests](track_c_manifest.json). Each run directory records:

| File | Contents |
|:--|:--|
| `configs/source.json` | Original commit revision and SHA-256 digests of published `src/` files |
| `configs/training.json` / `execution.json` | Model config, launch args, hardware, and package versions |
| `configs/lineage.json` | Stage boundaries, source paths, and elapsed seconds |
| `results/summary.json` / `validation.csv` / `training.jsonl` | Final metrics, scheduled validation curve, and 10-update training windows |
| `results/benchmarks.json` (+ `item-scores.csv` where logged) | Zero-shot accuracies, SEs, sample counts, and dataset revisions |

Target-stopping runs also include `results/target.json`, `results/evaluation.json`, and `results/metrics.jsonl`; patched reference runs include `configs/matched-schedule.patch`.

## Reproduce the reference runs

Exact commands to download the data, build the environment, train each of the four reference runs, and evaluate and use the result. Run every block from the **repository root** unless it starts with `cd`. One RTX 3090 (24 GB) at 350 W, about 12 GB of free disk for the data download and about 1.4 GB per saved checkpoint.

> **Checked on 17 December 2026, without a GPU.**
> - **Data:** the course download, its checksums against [`data.sha256`](data.sha256), `prepare_layout.py` and `train.py --validate-data-only` passed for all four runs, and the launcher's `freeze` and `verify` passed for the three suite runs.
> - **Inference:** the CPU checkpoint commands (`fetch`, `verify`, `generate`) ran.
> - **Not run here:** the installer, training, CUDA evaluation and native generation need the RTX 3090 stack. Their commands are the ones recorded in each run's `configs/execution.json` and `results/result.json`, with paths made relative.

### 1. Data

The course's prepared 3B corpus has the same training bytes, tokenizer and validation file as our runs. It is 6.02 GB in three parts.

```bash
REPO="$PWD"
DATA="$REPO/data/ultrafineweb_3b"
git clone https://github.com/spindro/miniple-challenge.git ../miniple-challenge
python3 ../miniple-challenge/scripts/download_data.py --data-dir "$DATA"
(cd "$DATA" && sha256sum --check "$REPO/resources/data.sha256")
```

All six lines must print `OK`. The downloaded `metadata.json` differs from the one written by our own preparation. Only the training streams, tokenizer and validation bytes are compared, as in the course protocol.

*Alternative:* rebuild the corpus from the pinned upstream datasets. This needs network access and several CPU hours, and it must pass the same checksum command. Run it inside a run's environment from step 2:

```bash
(cd 05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/src && python -u prepare_data.py --out-dir "$DATA")
```

### 2. Environment, once per run folder

All run folders pin the same `requirements.txt`. Pick the folder of the run to reproduce:

| Run | `model=` |
|:--|:--|
| Fast16 | `04-Fast16` |
| Reference accelerated MTP | `05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m` |
| Reference original MTP | `05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m` |
| Reference baseline | `05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m` |

```bash
model=05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m
python3 resources/prepare_layout.py "$model"     # installs the frozen validation set and tokenizer into src/
cd "$model/src"
bash scripts/install.sh                           # Python 3.12 venv: PyTorch 2.8.0 + CUDA 12.8, FlashAttention, Liger
source .venv/bin/activate
CUDA_VISIBLE_DEVICES="" python -u train.py --data-dir "$DATA" --validate-data-only
```

The last line must print `Prepared data and frozen validation/tokenizer verified`. For the three suite runs, also record and check the corpus digests used by the launcher:

```bash
python scripts/track_c_launch.py freeze "$DATA"   # first time only
python scripts/track_c_launch.py verify "$DATA"
```

### 3. Train

Use a fresh output directory. Training stops at the first scheduled validation with CE ≤ 3.0082439556717873 and saves that checkpoint. A run that misses the target ends at update 18,310. The launcher starts the primary clock at process launch and gives every process fresh compiler caches. It records the source, environment and exit of each segment under `OUT/segments/`.

**Reference accelerated MTP**, from `05-All-Experiments/15-…/src`, about 7 h 40 min:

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

**Reference original MTP**, from `05-All-Experiments/16-…/src`, about 10 h 33 min:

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

**Reference baseline**, from `05-All-Experiments/17-…/src`, about 10 h 41 min:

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

**Fast16**, from `04-Fast16/src`, about 7 h 17 min. Its launcher reads the recipe from environment variables, checks the data and waits for an idle GPU. The variables are explained in the [Fast16 README](../04-Fast16/README.md).

```bash
cache="$(mktemp -d)"                            # cold compiler caches, as in the recorded run
GPU_ID=0 DATA_DIR="$DATA" OUT_DIR="$REPO/runs/fast16" \
DTYPE=fp16 FP16_ACCUM=1 LIGER_FP16_MODE=bf16 EVAL_DTYPE=bf16 MLP_BACKEND=fused_fp16acc NORM_BACKEND=fused \
ATTN_SINK_ROWSUM=flash SPLIT_COMPILE=1 LIGER_CHUNK_MEM_CONST=8 MUON_LR=1.6e-3 ADAMW_LR=1.2e-3 \
TARGET_VAL_LOSS=3.0082439556717873 STOP_ON_TARGET=1 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=8 \
TORCHINDUCTOR_CACHE_DIR="$cache/inductor" TRITON_CACHE_DIR="$cache/triton" \
bash scripts/train.sh
```

**Outputs.**
- `metrics.jsonl`: every training window, validation and checkpoint event, on the primary clock.
- The qualifying checkpoint: `target.pt` with `partial_<update>.pt` for the suite runs, `target_reached.pt` for Fast16.
- `final_l3_mix.pt` instead, if the target is missed.
- Milestones and the corpus-boundary states `mix_start.pt` and `stage1_end.pt`.

The published runs are in the [results table](../05-All-Experiments/). Timings depend on the GPU, driver and cooling; CE at the same update should agree up to numerical noise.

### 4. Evaluate

From the run's `src/` with its environment active. Replace `CKPT` with the trained checkpoint, or with a released one fetched in step 5.

```bash
CKPT="$OUT/target.pt"
python scripts/evaluate_loss.py --checkpoint "$CKPT" --data-dir "$REPO/resources/validation" \
  --device cuda --dtype bf16 --batch-size 20 --out "$OUT/frozen-validation.json"
python -m pip install -r requirements-eval.txt  # pinned lm-evaluation-harness; PyTorch must stay unchanged
python scripts/evaluate.py --checkpoint "$CKPT" --data-dir "$REPO/resources/validation" \
  --batch-size 8 --out "$OUT/benchmarks.json"
```

The frozen CE must match the trainer's qualifying validation within 1e-3. For the four released checkpoints it matches exactly. The zero-shot run scores all 15,428 questions. Leave `--limit` unset. It needs network access or cached datasets.

### 5. Use a checkpoint

**Download and verify** a released state with GitHub CLI (the file lands in the run's `checkpoints/` folder):

```bash
python resources/model_release.py fetch reference-accelerated     # or fast16, reference-original, reference-baseline
python resources/model_release.py verify reference-accelerated
```

**CPU generation**, portable FP32 path with greedy decoding (needs `torch`, `numpy`, `tokenizers==0.23.3`):

```bash
python resources/model_release.py generate reference-accelerated --prompt "The history of science" --tokens 40
```

**CUDA generation**, native KV-cache path. Run it from the run's `src/` with its environment active; `--temperature 0` selects greedy decoding.

```bash
python scripts/generate.py --checkpoint ../checkpoints/reference-accelerated-mtp-17500.pt \
  --data-dir "$REPO/resources/validation" --prompt "The history of science" \
  --max-new-tokens 64 --temperature 0
```

Each model's `DEMONSTRATION.md` lists fixed prompts and their recorded outputs. Load only trusted checkpoints: full training states are unpickled.

## Download checkpoints & CPU inference

Download from the [models-v1.0 release](https://github.com/marildoC/Bumble-C/releases/tag/models-v1.0) (manually into `<run>/checkpoints/` using the filename in `manifest.json`) or via GitHub CLI: `python resources/model_release.py fetch <key>`.

| CLI key | Model | Checkpoint file |
|:--|:--|:--|
| `fast16` | [Fast16](../04-Fast16/checkpoints/) | `fast16-17750.pt` |
| `reference-accelerated` | [Reference accelerated MTP](../05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/checkpoints/) | `reference-accelerated-mtp-17500.pt` |
| `reference-original` | [Reference original MTP](../05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m/checkpoints/) | `reference-original-mtp-18000.pt` |
| `reference-baseline` | [Reference baseline](../05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/checkpoints/) | `reference-baseline-miniple-18310.pt` |

See the [CPU inference quickstart](../README.md#checkpoints-and-cpu-inference) (FP32, SDPA, greedy decoding, full SHA-256 verification; pass `--checkpoint PATH` for manual files). Native `src/scripts/generate.py` uses CUDA. Only deserialize trusted checkpoints.

## CUDA environment & scoring

Archived stack: **Linux x86-64, Python 3.12, PyTorch 2.8.0 (CUDA 12.8), FlashAttention 2.8.3.post1, Liger 0.8.4**. Example scoring flow from the repository root after fetching a checkpoint:

```bash
model=05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m
ckpt="$model/checkpoints/reference-accelerated-mtp-17500.pt"
bash "$model/src/scripts/install.sh"
source "$model/src/.venv/bin/activate"
python resources/model_release.py verify reference-accelerated
python "$model/src/scripts/evaluate_loss.py" --checkpoint "$ckpt" \
  --data-dir resources/validation --device cuda --dtype bf16 --batch-size 20 \
  --out runs/accelerated-validation.json
python -m pip install -r "$model/src/requirements-eval.txt"
python "$model/src/scripts/evaluate.py" --checkpoint "$ckpt" \
  --data-dir resources/validation --batch-size 8 --out runs/accelerated-zero-shot.json
```

Evaluation requires network access or cached datasets (leave `--limit` unset; use a separate venv if harness dependencies conflict with training).

## Preparing a new training run

Reconstruct training shards and freeze a local manifest (requires network access, disk space, and CPU time):

```bash
python resources/prepare_layout.py 01-Baseline-MiniPLE
cd 01-Baseline-MiniPLE/src
bash scripts/install.sh && source .venv/bin/activate
python scripts/verify_artifacts.py --checkpoints none
python prepare_data.py --out-dir data/ultrafineweb_3b
python scripts/track_c_launch.py freeze data/ultrafineweb_3b
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
```

Launch training from `01-Baseline-MiniPLE/src`:

```bash
GPU_ID=0 OUT_DIR=runs/new-control bash scripts/train.sh --track-c
```

- `prepare_layout.py` stages frozen validation bytes and distribution metadata without overwriting differing files. For `04-Fast16` (built on upstream v1.1.0), it stages `configs/upstream/` automatically; launch with the variables in [04-Fast16/README.md](../04-Fast16/).
- `configs/execution.json` logs exact Python flags; `scripts/train.sh` and `track_c_launch.py` handle locking and provenance. Use `model_release.py` for the four released Bumble-C reference states.

## Branches & training constraints

- **Shared prefixes:** [NorMuon prefix](prefixes/normuon/) feeds the short dense, early full-vocab, and matched control runs; [double](prefixes/double/) (1–4,250) and [continuation](prefixes/continuation/) (4,251–6,000) feed [Accelerated MTP · 72%](../02-Accelerated-MTP/) (see [cooldown.json](../02-Accelerated-MTP/configs/cooldown.json) and [lineage.json](../02-Accelerated-MTP/configs/lineage.json)).
- **Released checkpoints vs. intermediate states:** The four release files are final endpoints of the reference runs; reproducing exact historical mid-run forks requires recreating intermediate parent states and receipts (optional `--receipts NEW_DIR` on `prepare_layout.py` stages archived hardware receipts for [Original MTP](../03-Original-MTP/)).
- **From-scratch reference runs:** [Fast16](../04-Fast16/) and the three [suite reference runs](reference-runs/) train from scratch on training streams matching the SHA-256 digests in [track_c_manifest.json](track_c_manifest.json) (their metadata fingerprints differ because shards were prepared separately; see [data-verify.json](reference-runs/data-verify.json)). Each suite run's `src/` already has `configs/matched-schedule.patch` applied (`--stop-on-target`, `--matched-schedule`).
- **Sanitized machine bindings:** Hardware GPU UUIDs were removed from published code. Launchers checking a specific GPU read `MINIPLE_GPU_UUID` (`export MINIPLE_GPU_UUID="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"`). Multirate evaluation respects `EVAL_PYTHON`.

## Measurement limits

- **Validation metric:** Average natural-log next-token CE over `128 × 2,048` fixed full-vocabulary targets (`perplexity = exp(CE)`). Auxiliary MTP labels never inflate token counts. Sampled training losses are comparable only within matching objectives. An audit flagged **8,987 exact-matched targets (3.43%)** overlapping training data ([overlap_audit.json](overlap_audit.json)).
- **Wall clock:** Includes process startup, compilation, scheduled validations, inherited prefix time, and checkpoint writes to the endpoint; excludes idle gaps and post-hoc benchmarks.
- **Comparability:** All runs use a single seed (`1337`). Local exploratory runs used 300 W / 310 W limits and mostly shorter horizons; the four reference runs standardize on 350 W and the 18,310-update schedule.
- **Zero-shot scoring:** HellaSwag (10,042) and ARC-Challenge (1,172) use length-normalized accuracy; PIQA (1,838) and ARC-Easy (2,376) use raw accuracy. Deltas are computed from unrounded values; paired analysis reflects evaluation variance for fixed checkpoints, not training-seed variance.
