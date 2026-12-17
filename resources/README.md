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
- **Comparability:** All runs use a single seed (`1337`). Local exploratory runs used 300 W / 310 W limits and shorter horizons; the four reference runs standardize on 350 W and the 18,310-update schedule.
- **Zero-shot scoring:** HellaSwag (10,042) and ARC-Challenge (1,172) use length-normalized accuracy; PIQA (1,838) and ARC-Easy (2,376) use raw accuracy. Deltas are computed from unrounded values; paired analysis reflects evaluation variance for fixed checkpoints, not training-seed variance.
