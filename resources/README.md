# Reproduction guide

[Project](../) · [Experiment table](../05-All-Experiments/) · [Seven release manifests](models.json) · [Source credits](../NOTICE.md)

## Read the evidence offline

Run commands from the repository root in Python 3.12. `python resources/verify.py` uses only the standard library. The repository includes the [frozen scoring inputs](validation/) and the [pinned training sources and data mixture](corpus.json). Training shards are reconstructed separately. The [historical training file hashes](track_c_manifest.json) include the original metadata digest.

| File in each run | What it records |
|:--|:--|
| `configs/source.json` | Original revision, archived source hashes and published file hashes |
| `configs/training.json` | Launch arguments, model configuration, initial schedule and parent |
| `configs/execution.json` | Hardware, package versions and normalized trainer arguments |
| `configs/lineage.json` | Stage boundaries, source paths and elapsed seconds through the fork or final save |
| `results/summary.json` | Final measurements and checkpoint identity |
| `results/training.jsonl` | Recorded training windows including the inherited prefix |
| `results/validation.csv` | Full-vocabulary CE, perplexity and wall time at each scheduled validation |
| `results/benchmarks.json` | Dataset revisions, raw and normalized accuracy, standard errors and sample counts |

Runs that stop at the target loss also keep `results/target.json` (qualifying and preceding validations, both timers, peak memory), `results/evaluation.json` (the frozen CE recomputed from the saved state) and `results/metrics.jsonl` (the unconverted trainer events). The reference runs of the baseline and both MTP recipes add `configs/matched-schedule.patch`, the change applied to their published snapshot.

Where the evaluator recorded individual correctness, `results/item-scores.csv` retains document indices and the two correctness flags. It excludes question text. To redraw the plots, install Matplotlib and run `python resources/figures.py`.

## Download and inference

Use the [Releases page](https://github.com/marildoC/Bumble-C/releases/tag/models-v1.0) with an authorized account. Each released run folder contains its own `checkpoints/manifest.json`. For manual downloads, save the indicated filename there. The GitHub CLI alternative is `python resources/model_release.py fetch accelerated`.

| CLI key | Model | Full state |
|:--|:--|:--|
| `baseline` | [Reproduced control](../01-Baseline-MiniPLE/checkpoints/) | `baseline-miniple-18310.pt` |
| `accelerated` | [Accelerated MTP](../02-Accelerated-MTP/checkpoints/) | `accelerated-mtp-12250.pt` |
| `original` | [Original MTP](../03-Original-MTP/checkpoints/) | `original-mtp-9250.pt` |
| `fast16` | [Fast16](../04-Fast16/checkpoints/) | `fast16-17750.pt` |
| `reference-accelerated` | [Reference accelerated MTP](../05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/checkpoints/) | `reference-accelerated-mtp-17500.pt` |
| `reference-original` | [Reference original MTP](../05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m/checkpoints/) | `reference-original-mtp-18000.pt` |
| `reference-baseline` | [Reference baseline](../05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/checkpoints/) | `reference-baseline-miniple-18310.pt` |

The [CPU instructions](../README.md#run-a-checkpoint-on-cpu) use FP32, PyTorch scaled dot-product attention and greedy decoding. They verify the full file before loading and require a matching state dictionary. Use `--checkpoint PATH` to read a manually stored file. The native `src/scripts/generate.py` uses a different, accelerated CUDA path. Only deserialize trusted training states. The CPU path is intended for short prompts.

## CUDA environment and scoring

The archived environment used Linux x86-64, Python 3.12, PyTorch 2.8.0 with CUDA 12.8, FlashAttention 2.8.3.post1 and Liger 0.8.4. The installation script creates a GPU environment under the selected source directory. Use a fresh checkout. For the accelerated checkpoint, run the following from the root after downloading the asset.

```bash
model=02-Accelerated-MTP
ckpt="$model/checkpoints/accelerated-mtp-12250.pt"
bash "$model/src/scripts/install.sh"
source "$model/src/.venv/bin/activate"
python resources/model_release.py verify accelerated
python "$model/src/scripts/evaluate_loss.py" --checkpoint "$ckpt" \
  --data-dir resources/validation --device cuda --dtype bf16 --batch-size 20 \
  --out runs/accelerated-validation.json
python -m pip install -r "$model/src/requirements-eval.txt"
python "$model/src/scripts/evaluate.py" --checkpoint "$ckpt" \
  --data-dir resources/validation --batch-size 8 --out runs/accelerated-zero-shot.json
```

The evaluation harness needs network access or cached benchmark datasets. Leave `--limit` unset. The archived runs used the pinned harness commit in `requirements-eval.txt`. For comparisons use the same device, task revisions, scoring convention and precision. Run the harness in a separate environment if its dependencies conflict with the training stack.

## Preparing a new baseline

The following example reconstructs the training corpus and creates a new local manifest. Data preparation requires network access to the pinned datasets, storage for shards and caches, and substantial CPU time. The frozen tokenizer and held-out bytes come from the repository. The command that actually starts training is separate.

```bash
python resources/prepare_layout.py 01-Baseline-MiniPLE
cd 01-Baseline-MiniPLE/src
bash scripts/install.sh
source .venv/bin/activate
python scripts/verify_artifacts.py --checkpoints none
python prepare_data.py --out-dir data/ultrafineweb_3b
python scripts/track_c_launch.py freeze data/ultrafineweb_3b
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
```

From that same source directory, with a free GPU and sufficient storage, the following command launches a **new training run**.

```bash
GPU_ID=0 OUT_DIR=runs/new-control bash scripts/train.sh --track-c
```

For other models, `prepare_layout.py` installs only the frozen references and original distribution metadata in the chosen source tree by default. It refuses to overwrite different bytes. Use the launcher for the relevant source snapshot. `configs/execution.json` records the underlying Python arguments, while `scripts/train.sh` and `scripts/track_c_launch.py` also manage locking, source capture and launch metadata. The upstream `download_checkpoints.py` targets the supplied challenge references. Use `model_release.py` for the seven Bumble-C states.

Fast16 builds on upstream release v1.1.0 instead of v1.0. Its `configs/upstream/` folder holds that release's metadata and the records of the supplied reference run, and `prepare_layout.py` installs them in place of the shared files. To launch a new run with the archived recipe, run `GPU_ID=0 OUT_DIR=runs/new-fast16 bash scripts/train.sh` from `04-Fast16/src` with the launcher variables listed in its [README](../04-Fast16/).

## Branches and training constraints

- The [NorMuon prefix](prefixes/normuon/) feeds the short dense, earlier scoring and matched control runs. See the parent digests in their configurations.
- [Original MTP](../03-Original-MTP/) uses `--track-c --normuon --future-supervision candidate --dense-endpoint 9250`. Its launcher requires the matching corpus manifest, gate panel and timing measurements. The original source includes the measurement code. The optional `--receipts NEW_DIR` on `prepare_layout.py` stages the archived inputs for an identical reconstruction. These receipts describe the measured hardware only.
- [Accelerated MTP](../02-Accelerated-MTP/) uses the [double-rate stage](prefixes/double/) through update 4,250 and the [continuation](prefixes/continuation/) through 6,000. The final implementation applies the 72% rate and makes the extra 250 updates conditional on the observed budget. See the [decision](../02-Accelerated-MTP/configs/cooldown.json) and [lineage](../02-Accelerated-MTP/configs/lineage.json).
- Some historical launchers check a specific parent digest, source, hardware measurement or data manifest. Restoring those exact branches needs the associated intermediate state and original records. The four release files are final endpoints. For a fresh replication, recreate and verify those prerequisites before using the branch launcher. A different tokenizer path or library version can change a metadata digest even when binary streams agree. Keep the original checks intact.
- Fast16 trains from scratch on the same binary streams as the baseline. Its four training streams match the SHA-256 digests in [the historical manifest](track_c_manifest.json). Its recorded metadata fingerprint differs, because the corpus was prepared separately. It stops at the first scheduled validation at or below the v1.1.0 reference loss, so its endpoint precedes the scheduled update 18,310.
- The [reference runs](reference-runs/) of the baseline and both MTP recipes train from scratch. Each `src/` folder is the published snapshot of the baseline, original MTP or accelerated MTP with `configs/matched-schedule.patch` already applied. The patch sets the course target in `track_c.py` and adds `--stop-on-target` and, for MTP, `--matched-schedule`. Without these flags the training code behaves like the snapshot. `configs/execution.json` records the full trainer command. The three runs share one prepared corpus. Its four training streams, tokenizer and validation bytes match [the historical manifest](track_c_manifest.json). As with Fast16, the metadata fingerprint differs because the corpus was prepared separately ([verification](reference-runs/data-verify.json)).
- Machine-bound GPU identifiers were removed. Launchers that require a specific GPU read `MINIPLE_GPU_UUID`. For an allocated GPU at index zero, set `export MINIPLE_GPU_UUID="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"`. The multirate evaluator respects `EVAL_PYTHON` and otherwise uses the current interpreter. One help string escapes the percent sign for argparse. Original and published source digests are both retained.

## Measurement limits

The fixed validation metric is average natural-log cross-entropy over 128 × 2,048 ordinary next-token targets. Perplexity is its exponential. Auxiliary labels never multiply the training token count. Candidate-set training losses have a different normalizer and should be compared only within a matching objective. The local overlap review identified 8,987 exact-matched scored targets (3.43%). Treat this as a development measure. The [document audit](overlap_audit.json) accompanies the corpus manifest.

Training time includes startup, compilation, scheduled validations, paid prefixes and checkpoint writes to the recorded endpoint. Idle gaps and post-training benchmarks are excluded. `elapsed_seconds` includes the inherited lineage, while `seconds` in raw training windows is relative to that segment. The last validation usually precedes the final save by a few seconds. The logs are single-seed observations (1337). Different power limits, cooldown lengths and data exposure affect comparisons.

HellaSwag (10,042 questions) and ARC-Challenge (1,172) use length-normalized accuracy. PIQA (1,838) and ARC-Easy (2,376) use raw accuracy. Differences are computed from unrounded scores. The paired analysis covers evaluation uncertainty for these fixed models. It does not measure variance across training seeds.
