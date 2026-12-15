# Accelerated MTP · 72%

A single-GPU training branch for the [MiniPLE challenge](https://github.com/spindro/miniple-challenge) by [@marildoC](https://github.com/marildoC), [@CiottoloMaggico](https://github.com/CiottoloMaggico) and [@AlessioCavedal](https://github.com/AlessioCavedal).

![Python 3.12](resources/badges/python.svg) ![PyTorch 2.8.0](resources/badges/pytorch.svg) ![CUDA 12.8](resources/badges/cuda.svg) ![Linux x86_64](resources/badges/linux.svg)

## How we trained the model

We trained the [146.5M-parameter MiniPLE decoder](02-Accelerated-MTP/src/model.py) on [Ultra-FineWeb L2 and L3](resources/corpus.json). A single output head initially learned from the next three tokens. We phased out the third-token target by update 1,500 and the second by update 3,000, leaving only next-token prediction. After a 62-update warmup, we held both learning rates at their peaks through update 6,000, then at **72% of peak** for updates 6,001–9,500. For updates 9,501–12,250, we switched from 10,240 sampled candidates to the full 32,768-token vocabulary and reduced both rates to zero.

| Historical run on one RTX 3090 | Updates | Predicted tokens | Validation CE | Elapsed |
|---|---:|---:|---:|---:|
| [Accelerated MTP · 72%](02-Accelerated-MTP/) | 12,250 | 2,007,040,000 | **3.016630** | 5h 44m 26s |

The original run used [three stages](02-Accelerated-MTP/configs/lineage.json). The driver fixes the [recorded endpoint](02-Accelerated-MTP/configs/cooldown.json) by default and removes the historical time limit. Its GPU performance has yet to be measured. The [Track C target](https://github.com/spindro/miniple-challenge/blob/main/docs/TRACKS.md#c-reach-the-same-loss-sooner-on-one-rtx-3090) of CE ≤ 3.0082439556717873 remains **unreached**.

## Set up

The [standalone driver](mtp72/) runs the [FP16 decoder](02-Accelerated-MTP/src/range_execution.py) and [NorMuon + AdamW optimizer](02-Accelerated-MTP/src/muon.py) in a single process. A fresh run needs no earlier checkpoints or experiment logs.

Use Linux x86-64, Python 3.12 and one visible BF16-capable NVIDIA GPU. The original machine had 24 GB of VRAM. Allow space for the prepared corpus (~6 GB), the Python environment, dataset and compiler caches, and at least 8 GiB free in the run filesystem.

```bash
git clone --single-branch --branch accelerated-mtp-72 https://github.com/marildoC/Bumble-C.git
cd Bumble-C
export CUDA_VISIBLE_DEVICES=0
export SRC=02-Accelerated-MTP/src
PIP_CONSTRAINT="$PWD/mtp72/constraints.txt" bash "$SRC/scripts/install.sh"
source "$SRC/.venv/bin/activate"
python -m unittest discover -s tests -v
```

All commands below run from the repository root in that shell. For CPU-only testing, see the [test guide](tests/).

## Choose a schedule

```bash
python -m mtp72 plan
python -m mtp72 plan --updates 16000 --cooldown 2750
```

| Default updates | Learning rates | Objective |
|---|---|---|
| 1–6,000 | Warm up for 62 updates to 0.0016 NorMuon and 0.0012 AdamW | Sampled vocabulary. Auxiliary weights fade to zero by update 3,000. |
| 6,001–9,500 | 72% of peak, with optimizer moments retained | Sampled next-token prediction |
| 9,501–12,250 | Both rates decay to zero over 2,750 updates | Full 32,768-token vocabulary |

The **16,000-update example** processes 2,621,440,000 tokens. The requested candidate count rises from 10,240 to 14,336 at update 10,438. Full-vocabulary cooldown begins at 13,251. This is an unmeasured example. The [data mixture](resources/corpus.json) changes at updates 9,156 and 12,818 independently of cooldown. Each update uses 4 × 20 × 2,048 tokens. The maximum is 18,310 updates.

## Prepare and check the data

Run once in a fresh data directory. Preparation streams the pinned training datasets and can take several hours. The tokenizer and validation reference are included. Skip preparation if you already have the complete, frozen corpus.

```bash
python "$SRC/prepare_data.py" --out-dir data/ultrafineweb_3b \
  --tokenizer-json resources/validation/tokenizer.json \
  --validation-reference resources/validation/val_l2.bin
python "$SRC/scripts/track_c_launch.py" freeze data/ultrafineweb_3b
```

```bash
python -m mtp72 check --cuda --updates 16000 --cooldown 2750
```

The check verifies the [corpus hashes](resources/track_c_manifest.json), GPU dependencies and model construction. Omit `--cuda` for CPU inspection. Use `--data PATH` for another corpus location. Neither `check` nor `plan` performs a training update.

## Train from scratch

This command **starts training**. Use a new output directory. Omit the schedule flags to use 12,250 updates. The default seed is 1337.

```bash
python -m mtp72 train --updates 16000 --cooldown 2750 --out runs/mtp-16000
```

The driver logs progress to stdout and `segments/<id>/metrics.jsonl`. It evaluates ordinary next-token CE on 128 frozen sequences every 250 updates and at the endpoint. The first qualifying validation, best result, last pre-cooldown state, latest save and final state are indexed in `checkpoints.json`. Roles can share a file. The driver stops on numerical health failures.

## Recover or continue

**Interrupted run.** Keep the entire output directory. Recovery uses its saved schedule, source hashes and data identity. Replayed work counts against the token cap. An interrupted update is charged conservatively, and uncertain replay precludes a new target claim.

```bash
python -m mtp72 resume --out runs/mtp-16000
```

**Historical continuation.** With a separately supplied original checkpoint from update 4,250, 6,000 or 9,250, use `--parent PATH` on both `check` and `train`. The [accepted hashes](mtp72/recipe.py) identify these files. The driver restores the optimizer, scaler, random states and data positions. The requested update count includes the inherited steps. These intermediate checkpoints are outside the GitHub release. The released 12,250 checkpoint finished at zero learning rate.

## Evaluate a saved checkpoint

```bash
CKPT=$(python -m mtp72 checkpoint --out runs/mtp-16000 --role best) &&
python "$SRC/scripts/evaluate_loss.py" --checkpoint "$CKPT" \
  --data-dir resources/validation --device cuda --dtype bf16 --batch-size 20 \
  --out runs/mtp-16000/validation-best.json
```

Use `--role target` to confirm a qualifying checkpoint. A separate evaluation cannot establish a new crossing. Segment times include setup and compilation. Use the checkpoint event for elapsed time through saving. A continuation's segment time excludes its parent.

## Use the published model

For the existing 12,250-update checkpoint, sign in to GitHub CLI with repository access or use the [release](https://github.com/marildoC/Bumble-C/releases/tag/models-v1.0). Only load trusted training states.

```bash
python resources/model_release.py fetch accelerated
python resources/model_release.py generate accelerated --prompt "The history of science" --tokens 16
```

[Archived results](02-Accelerated-MTP/results/) · [Environment](02-Accelerated-MTP/configs/execution.json) · [Experiment index](05-All-Experiments/) · [Original repository](https://github.com/marildoC/Bumble-C/tree/main) · [Credits](NOTICE.md)
