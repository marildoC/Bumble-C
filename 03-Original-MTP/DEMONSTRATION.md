# Original MTP · demonstration

[Model](README.md) · [Released run](../05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m/) · [Checkpoint](../05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m/checkpoints/) · [Proposal](../PROPOSAL.md)

This demonstration uses the released checkpoint of the **reference original MTP**, `reference-original-mtp-18000.pt`. It follows the course deliverable: the hypothesis, one reproducible evaluation and one meaningful failure case. Generated samples use fixed, disclosed prompts and settings.

## Hypothesis

Scoring the next three tokens under one shared distribution during the first 3,000 updates (weights 4:2:1, fading to next-token only) gives a better early representation. The decoder, execution and rates are unchanged, so throughput matches the baseline. Like all our MTP runs, it uses NorMuon instead of the baseline's Muon. Any time saving must come from reaching the target at fewer updates than the reference baseline on the same GPU.

**Result.** The target was **reached** at update 18,000 with **3.003684** in **10:33:21**. The reference baseline, on the same GPU, did not reach it within 18,310 updates.

## Reproducible evaluation

### 1. Download and verify the checkpoint

```bash
python resources/model_release.py fetch reference-original
python resources/model_release.py verify reference-original
```

Expected output: `Verified reference-original-mtp-18000.pt  5d5501c720c566e7ba16fdd2e5709f50ceb5b3149d0cb93f1f5a6bce546716ca`.

### 2. Frozen validation CE

Run from the repository root on a CUDA machine with the run's own environment.

```bash
model=05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m
python resources/prepare_layout.py "$model"
bash "$model/src/scripts/install.sh"
source "$model/src/.venv/bin/activate"
python "$model/src/scripts/evaluate_loss.py" --checkpoint 05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m/checkpoints/reference-original-mtp-18000.pt \
  --data-dir resources/validation --device cuda --dtype bf16 --batch-size 20 \
  --out runs/reference-original-validation.json
```

Recorded result ([evaluation record](../05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m/results/evaluation.json)): **3.003684** full-vocabulary next-token CE over 262,144 targets. The run used BF16, batch 20, FlashAttention and the Liger loss path on an RTX 3090 with PyTorch 2.8.0+cu128. This matches the trainer's own scheduled validation exactly (difference 0.000000). Preceding scheduled validation: 3.009226 at update 17,750. Qualifying: 3.003684 at update 18,000.

### 3. Zero-shot benchmarks

```bash
python -m pip install -r "$model/src/requirements-eval.txt"
python "$model/src/scripts/evaluate.py" --checkpoint 05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m/checkpoints/reference-original-mtp-18000.pt \
  --data-dir resources/validation --batch-size 8 --out runs/reference-original-zero-shot.json
```

| Task | Metric | Score | Standard error |
|:--|:--|--:|--:|
| HellaSwag | `acc_norm` | 33.11% | 0.47 |
| PIQA | `acc` | 64.91% | 1.11 |
| ARC-Easy | `acc` | 54.04% | 1.02 |
| ARC-Challenge | `acc_norm` | 25.26% | 1.27 |

Full outputs, with dataset revisions and sample counts, are in [benchmarks.json](../05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m/results/benchmarks.json). All tasks were scored without `--limit`.

### 4. Fixed-prompt generation

The repository's portable CPU path loads the full state in FP32 with PyTorch scaled dot-product attention. It decodes greedily (always the most likely token), so the output is deterministic for a given checkpoint and PyTorch version. Settings: 40 new tokens, no sampling, no temperature, no repetition penalty, a beginning-of-text token before the prompt. The prompts are:

1. `The history of science`
2. `The capital of Italy is`
3. `Question: Why do leaves change color in autumn?\nAnswer:`

```bash
python resources/model_release.py generate reference-original --prompt "The history of science" --tokens 40
python resources/model_release.py generate reference-original --prompt "The capital of Italy is" --tokens 40
python resources/model_release.py generate reference-original --prompt $'Question: Why do leaves change color in autumn?\nAnswer:' --tokens 40
```

Outputs recorded on 17 December 2026 with PyTorch 2.8.0 on CPU:

**Prompt 1** · `The history of science`

```text
The history of science and technology is a complex and multifaceted endeavor. It encompasses the development of new technologies, the creation of new knowledge, and the pursuit of knowledge. The history of science and technology is a continuous and dynamic
```

**Prompt 2** · `The capital of Italy is`

```text
The capital of Italy is the city of Pisa. It is located in the province of Pisa, and is situated in the province of Pisa. The capital city is Pisa, and it is located in the province
```

**Prompt 3** · `Question: Why do leaves change color in autumn?\nAnswer:`

```text
Question: Why do leaves change color in autumn?
Answer: Leaves change color in autumn because of the change in the amount of chlorophyll in the leaves. The chlorophyll in leaves is responsible for the color change. The chlorophyll in leaves is responsible for the color change.
```

These are base-model continuations, not answers from an instruction-tuned assistant.

## Failure case

**The objective first hurts, and on its own it saves little time.** While the auxiliary targets are active, the model's next-token CE is far worse than the baseline's, by up to 0.337899 at update 750. It only leads from update 3,000, then leads at every validation (by 0.010905 at update 18,000). Throughput is the same as the baseline's, so the gain in time is small: the target came at update 18,000, only 310 updates before the scheduled end, and 7 min 43 s before the baseline's endpoint. Temporary MTP makes the target reachable on this schedule, but it needs the faster execution of accelerated MTP to shorten training substantially.

**Sample failure.** Prompt 2 names Pisa as the capital of Italy and then loops on it. Prompt 3 gives a partially correct answer (chlorophyll) and then repeats itself.

All results come from one seed and are development-set results on the public validation set.
