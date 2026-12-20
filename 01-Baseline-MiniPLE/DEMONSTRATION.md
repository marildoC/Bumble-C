# MiniPLE baseline · demonstration

[Model](README.md) · [Released run](../05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/) · [Checkpoint](../05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/checkpoints/) · [Proposal](../PROPOSAL.md)

This demonstration uses the released checkpoint of the **reference baseline**, `reference-baseline-miniple-18310.pt`. It follows the course deliverable: the hypothesis, one reproducible evaluation and one meaningful failure case. Generated samples use fixed, disclosed prompts and settings.

## Hypothesis

The baseline is the control, not a candidate. The question it answers: does the unchanged MiniPLE recipe reach the course target of 3.008244 on the reference schedule when it runs on the same RTX 3090, at the same 350 W limit and with the same stopping rule as the two MTP candidates? The supplied assignment run ended exactly at the target, so we expected the control to land very close to it. A candidate counts as faster only against this reference baseline.

**Result.** The run did **not reach** the target. It ended at **3.009984** after all 18,310 updates in **10:41:04**.

## Reproducible evaluation

### 1. Download and verify the checkpoint

```bash
python resources/model_release.py fetch reference-baseline
python resources/model_release.py verify reference-baseline
```

Expected output: `Verified reference-baseline-miniple-18310.pt  f59d25b1d85a1e0661dcf8552cb9eaaf270418784c61b5bbd9a661e051b7b90d`.

### 2. Frozen validation CE

Run from the repository root on a CUDA machine with the run's own environment.

```bash
model=05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m
python resources/prepare_layout.py "$model"
bash "$model/src/scripts/install.sh"
source "$model/src/.venv/bin/activate"
python "$model/src/scripts/evaluate_loss.py" --checkpoint 05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/checkpoints/reference-baseline-miniple-18310.pt \
  --data-dir resources/validation --device cuda --dtype bf16 --batch-size 20 \
  --out runs/reference-baseline-validation.json
```

Recorded result ([evaluation record](../05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/results/evaluation.json)): **3.009984** full-vocabulary next-token CE over 262,144 targets. The run used BF16, batch 20, FlashAttention and the Liger loss path on an RTX 3090 with PyTorch 2.8.0+cu128. This matches the trainer's own scheduled validation exactly (difference 0.000000). No scheduled validation reached the target. The scores belong to the endpoint checkpoint.

### 3. Zero-shot benchmarks

```bash
python -m pip install -r "$model/src/requirements-eval.txt"
python "$model/src/scripts/evaluate.py" --checkpoint 05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/checkpoints/reference-baseline-miniple-18310.pt \
  --data-dir resources/validation --batch-size 8 --out runs/reference-baseline-zero-shot.json
```

| Task | Metric | Score | Standard error |
|:--|:--|--:|--:|
| HellaSwag | `acc_norm` | 33.19% | 0.47 |
| PIQA | `acc` | 64.04% | 1.12 |
| ARC-Easy | `acc` | 53.75% | 1.02 |
| ARC-Challenge | `acc_norm` | 25.26% | 1.27 |

Full outputs, with dataset revisions and sample counts, are in [benchmarks.json](../05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m/results/benchmarks.json). All tasks were scored without `--limit`.

### 4. Fixed-prompt generation

The repository's portable CPU path loads the full state in FP32 with PyTorch scaled dot-product attention. It decodes greedily (always the most likely token), so the output is deterministic for a given checkpoint and PyTorch version. Settings: 40 new tokens, no sampling, no temperature, no repetition penalty, a beginning-of-text token before the prompt. The prompts are:

1. `The history of science`
2. `The capital of Italy is`
3. `Question: Why do leaves change color in autumn?\nAnswer:`

```bash
python resources/model_release.py generate reference-baseline --prompt "The history of science" --tokens 40
python resources/model_release.py generate reference-baseline --prompt "The capital of Italy is" --tokens 40
python resources/model_release.py generate reference-baseline --prompt $'Question: Why do leaves change color in autumn?\nAnswer:' --tokens 40
```

Outputs recorded on 17 December 2026 with PyTorch 2.8.0 on CPU:

**Prompt 1** · `The history of science`

```text
The history of science is a fascinating one, and it is a fascinating one. The history of science is a fascinating one, and it is a fascinating one. The history of science is a fascinating one. The history of
```

**Prompt 2** · `The capital of Italy is`

```text
The capital of Italy is the capital of the United States. The capital of the United Kingdom is the capital of the United Kingdom. The capital of the United States is the capital of the United States. The capital of the United
```

**Prompt 3** · `Question: Why do leaves change color in autumn?\nAnswer:`

```text
Question: Why do leaves change color in autumn?
Answer: Leaves change color in autumn because the leaves are not as green as they were in the past. The leaves change color because the leaves are not as green as they were in the past. The leaves change
```

These are base-model continuations, not answers from an instruction-tuned assistant.

## Failure case

**The control missed the target, and the target sits within run-to-run spread.** The reference baseline ended 0.001740 CE above 3.008244. The same recipe gave 3.008244 in the supplied assignment run and 3.009509 in our earlier reproduction on another machine. Three executions of one recipe span 0.001740 CE across the target line. So a single-seed comparison close to the target can flip with the GPU, the kernels or the run itself. For the candidates, this means the useful evidence is the gap at equal updates (for example 0.024569 CE for accelerated MTP at update 17,500), not the target crossing alone.

**Sample failure.** With greedy decoding, prompts 1 and 2 fall into loops. Prompt 2 states that Italy's capital is the capital of the United States. A 146.5M base model trained on 3B tokens produces fluent text but does not retain simple facts.

All results come from one seed and are development-set results on the public validation set.
