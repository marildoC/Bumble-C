# Accelerated MTP · demonstration

[Model](README.md) · [Released run](../05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/) · [Checkpoint](../05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/checkpoints/) · [Proposal](../PROPOSAL.md)

This demonstration uses the released checkpoint of the **reference accelerated MTP**, `reference-accelerated-mtp-17500.pt`. It follows the course deliverable: the hypothesis, one reproducible evaluation and one meaningful failure case. Generated samples use fixed, disclosed prompts and settings.

## Hypothesis

Temporary multi-token prediction improves learning per update. FP16 range-scaled matrix work raises throughput by about a third. Doubled peak rates (NorMuon 0.0016, AdamW 0.0012) keep the loss per update at least as good. Together, the target of 3.008244 is reached in less wall-clock time than the reference baseline and original MTP on the same RTX 3090 and schedule.

**Result.** The target was **reached** at update 17,500 with **3.002041** in **7:39:53**, the lowest CE among our runs. The reference baseline, on the same GPU, did not reach it. Original MTP needed 2 h 53 min more.

## Reproducible evaluation

### 1. Download and verify the checkpoint

```bash
python resources/model_release.py fetch reference-accelerated
python resources/model_release.py verify reference-accelerated
```

Expected output: `Verified reference-accelerated-mtp-17500.pt  9bd22b0dcd5df201d3b2ce41062ecedf2b2dc8b67bac4b93f20bbed0cc744b80`.

### 2. Frozen validation CE

Run from the repository root on a CUDA machine with the run's own environment.

```bash
model=05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m
python resources/prepare_layout.py "$model"
bash "$model/src/scripts/install.sh"
source "$model/src/.venv/bin/activate"
python "$model/src/scripts/evaluate_loss.py" --checkpoint 05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/checkpoints/reference-accelerated-mtp-17500.pt \
  --data-dir resources/validation --device cuda --dtype bf16 --batch-size 20 \
  --out runs/reference-accelerated-validation.json
```

Recorded result ([evaluation record](../05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/results/evaluation.json)): **3.002041** full-vocabulary next-token CE over 262,144 targets. The run used BF16, batch 20, FlashAttention and the Liger loss path on an RTX 3090 with PyTorch 2.8.0+cu128. This matches the trainer's own scheduled validation exactly (difference 0.000000). Preceding scheduled validation: 3.010061 at update 17,250. Qualifying: 3.002041 at update 17,500.

### 3. Zero-shot benchmarks

```bash
python -m pip install -r "$model/src/requirements-eval.txt"
python "$model/src/scripts/evaluate.py" --checkpoint 05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/checkpoints/reference-accelerated-mtp-17500.pt \
  --data-dir resources/validation --batch-size 8 --out runs/reference-accelerated-zero-shot.json
```

| Task | Metric | Score | Standard error |
|:--|:--|--:|--:|
| HellaSwag | `acc_norm` | 33.30% | 0.47 |
| PIQA | `acc` | 65.23% | 1.11 |
| ARC-Easy | `acc` | 53.75% | 1.02 |
| ARC-Challenge | `acc_norm` | 26.28% | 1.29 |

Full outputs, with dataset revisions and sample counts, are in [benchmarks.json](../05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m/results/benchmarks.json). All tasks were scored without `--limit`.

### 4. Fixed-prompt generation

The repository's portable CPU path loads the full state in FP32 with PyTorch scaled dot-product attention. It decodes greedily (always the most likely token), so the output is deterministic for a given checkpoint and PyTorch version. Settings: 40 new tokens, no sampling, no temperature, no repetition penalty, a beginning-of-text token before the prompt. The prompts are:

1. `The history of science`
2. `The capital of Italy is`
3. `Question: Why do leaves change color in autumn?\nAnswer:`

```bash
python resources/model_release.py generate reference-accelerated --prompt "The history of science" --tokens 40
python resources/model_release.py generate reference-accelerated --prompt "The capital of Italy is" --tokens 40
python resources/model_release.py generate reference-accelerated --prompt $'Question: Why do leaves change color in autumn?\nAnswer:' --tokens 40
```

Outputs recorded on 17 December 2026 with PyTorch 2.8.0 on CPU:

**Prompt 1** · `The history of science`

```text
The history of science is a fascinating and complex subject that spans centuries. From ancient civilizations to modern science, the field has evolved over time, with each passing year bringing new discoveries and innovations. This article aims to provide a
```

**Prompt 2** · `The capital of Italy is`

```text
The capital of Italy is the city of Pisa, which is located in the city of Pisa. The capital city of Pisa is Pisa, which is also known as Pisa. The capital city of Pisa
```

**Prompt 3** · `Question: Why do leaves change color in autumn?\nAnswer:`

```text
Question: Why do leaves change color in autumn?
Answer: Leaves change color in autumn because of the sun’s heat. The leaves of a plant are exposed to the sun’s heat, which causes the leaves to turn yellow. The leaves of a plant are exposed
```

These are base-model continuations, not answers from an instruction-tuned assistant.

## Failure case

**Higher rates cost loss per update in the middle of training.** At equal updates, accelerated MTP trails [original MTP](../05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m/) at 33 of the 34 scheduled validations from update 7,000 through 15,250, by up to 0.014233 CE at update 10,250. It only overtakes during the linear decay and leads by 0.013679 at update 17,500. The speed gain therefore comes from throughput, while the doubled rates help only once they decay. FP16 execution and the doubled rates changed together, so this run cannot separate their effects.

**Development failure.** The first FP16 attempt ([ledger](LEDGER.md) rows A06–A10) failed three times: an FP16 overflow at update 3,501 (a per-layer embedding projection reached −67,806), a narrowed operand in the compiled backward pass at 3,761, and a nonfinite loss at 4,980. This cost 2.77 GPU-hours and led to the BF16 precision boundaries used here.

**Sample failure.** The answer to prompt 3 is fluent but wrong ("because of the sun's heat"), and prompt 2 names Pisa as the capital of Italy.

All results come from one seed and are development-set results on the public validation set.
