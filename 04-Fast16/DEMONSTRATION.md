# Fast16 · demonstration

[Model](README.md) · [Released run](./) · [Checkpoint](checkpoints/) · [Proposal](../PROPOSAL.md)

This demonstration uses the released checkpoint of the **Fast16**, `fast16-17750.pt`. It follows the course deliverable: the hypothesis, one reproducible evaluation and one meaningful failure case. Generated samples use fixed, disclosed prompts and settings.

## Hypothesis

FP16 matrix work with FP16 accumulation, fused Triton kernels for the squared-ReLU and normalization, a decoder compiled apart from the loss head, and doubled peak rates (Muon 0.0016, AdamW 0.0012) speed up the unchanged next-token objective. Reaching the target of 3.008244 should then take far less time than the baseline's full schedule.

**Result.** The target was **reached** at update 17,750 with **3.002137** in **7:17:06**, the shortest time to target among our runs. It ran on a different RTX 3090 from the other three reference runs, so this time has no matched baseline.

## Reproducible evaluation

### 1. Download and verify the checkpoint

```bash
python resources/model_release.py fetch fast16
python resources/model_release.py verify fast16
```

Expected output: `Verified fast16-17750.pt  c0752f898a0b169653d7725399141ce4a1256de3da7cc298e3d666ca3de5f523`.

### 2. Frozen validation CE

Run from the repository root on a CUDA machine with the run's own environment.

```bash
model=04-Fast16
python resources/prepare_layout.py "$model"
bash "$model/src/scripts/install.sh"
source "$model/src/.venv/bin/activate"
python "$model/src/scripts/evaluate_loss.py" --checkpoint 04-Fast16/checkpoints/fast16-17750.pt \
  --data-dir resources/validation --device cuda --dtype bf16 --batch-size 20 \
  --out runs/fast16-validation.json
```

Recorded result ([evaluation record](results/evaluation.json)): **3.002137** full-vocabulary next-token CE over 262,144 targets. The run used BF16, batch 20, FlashAttention and the Liger loss path on an RTX 3090 with PyTorch 2.8.0+cu128. This matches the trainer's own scheduled validation exactly (difference 0.000000). Preceding scheduled validation: 3.008384 at update 17,500. Qualifying: 3.002137 at update 17,750.

### 3. Zero-shot benchmarks

```bash
python -m pip install -r "$model/src/requirements-eval.txt"
python "$model/src/scripts/evaluate.py" --checkpoint 04-Fast16/checkpoints/fast16-17750.pt \
  --data-dir resources/validation --batch-size 8 --out runs/fast16-zero-shot.json
```

| Task | Metric | Score | Standard error |
|:--|:--|--:|--:|
| HellaSwag | `acc_norm` | 33.64% | 0.47 |
| PIQA | `acc` | 63.98% | 1.12 |
| ARC-Easy | `acc` | 53.87% | 1.02 |
| ARC-Challenge | `acc_norm` | 25.34% | 1.27 |

Full outputs, with dataset revisions and sample counts, are in [benchmarks.json](results/benchmarks.json). All tasks were scored without `--limit`.

### 4. Fixed-prompt generation

The repository's portable CPU path loads the full state in FP32 with PyTorch scaled dot-product attention. It decodes greedily (always the most likely token), so the output is deterministic for a given checkpoint and PyTorch version. Settings: 40 new tokens, no sampling, no temperature, no repetition penalty, a beginning-of-text token before the prompt. The prompts are:

1. `The history of science`
2. `The capital of Italy is`
3. `Question: Why do leaves change color in autumn?\nAnswer:`

```bash
python resources/model_release.py generate fast16 --prompt "The history of science" --tokens 40
python resources/model_release.py generate fast16 --prompt "The capital of Italy is" --tokens 40
python resources/model_release.py generate fast16 --prompt $'Question: Why do leaves change color in autumn?\nAnswer:' --tokens 40
```

Outputs recorded on 17 December 2026 with PyTorch 2.8.0 on CPU:

**Prompt 1** · `The history of science`

```text
The history of science and technology is a fascinating journey through time and space. From the earliest civilizations to the present day, scientists have explored the universe, explored the cosmos, and developed new technologies. From the earliest civilizations to
```

**Prompt 2** · `The capital of Italy is`

```text
The capital of Italy is located in the province of Pisa, which is situated in the province of Sicily. The capital of Italy is Pisa, and the capital of Sicily is Pisa. The capital of Sic
```

**Prompt 3** · `Question: Why do leaves change color in autumn?\nAnswer:`

```text
Question: Why do leaves change color in autumn?
Answer: Leaves change color in autumn because the leaves are still green and the leaves are still green. The leaves are still green because the leaves are still green. The leaves are still green because the leaves are still
```

These are base-model continuations, not answers from an instruction-tuned assistant.

## Failure case

**FP16 first broke the loss head without any warning sign.** The first full FP16 pilot ([ledger](LEDGER.md) rows 77–78) diverged on both corpora with no loss-scale overflow. Validation CE rose from 10.71 to 13.17 while the training loss fell. The cause was the fused Liger loss head. It stores (softmax − one-hot)/N in the logits' dtype before the gradient scaler applies its scale. In FP16 with N = 40,960, every probability below about 1.2e-3 rounded to zero, so wrong tokens were never pushed down. Rows 79 and 81 confirmed the diagnosis and moved the head to BF16, which this checkpoint uses.

**The 3B run also trails at mid-training.** At equal updates, Fast16 is behind the reference baseline at 22 of the 25 validations from update 7,750 to 13,750, by up to 0.008544 at update 11,750, before the decay. Its time advantage comes from throughput, not from better learning per update in that phase.

**Sample failure.** Greedy decoding loops on prompt 3 ("the leaves are still green"), and prompt 2 places Italy's capital in Pisa and Pisa in Sicily.

All results come from one seed and are development-set results on the public validation set.
