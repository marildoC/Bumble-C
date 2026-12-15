"""Create a tiny synthetic prepared-data directory for local smoke/profiling runs.

Training files hold random token ids, so the losses are meaningless. Ids follow a
Zipf law (exponent 1.2, ids permuted): a 40,960-token microbatch then has about
8k distinct targets, like text, so the sampled-softmax path stays sampled at
P=10,240. Uniform ids would give about 23k distinct targets and silently
escalate every microbatch to the full softmax.
The directory only exercises the real training path (data checks, loaders,
mixture switches, sampled/full softmax, eval, checkpoints, profiler) without
the 6 GB corpus. The frozen validation file and tokenizer are symlinked from
baselines/validation, so the hash checks are the real ones.

The matching train.py geometry/budget flags are written to smoke_args.txt; pass
them through EXTRA_ARGS (see README).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "baselines" / "validation"
VOCAB_SIZE = 32_768
STABLE_MIX = {
    "Ultra-FineWeb L2": 0.75,
    "Ultra-FineWeb-L3 English QA Synthetic": 0.125,
    "Ultra-FineWeb-L3 English Multi-Style Synthetic": 0.125,
}
COOLDOWN_MIX = {
    "Ultra-FineWeb L2": 0.5,
    "Ultra-FineWeb-L3 English QA Synthetic": 0.25,
    "Ultra-FineWeb-L3 English Multi-Style Synthetic": 0.25,
}
ZIPF_EXPONENT = 1.2
TRAINING_FILES = (
    "stage1_l2.bin",
    "decay_l2.bin",
    "decay_l3_qa.bin",
    "decay_l3_style.bin",
)


def smoke_schedule(updates: int, grad_accum: int) -> dict[str, int]:
    """Split ``updates`` into stage-1, mixture-start and cooldown update counts.

    Satisfies train.py's checks: complete 8-microbatch stable and 4-microbatch
    cooldown mixture cycles, a mixture start inside stage 1, and one warm-up
    update that ends before the stable stage does.
    """
    if grad_accum % 4:
        raise ValueError(
            "grad_accum must be a multiple of 4 for complete mixture cycles"
        )
    if updates < 6:
        raise ValueError("updates must be at least 6")
    decay = updates // 3
    stage1 = updates - decay
    mix_start = stage1 // 2
    if (stage1 - mix_start) * grad_accum % 8:
        mix_start -= 1
    return {"stage1": stage1, "mix_start": mix_start, "decay": decay}


def write_smoke_data(
    out_dir: Path,
    micro_batch: int,
    grad_accum: int,
    seq_len: int,
    updates: int,
    seed: int = 0,
) -> list[str]:
    """Write the data directory and return the matching train.py arguments."""
    schedule = smoke_schedule(updates, grad_accum)
    tokens_per_step = micro_batch * grad_accum * seq_len
    # Every source is sized for the whole run plus margin; the schedule never
    # needs more than updates * tokens_per_step tokens from one file.
    file_tokens = (updates + 2) * tokens_per_step + 1
    out_dir.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(VOCAB_SIZE).astype(np.uint16)
    files = {}
    for name in TRAINING_FILES:
        ranks = (rng.zipf(ZIPF_EXPONENT, size=file_tokens) - 1) % VOCAB_SIZE
        permutation[ranks].tofile(out_dir / name)
        files[name] = file_tokens
    for name in ("val_l2.bin", "tokenizer.json"):
        (out_dir / name).symlink_to(REFERENCE / name)
    files["val_l2.bin"] = (REFERENCE / "val_l2.bin").stat().st_size // 2
    tokenizer_sha = hashlib.sha256(
        (REFERENCE / "tokenizer.json").read_bytes()
    ).hexdigest()
    meta = {
        "format_version": 2,
        "synthetic_smoke_data": True,
        "note": "Random training tokens for smoke/profiling only; not a training corpus.",
        "packing": {"split_documents_across_output_files": False},
        "vocab_size": VOCAB_SIZE,
        "tokenizer": {"local_file": "tokenizer.json", "sha256": tokenizer_sha},
        "files": files,
        "stage1_tokens": schedule["stage1"] * tokens_per_step,
        "decay_tokens": schedule["decay"] * tokens_per_step,
        "mix_start_tokens": schedule["mix_start"] * tokens_per_step,
        "curriculum": {"stable_l3_mix": STABLE_MIX, "decay_l3_mix": COOLDOWN_MIX},
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    args = [
        "--micro-batch",
        str(micro_batch),
        "--grad-accum",
        str(grad_accum),
        "--seq-len",
        str(seq_len),
        "--stage1-tokens",
        str(meta["stage1_tokens"]),
        "--decay-tokens",
        str(meta["decay_tokens"]),
        "--mix-start-tokens",
        str(meta["mix_start_tokens"]),
        "--warmup-tokens",
        str(tokens_per_step),
    ]
    (out_dir / "smoke_args.txt").write_text(" ".join(args) + "\n")
    return args


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path("data/smoke"))
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--updates", type=int, default=24)
    args = parser.parse_args()
    train_args = write_smoke_data(
        args.out_dir, args.micro_batch, args.grad_accum, args.seq_len, args.updates
    )
    print(f"wrote {args.out_dir}; train.py flags: {' '.join(train_args)}")


if __name__ == "__main__":
    main()
