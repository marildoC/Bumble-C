"""Compare eager and compiled validation (``--compiled-eval``) on one checkpoint.

The scheduled validation of a Track C run decides the target crossing, so a
faster validation path must give the same CE as the eager one the reference
used. This script scores the same weights on the frozen protocol (128 x 2048
targets, full vocabulary) twice: eagerly, exactly as ``train.py`` validates
without ``--compiled-eval`` (and as ``scripts/evaluate_loss.py`` scores), and
through ``compiled_eval.CompiledEvaluator`` (compiled decoder for the full
batches, eager partial tail), as ``train.py --compiled-eval`` does. Both run
with cuBLAS FP16 accumulation off, as train.py's validation does.

The report has both CEs, their difference, the wall time of each pass (the
first compiled pass includes compilation) and whether ``|compiled - eager|``
is within ``--tolerance``. Load only self-produced or verified release
checkpoints: they are pickles.

Usage:
  python scripts/check_compiled_eval.py --checkpoint baselines/3b/final_l3_mix.pt \\
      --data-dir baselines/validation --batch-size 20 --dtype bf16 --out report.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from compiled_eval import CompiledEvaluator
from eval_dtype import resolve_eval_dtype
from fp16_accum import fp16_accumulation_disabled

OFFICIAL_BF16_CE = 3.0082439556717873
DEFAULT_TOLERANCE = 5e-5  # a tenth of the FP16-vs-BF16 validation offset (row 81)


def timed_loss(evaluate_fn: Callable[[], float], sync: Callable[[], None]) -> tuple:
    """(loss, seconds) of one validation pass."""
    sync()
    start = time.perf_counter()
    loss = evaluate_fn()
    sync()
    return loss, time.perf_counter() - start


def compare_eager_and_compiled(
    model,
    make_loader: Callable[[], object],
    sequences: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    evaluate: Callable,
    backend: str = "inductor",
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict:
    """Eager CE, compiled CE (two passes) and their difference on the same weights."""
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    evaluator = CompiledEvaluator(model, batch_size, backend=backend)
    with fp16_accumulation_disabled():
        eager, eager_s = timed_loss(
            lambda: evaluate(model, make_loader(), sequences, device, dtype), sync
        )
        first, first_s = timed_loss(
            lambda: evaluate(evaluator, make_loader(), sequences, device, dtype), sync
        )
        second, second_s = timed_loss(
            lambda: evaluate(evaluator, make_loader(), sequences, device, dtype), sync
        )
    delta = first - eager
    return {
        "eager_loss": eager,
        "compiled_loss": first,
        "compiled_loss_second_pass": second,
        "compiled_minus_eager": delta,
        "compiled_passes_identical": first == second,
        "tolerance": tolerance,
        "within_tolerance": math.isfinite(delta) and abs(delta) <= tolerance,
        "eager_seconds": eager_s,
        "compiled_first_pass_seconds": first_s,
        "compiled_second_pass_seconds": second_s,
        "compiled_batches": evaluator.compiled_batches,
        "eager_batches": evaluator.eager_batches,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("baselines/validation"))
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--sequences", type=int, default=128)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.batch_size < 1 or args.sequences < 1:
        raise SystemExit("--batch-size and --sequences must be positive")
    from evaluate_loss import SEQ_LEN, validation_files

    from model import MiniPLE, MiniPLEConfig
    from train import MemmapTokenLoader, choose_device, evaluate, sha256_file

    val_path, val_sha = validation_files(args.data_dir)
    device = choose_device(args.device)
    dtype = resolve_eval_dtype(args.dtype, torch.float32)
    torch.set_float32_matmul_precision("high")
    # Only trusted checkpoints: full training states are pickles.
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    cfg.attn_backend = "flash" if device.type == "cuda" else "sdpa"
    cfg.loss_backend = "liger" if device.type == "cuda" else "chunked"
    cfg.gradient_checkpointing = False
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    step = int(state["step"]) + 1
    del state
    model.to(device).eval()
    batch_size = min(args.batch_size, args.sequences)

    def make_loader():
        return MemmapTokenLoader(val_path, batch_size, SEQ_LEN, device, seed=1387)

    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "step": step,
        "validation_sha256": val_sha,
        "sequences": args.sequences,
        "sequence_length": SEQ_LEN,
        "batch_size": batch_size,
        "dtype": str(dtype),
        "device": str(device),
        "torch_version": torch.__version__,
        "attention_backend": cfg.attn_backend,
        "loss_backend": cfg.loss_backend,
        **compare_eager_and_compiled(
            model,
            make_loader,
            args.sequences,
            batch_size,
            device,
            dtype,
            evaluate,
            tolerance=args.tolerance,
        ),
    }
    report["eager_minus_official_bf16"] = report["eager_loss"] - OFFICIAL_BF16_CE
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
