from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import track_c as tc

import numpy as np
import torch
import torch.nn as nn

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW
from sampled_softmax import CandidateBuilder, pr360_candidate_count, schedule_transitions
from data_progress import read_progress, wait_for_tokens
from validation_reference import (
    VALIDATION_TOKENS, verify_tokenizer_reference, verify_validation_reference,
)


class MemmapTokenLoader:
    """Sequential low-overhead loader for packed uint16 token streams."""

    def __init__(
        self,
        path: Path,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        seed: int,
        progressive: bool = False,
    ):
        self.path = path
        self.progressive = progressive
        ready = int(read_progress(path)["tokens"]) if progressive else path.stat().st_size // 2
        self.tokens = (np.memmap(path, dtype=np.uint16, mode="r", shape=(ready,))
                       if ready else np.empty(0, dtype=np.uint16))
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = device
        self.rng = np.random.default_rng(seed)
        self.need = batch_size * seq_len + 1
        if not progressive and len(self.tokens) < self.need:
            raise ValueError(
                f"{path} has only {len(self.tokens):,} tokens; need >= {self.need:,}"
            )
        self.pos = 0

    def state_dict(self) -> dict[str, Any]:
        return {"pos": self.pos, "rng": self.rng.bit_generator.state}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.pos = int(state.get("pos", 0))
        if "rng" in state:
            self.rng.bit_generator.state = state["rng"]

    def reset(self, pos: int = 0) -> None:
        self.pos = int(pos)

    def _wrap_if_needed(self) -> None:
        if self.pos + self.need > len(self.tokens):
            max_start = len(self.tokens) - self.need + 1
            self.pos = int(self.rng.integers(0, max_start))

    def next_batch(self, return_cpu_targets: bool = False, batch_size: int | None = None):
        batch_size = self.batch_size if batch_size is None else batch_size
        if not 0 < batch_size <= self.batch_size:
            raise ValueError("batch_size must be between 1 and the loader's configured batch size")
        need = batch_size * self.seq_len + 1
        if self.pos + need > len(self.tokens):
            if self.progressive:
                ready = wait_for_tokens(self.path, self.pos + need)
                self.tokens = np.memmap(self.path, dtype=np.uint16, mode="r", shape=(ready,))
            else:
                self._wrap_if_needed()

        # One contiguous read. Rows overlap by one boundary token so every target
        # is the true next token in the packed stream.
        chunk = np.array(
            self.tokens[self.pos : self.pos + need],
            dtype=np.int64,
            copy=True,
        )
        self.pos += batch_size * self.seq_len

        # The packed stream lets us form B independent T-token rows without a
        # Python loop: y is simply x shifted by one token in the flat stream.
        chunk_cpu = torch.from_numpy(chunk)
        if self.device.type == "cuda":
            chunk_cpu = chunk_cpu.pin_memory()
        chunk_device = chunk_cpu.to(self.device, non_blocking=True)
        x = chunk_device[:-1].view(batch_size, self.seq_len)
        y = chunk_device[1:].view(batch_size, self.seq_len)
        if return_cpu_targets:
            return x, y, chunk[1:]
        return x, y


class DecayMixtureLoader:
    """
    Deterministic two-stage L2 / QA / Multi-Style microbatch mixture.
    """

    stable_pattern = ("l2", "l2", "l2", "qa", "l2", "l2", "l2", "style")
    cooldown_pattern = ("l2", "l2", "qa", "style")

    def __init__(self, l2: MemmapTokenLoader, qa: MemmapTokenLoader, style: MemmapTokenLoader):
        self.loaders = {"l2": l2, "qa": qa, "style": style}
        self.pattern = self.stable_pattern
        self.index = 0

    def set_pattern(self, pattern: tuple[str, ...]) -> None:
        if self.pattern != pattern:
            self.pattern = pattern
            self.index = 0

    def next_batch(self, return_cpu_targets: bool = False):
        name = self.pattern[self.index % len(self.pattern)]
        self.index += 1
        return self.loaders[name].next_batch(return_cpu_targets=return_cpu_targets)

    def state_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "pattern": self.pattern,
            "loaders": {name: loader.state_dict() for name, loader in self.loaders.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.index = int(state.get("index", 0))
        self.pattern = tuple(state.get("pattern", self.stable_pattern))
        if self.pattern not in (self.stable_pattern, self.cooldown_pattern):
            raise ValueError("Checkpoint has an unsupported data-mixture pattern")
        for name, loader_state in state.get("loaders", {}).items():
            if name in self.loaders:
                self.loaders[name].load_state_dict(loader_state)


def parse_args():
    p = argparse.ArgumentParser(
        description="Train MiniPLE PLE64 (146.5M with learned sinks) with Ultra-FineWeb L2 -> L3 decay curriculum"
    )
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("runs/baseline_3b"))
    p.add_argument("--validate-data-only", action="store_true",
                   help="Validate prepared data on CPU and exit without initializing training")

    p.add_argument("--stage1-tokens", type=int, default=2_100_000_000)
    p.add_argument("--decay-tokens", type=int, default=900_000_000)
    p.add_argument("--mix-start-tokens", type=int, default=1_500_000_000,
                   help="Switch from L2-only to the 75/12.5/12.5 mixture after this many tokens")
    p.add_argument("--micro-batch", type=int, default=20)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=2048)

    # Muon hidden matrices and auxiliary AdamW use independent peak rates.
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--muon-lr", type=float, default=8e-4,
                   help="Muon peak LR with Moonlight scaling; --lr controls auxiliary AdamW")
    p.add_argument("--normuon", action="store_true", help="Use magnitude-preserving row-adaptive Muon")
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--muon-ns-steps", type=int, default=5)
    p.add_argument(
        "--warmup-tokens",
        type=int,
        default=10_000_000,
        help="Warm up linearly for this many predicted tokens before holding the peak LR stable",
    )
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad-clip", type=float, default=1.0)

    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument(
        "--eval-sequences",
        type=int,
        default=128,
        help="Number of fixed-length validation sequences per evaluation; independent of training micro-batch",
    )
    p.add_argument(
        "--save-interval",
        type=int,
        default=1000,
        help="Overwrite latest.pt every N optimizer steps (0 disables periodic recovery checkpoints)",
    )
    p.add_argument("--log-interval", type=int, default=10)

    p.add_argument("--attn", choices=["auto", "flash", "sdpa"], default="auto")
    p.add_argument(
        "--loss-backend",
        choices=["auto", "torch", "liger", "chunked"],
        default="auto",
    )
    p.add_argument(
        "--sampled-softmax",
        choices=["pr360", "off"],
        default="pr360",
        help="Training-only shared-negative sampled softmax; validation always uses full vocabulary",
    )
    p.add_argument(
        "--full-softmax-at-decay", action=argparse.BooleanOptionalAction, default=True,
        help="End sampled softmax when WSD cooldown starts",
    )
    p.add_argument("--compile", action="store_true")
    p.add_argument(
        "--compile-mode",
        choices=["default", "max-autotune", "max-autotune-no-cudagraphs"],
        default="max-autotune-no-cudagraphs",
    )
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--ce-chunk-size", type=int, default=2048)
    p.add_argument("--device", default="auto", help="auto, cuda, mps, cpu, cuda:0, ...")
    p.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")

    p.add_argument("--seed", type=int, default=1337)
    restore = p.add_mutually_exclusive_group()
    restore.add_argument("--resume", type=Path, default=None)
    restore.add_argument("--branch-from", type=Path)
    p.add_argument("--track-c", action="store_true", help="Record a matched Track C run via scripts/train.sh")
    p.add_argument("--short-dense", action="store_true", help="Apply the NorMuon 6000–8750 exact-head square-root cooldown")
    p.add_argument("--future-supervision", choices=("candidate", "control"),
                   help="Temporary one-head future targets from scratch, or its ordinary matched suffix")
    p.add_argument("--range-scaled-mlp", action="store_true",
                   help="Use the MTP accelerator with a protected ReLU-squared MLP and a BF16 scorer")
    p.add_argument("--accelerator", metavar="PROFILE",
                   help="Use a measured MTP accelerator from scratch")
    p.add_argument("--joint-study", choices=("double", "control", "extend", "cool72"),
                   help="Locked rate comparison, 6000 extension or 72%% continuation")
    p.add_argument("--dense-endpoint", type=int, choices=(5500, 8750, *range(9250, 12501, 250)),
                   help="Preflight-locked endpoint for the future-supervision comparison")
    p.add_argument("--stop-after-update", type=int, help="Stop and save without changing the schedule")
    p.add_argument("--matched-schedule", action="store_true",
                   help="Run the future-supervision candidate on the reference schedule: linear decay "
                        "from the corpus cooldown to update 18,310, no preflight, gate or clock budget")
    p.add_argument("--stop-on-target", action="store_true",
                   help="Stop after publishing the first qualifying target checkpoint (needs --track-c)")
    return p.parse_args()


def choose_device(spec: str) -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def choose_dtype(spec: str, device: torch.device):
    if spec == "bf16":
        return torch.bfloat16
    if spec == "fp16":
        return torch.float16
    if spec == "fp32":
        return torch.float32
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.float16
    return torch.float32


def autocast_context(device: torch.device, dtype: torch.dtype):
    if device.type in {"cuda", "mps"} and dtype in {torch.float16, torch.bfloat16}:
        return torch.autocast(device_type=device.type, dtype=dtype)
    return contextlib.nullcontext()


def make_optimizer(model: nn.Module, args, device: torch.device):
    """Muon for hidden matrices; fused auxiliary AdamW for embeddings/norms."""
    opt = MuonAdamW(
        model, lr=args.lr, muon_lr=args.muon_lr,
        weight_decay=args.weight_decay, betas=(args.beta1, args.beta2),
        momentum=args.muon_momentum, ns_steps=args.muon_ns_steps,
        normuon=args.normuon, compile_ns=args.compile and device.type == "cuda",
    )
    for group in opt.param_groups:
        print(f"optimizer {group['kind']}: {sum(p.numel() for p in group['params']):,} "
              f"parameters; peak_lr={group['initial_lr']}; decay={group['weight_decay']}")
    return opt


def wsd_lr(
    step: int,
    total_steps: int,
    stage1_steps: int,
    base_lr: float,
    warmup_steps: int,
    sqrt_decay: bool = False,
) -> float:
    """Warmup, stable LR, then the selected decay to zero."""
    warmup_steps = max(1, int(warmup_steps))

    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps

    if step < stage1_steps:
        return base_lr

    decay_steps = max(1, total_steps - stage1_steps)
    decay_index = step - stage1_steps
    # First decay step is close to base_lr; final step reaches zero.
    if decay_steps == 1:
        return 0.0
    frac = min(1.0, decay_index / (decay_steps - 1))
    return base_lr * (1.0 - (math.sqrt(frac) if sqrt_decay else frac))


def apply_learning_rate(optimizer, peak_lr, factor):
    """Use the inherited peaks exactly once, including after a same-run recovery."""
    for group in optimizer.param_groups:
        group["lr"] = group.get("initial_lr", peak_lr) * factor
    return peak_lr * factor


def scheduled_learning_rate(optimizer, peak_lr, step, horizon, start, warmup, sqrt_decay, multiplier):
    f = wsd_lr(step, horizon, start, 1., warmup, sqrt_decay)
    return apply_learning_rate(optimizer, peak_lr, multiplier*f)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer,
    step: int,
    loader_states: dict[str, Any],
    args,
    schedule: dict[str, Any],
    scaler,
    measurement=None,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "loader_states": loader_states,
        "args": vars(args),
        "schedule": schedule,
        "model_config": asdict(model.cfg),
        "scaler": scaler.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
    }
    if measurement is not None:
        payload["track_c"] = measurement
    if torch.cuda.is_available():
        payload["cuda_rng"] = torch.cuda.get_rng_state_all()
    if next(model.parameters()).device.type == "mps":
        payload["mps_rng"] = torch.mps.get_rng_state()

    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def compile_training_model(raw_model: MiniPLE, mode: str) -> MiniPLE:
    return torch.compile(raw_model, mode=mode, dynamic=False)


@torch.no_grad()
def evaluate(model, loader: MemmapTokenLoader, sequences: int, device, dtype):
    """Evaluate a fixed number of T-token sequences independent of micro-batch size."""
    if sequences <= 0:
        raise ValueError("--eval-sequences must be positive")
    if sequences * loader.seq_len + 1 > len(loader.tokens):
        raise ValueError("Validation file is too short for --eval-sequences without repeating data")
    was_training = model.training
    model.eval()
    old_state = loader.state_dict()
    loader.reset(0)
    weighted_loss = 0.0
    seen = 0
    remaining = sequences
    try:
        while remaining > 0:
            take = min(remaining, loader.batch_size)
            x, y = loader.next_batch(batch_size=take)
            with autocast_context(device, dtype):
                loss = model(x, y)
            weighted_loss += float(loss.detach()) * take
            seen += take
            remaining -= take
    finally:
        loader.load_state_dict(old_state)
        model.train(was_training)
    return weighted_loss / seen


def load_metadata(data_dir: Path) -> dict[str, Any]:
    path = data_dir / "metadata.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run prepare_data.py first.")
    return json.loads(path.read_text())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_prepared_data(data_dir: Path, meta: dict[str, Any]) -> None:
    if int(meta.get("format_version", -1)) != 2:
        raise ValueError(
            "Prepared data format is outdated or unknown. Re-run this repo's "
            "prepare_data.py so validation/train/decay slices use the leakage-safe packer."
        )
    packing = meta.get("packing", {})
    if packing.get("split_documents_across_output_files") is not False:
        raise ValueError(
            "Prepared data does not declare document-disjoint output boundaries. "
            "Re-run prepare_data.py with the current repo."
        )
    if int(meta.get("vocab_size", -1)) != 32_768:
        raise ValueError(
            f"This assignment is fixed to vocab_size=32,768; metadata has {meta.get('vocab_size')}"
        )
    tokenizer_meta = meta.get("tokenizer", {})
    tok_name = tokenizer_meta.get("local_file", "tokenizer.json")
    tok_path = data_dir / tok_name
    if not tok_path.exists():
        raise FileNotFoundError(f"Missing frozen tokenizer file: {tok_path}")
    verify_tokenizer_reference(tok_path)
    expected_hash = tokenizer_meta.get("sha256")
    if expected_hash:
        actual_hash = sha256_file(tok_path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"Tokenizer SHA256 mismatch for {tok_path}: expected {expected_hash}, got {actual_hash}"
            )

    files = meta.get("files", {})
    if files.get("val_l2.bin") != VALIDATION_TOKENS:
        raise ValueError(
            f"Prepared data must declare the frozen validation stream with {VALIDATION_TOKENS:,} tokens"
        )
    for name, expected_tokens in files.items():
        path = data_dir / name
        if meta.get("progressive_preparation") and name == "val_l2.bin":
            wait_for_tokens(path, int(expected_tokens))
        if not path.exists():
            raise FileNotFoundError(f"Missing prepared token file: {path}")
        if path.stat().st_size % np.dtype(np.uint16).itemsize != 0:
            raise ValueError(f"Token file has invalid uint16 byte length: {path}")
        actual_tokens = path.stat().st_size // np.dtype(np.uint16).itemsize
        if meta.get("progressive_preparation"):
            progress = read_progress(path)
            actual_tokens = path.stat().st_size // np.dtype(np.uint16).itemsize
            if (progress.get("error") or int(progress["target_tokens"]) != int(expected_tokens)
                    or not 0 <= int(progress["tokens"]) <= actual_tokens <= int(expected_tokens)):
                raise ValueError(f"Invalid data preparation state for {path}: {progress}")
        elif actual_tokens != int(expected_tokens):
            raise ValueError(
                f"Token count mismatch for {path.name}: metadata={int(expected_tokens):,}, "
                f"file={actual_tokens:,}"
            )
    verify_validation_reference(data_dir / "val_l2.bin", expected_tokens=VALIDATION_TOKENS)


def all_loader_states(stage1, decay_l3, decay_l2, val, sampled_builder=None):
    state = {
        "stage1": stage1.state_dict(),
        "decay_l3": decay_l3.state_dict(),
        "decay_l2": decay_l2.state_dict(),
        "val": val.state_dict(),
    }
    if sampled_builder is not None:
        state["sampled_softmax"] = sampled_builder.state_dict()
    return state


def restore_loader_states(state, stage1, decay_l3, decay_l2, val, sampled_builder=None):
    if not state:
        return
    if "stage1" in state:
        stage1.load_state_dict(state["stage1"])
    if "decay_l3" in state:
        decay_l3.load_state_dict(state["decay_l3"])
    if "decay_l2" in state:
        decay_l2.load_state_dict(state["decay_l2"])
    if "val" in state:
        val.load_state_dict(state["val"])
    if sampled_builder is not None and "sampled_softmax" in state:
        sampled_builder.load_state_dict(state["sampled_softmax"])


def log_metrics(out_dir: Path, event: str, **values) -> None:
    """Append one durable, machine-readable record at existing logging points."""
    record = {"time_unix": time.time(), "event": event, **values}
    with (out_dir / "metrics.jsonl").open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")


def main():
    args = parse_args()
    meta = load_metadata(args.data_dir)
    validate_prepared_data(args.data_dir, meta)
    if args.validate_data_only:
        print(f"Prepared data and frozen validation/tokenizer verified: {args.data_dir}")
        return
    for name in ("micro_batch", "grad_accum", "seq_len", "eval_sequences",
                 "log_interval", "ce_chunk_size"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.branch_from and not args.track_c:
        raise ValueError("Branch runs require --track-c")
    if args.short_dense and not (args.track_c and args.normuon and (args.branch_from or args.resume)):
        raise ValueError("--short-dense requires an instrumented NorMuon continuation")
    if args.short_dense and args.stop_after_update not in (None, tc.SHORT_END):
        raise ValueError("Short dense training has a fixed optimization endpoint")
    if args.stop_on_target and not args.track_c:
        raise ValueError("--stop-on-target needs the instrumented --track-c run")
    if args.matched_schedule:
        if (args.future_supervision != "candidate" or args.dense_endpoint or args.short_dense
                or args.branch_from or args.joint_study):
            raise ValueError("--matched-schedule runs the future-supervision candidate from scratch")
    elif bool(args.future_supervision) != bool(args.dense_endpoint):
        raise ValueError("Future supervision requires its locked dense endpoint")
    cool72 = args.joint_study == "cool72"
    if cool72:
        import cooldown as cd
    if args.joint_study:
        import joint_study as joint
        joint.validate(args)
    elif args.dense_endpoint == 5500:
        raise ValueError("5500 is reserved for the joint-rate study")
    if args.accelerator is not None:
        if args.accelerator not in tc.ACCEL_PROFILES:
            raise ValueError(f"Unknown accelerator profile: {args.accelerator}")
        if args.matched_schedule:
            if (not args.range_scaled_mlp or args.compile_mode != "max-autotune-no-cudagraphs"
                    or args.grad_clip != 1.):
                raise ValueError("Accelerator profiles require the compiled range-scaled MTP recipe")
        elif (not args.range_scaled_mlp or (args.branch_from and not args.joint_study)
                or (args.stop_after_update is not None and args.joint_study != "extend")
                or not args.dense_endpoint or (args.dense_endpoint < 9250 and not args.joint_study)
                or args.compile_mode != "max-autotune-no-cudagraphs" or args.grad_clip != 1.):
            raise ValueError("Accelerator profiles require a complete scratch MTP schedule or exact resume")
    elif args.dense_endpoint and args.dense_endpoint > 9250:
        raise ValueError("Longer horizons require a measured accelerator profile")
    if args.range_scaled_mlp and not (args.future_supervision == "candidate" and args.compile
                                     and args.dtype == "bf16" and args.attn == "flash"
                                     and args.loss_backend == "liger" and not args.grad_checkpointing):
        raise ValueError("Range-scaled training requires the compiled BF16/Flash/Liger MTP recipe")
    if args.future_supervision:
        if not (args.track_c and args.normuon and not args.short_dense and args.full_softmax_at_decay
                and args.sampled_softmax == "pr360" and (args.stop_after_update is None or args.range_scaled_mlp)
                and (args.micro_batch, args.grad_accum, args.seq_len, args.seed) == (20, 4, 2048, 1337)):
            raise ValueError("The future-supervision study requires the matched dense scratch recipe")
        if args.future_supervision == "candidate" and args.branch_from and not args.range_scaled_mlp:
            raise ValueError("Future supervision must begin at initialization")
        if args.future_supervision == "control" and not (args.branch_from or args.resume):
            raise ValueError("The matched control must restore its identified ordinary prefix")
    meter = tc.RunMeter(args) if args.track_c else None
    future = None
    if args.future_supervision:
        import future_supervision as fs
        from future_run import FutureRun
        future = FutureRun(args, meter, args.data_dir, meta)
    if meter and (args.seq_len != tc.CONTEXT or args.eval_sequences != tc.EVAL_ROWS):
        raise ValueError("Track C requires the frozen context and validation row count")

    def emit(event, **fields):
        if meter:
            meter.emit(event, **fields)
        else:
            log_metrics(args.out_dir, event, **fields)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)
    training_math = contextlib.nullcontext
    if args.range_scaled_mlp:
        from range_execution import RangeScaledTrainingModel, decoder_math
        if device.type != "cuda" or not torch.cuda.is_bf16_supported():
            raise ValueError("Production range-scaled training requires a BF16-capable CUDA device")
        training_math = decoder_math
    if args.seq_len > MiniPLEConfig.max_seq_len:
        raise ValueError(f"MiniPLE PLE64 supports context <= {MiniPLEConfig.max_seq_len}")

    data_fingerprint = hashlib.sha256(
        json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    vocab_size = int(meta["vocab_size"])
    stage1_tokens = int(meta["stage1_tokens"] if args.stage1_tokens is None else args.stage1_tokens)
    decay_tokens = int(meta["decay_tokens"] if args.decay_tokens is None else args.decay_tokens)

    prepared_files = meta.get("files", {})
    ckpt = None
    restore_path = args.resume or args.branch_from
    if restore_path is not None:
        # Authenticate the designated cross-revision parent on the descriptor being loaded.
        if meter:
            ckpt = meter.load_checkpoint(args, restore_path)
            if device.type == "cuda" and "cuda_rng" not in ckpt:
                raise ValueError("Missing CUDA RNG state for continuation")
        else:
            ckpt = torch.load(restore_path, map_location="cpu", weights_only=False)
        version = 2 if args.normuon else 1
        if ckpt.get("optimizer", {}).get("muon_version") != version:
            raise ValueError(f"Resume requires a MuonAdamW v{version} checkpoint")
        cfg = MiniPLEConfig.from_checkpoint(ckpt["model_config"])
        if cfg.vocab_size != vocab_size or cfg.max_seq_len != args.seq_len:
            raise ValueError("Resume vocabulary/context mismatch; keep data and --seq-len unchanged")
    else:
        cfg = MiniPLEConfig(vocab_size=vocab_size, max_seq_len=args.seq_len)
    cfg.attn_backend = args.attn
    cfg.loss_backend = args.loss_backend
    cfg.gradient_checkpointing = args.grad_checkpointing
    cfg.ce_chunk_size = args.ce_chunk_size
    model_type = fs.FutureSupervisionModel if future and future.candidate else MiniPLE
    raw_model = model_type(cfg).to(device)
    print(f"device: {device}; autocast dtype: {dtype}")
    print(
        f"trainable parameters: {raw_model.num_parameters():,} "
        f"({raw_model.num_parameters()/1e6:.3f}M)"
    )
    print(f"position encoding: local=RoPE; global={'NoPE' if cfg.global_nope else 'RoPE'}")
    print(f"attention layout: {cfg.attention_pattern}")
    print(f"attention windows: local={cfg.local_window}; global/context={cfg.max_seq_len}")
    print(f"learned attention sinks: {cfg.n_layers * cfg.n_heads} (one logit per head)")

    optimizer = make_optimizer(raw_model, args, device)
    if args.accelerator:
        from range_execution import make_scaler
        scaler = make_scaler(device.type, dtype, args.accelerator)
    else:
        scaler = torch.amp.GradScaler(
            device.type, enabled=(device.type in {"cuda", "mps"} and dtype == torch.float16)
        )

    def loader(filename: str, seed_offset: int, batch_size=None):
        return MemmapTokenLoader(
            args.data_dir / filename,
            batch_size or args.micro_batch,
            args.seq_len,
            device,
            args.seed + seed_offset,
            progressive=bool(meta.get("progressive_preparation")),
        )

    stage1_loader = loader("stage1_l2.bin", 10)
    l2_decay_source = loader("decay_l2.bin", 20)
    qa_decay_source = loader("decay_l3_qa.bin", 30)
    style_decay_source = loader("decay_l3_style.bin", 40)
    val_loader = loader("val_l2.bin", 50, tc.EVAL_BATCH if meter else None)
    if args.eval_sequences * args.seq_len + 1 > len(val_loader.tokens):
        raise ValueError("Validation file is too short for --eval-sequences without repeating data")

    decay_l3_loader = DecayMixtureLoader(
        l2_decay_source,
        qa_decay_source,
        style_decay_source,
    )
    decay_l2_loader = l2_decay_source
    sampled_builder = CandidateBuilder(vocab_size) if args.sampled_softmax == "pr360" else None

    tokens_per_step = args.micro_batch * args.seq_len * args.grad_accum
    if stage1_tokens < tokens_per_step or decay_tokens < tokens_per_step:
        raise ValueError(
            "Each stage token budget must be at least one optimizer update "
            f"({tokens_per_step:,} tokens with the current batch geometry)."
        )
    # Floor each stage independently so no source file is ever over-consumed.
    # The short remainder (< one optimizer update) is intentionally unused.
    stage1_steps = stage1_tokens // tokens_per_step
    decay_steps = decay_tokens // tokens_per_step
    total_steps = stage1_steps + decay_steps
    mix_start_steps = args.mix_start_tokens // tokens_per_step
    if not 0 < mix_start_steps <= stage1_steps:
        raise ValueError("--mix-start-tokens must fall at or before the learning-rate cooldown")
    stable_mix_steps = stage1_steps - mix_start_steps
    if (
        stable_mix_steps * args.grad_accum % len(DecayMixtureLoader.stable_pattern)
        or decay_steps * args.grad_accum % len(DecayMixtureLoader.cooldown_pattern)
    ):
        raise ValueError("Token budgets and accumulation must complete both data-mixture cycles")
    stage1_scheduled_tokens = stage1_steps * tokens_per_step
    decay_scheduled_tokens = decay_steps * tokens_per_step
    total_scheduled_tokens = stage1_scheduled_tokens + decay_scheduled_tokens
    mix_start_scheduled_tokens = mix_start_steps * tokens_per_step
    if ("mix_start_tokens" in meta
            and int(meta["mix_start_tokens"]) // tokens_per_step != mix_start_steps):
        raise ValueError("Prepared data mix boundary does not match --mix-start-tokens")
    required_tokens = {"stage1_l2.bin": mix_start_scheduled_tokens}
    curriculum = meta.get("curriculum", {})
    expected_stable = {"Ultra-FineWeb L2": 0.75,
                       "Ultra-FineWeb-L3 English QA Synthetic": 0.125,
                       "Ultra-FineWeb-L3 English Multi-Style Synthetic": 0.125}
    expected_cooldown = {"Ultra-FineWeb L2": 0.5,
                         "Ultra-FineWeb-L3 English QA Synthetic": 0.25,
                         "Ultra-FineWeb-L3 English Multi-Style Synthetic": 0.25}
    if (curriculum.get("stable_l3_mix") != expected_stable
            or curriculum.get("decay_l3_mix") != expected_cooldown):
        raise ValueError("Prepared data metadata must declare the 75/12.5/12.5 stable and 50/25/25 cooldown mixtures")
    source_microbatches = {"l2": 0, "qa": 0, "style": 0}
    for steps, pattern in ((stable_mix_steps, DecayMixtureLoader.stable_pattern),
                           (decay_steps, DecayMixtureLoader.cooldown_pattern)):
        cycles, remainder = divmod(steps * args.grad_accum, len(pattern))
        for source in source_microbatches:
            source_microbatches[source] += cycles * pattern.count(source)
            source_microbatches[source] += pattern[:remainder].count(source)
    for source, filename in (("l2", "decay_l2.bin"),
                             ("qa", "decay_l3_qa.bin"),
                             ("style", "decay_l3_style.bin")):
        required_tokens[filename] = source_microbatches[source] * args.micro_batch * args.seq_len
    for name, count in required_tokens.items():
        if int(prepared_files.get(name, 0)) < count + 1:
            raise ValueError(f"{name} needs {count + 1:,} tokens including the final next-token label; re-prepare data")
    warmup_steps = max(1, math.ceil(args.warmup_tokens / tokens_per_step))
    warmup_scheduled_tokens = warmup_steps * tokens_per_step
    if warmup_steps >= stage1_steps:
        raise ValueError(
            f"Warmup ({warmup_steps:,} steps / {warmup_scheduled_tokens:,} tokens) must finish before "
            f"the stable stage ends ({stage1_steps:,} steps). Reduce --warmup-tokens."
        )

    schedule = {
        "data_fingerprint": data_fingerprint,
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "seq_len": args.seq_len,
        "tokens_per_step": tokens_per_step,
        "stage1_steps": stage1_steps,
        "decay_steps": decay_steps,
        "mix_start_steps": mix_start_steps,
        "mix_start_scheduled_tokens": mix_start_scheduled_tokens,
        "total_steps": total_steps,
        "stage1_scheduled_tokens": stage1_scheduled_tokens,
        "decay_scheduled_tokens": decay_scheduled_tokens,
        "total_scheduled_tokens": total_scheduled_tokens,
        "warmup_tokens_requested": args.warmup_tokens,
        "warmup_steps": warmup_steps,
        "warmup_scheduled_tokens": warmup_scheduled_tokens,
        "lr": args.lr,
        "sampled_softmax": args.sampled_softmax,
        "full_softmax_at_decay": args.full_softmax_at_decay,
        "data_mix_patterns": {
            "stable": DecayMixtureLoader.stable_pattern,
            "cooldown": DecayMixtureLoader.cooldown_pattern,
        },
        "decay_data": "l3_mix",
        "decay_required_tokens": required_tokens,
        "dtype": str(dtype),
    }

    if meter and (total_scheduled_tokens != tc.CAP or tokens_per_step > tc.GRID):
        raise ValueError("Track C needs the exact token cap and at most one grid crossing per update")
    lr_horizon = tc.SHORT_END if args.short_dense else total_steps
    lr_decay_start = tc.SHORT_START if args.short_dense else stage1_steps
    if future and not args.matched_schedule:
        lr_horizon, lr_decay_start = future.horizon, future.cooldown
    if future:
        if (mix_start_steps, stage1_steps, total_steps) != (9155, 12817, 18310):
            raise ValueError("Corpus stage boundaries must follow the original schedule")
        schedule.update(future_supervision=args.future_supervision, auxiliary_ends=3000 if future.candidate else 0,
                        gate_reference_sha256=future.reference_sha,
                        clock_limit_seconds=None if args.matched_schedule else
                        tc.MTP_RUNTIME if args.accelerator else fs.LIMIT_SECONDS)
    if args.joint_study:
        schedule.update(joint_study=args.joint_study, clock_limit_seconds=joint.LIMIT[args.joint_study])
    if cool72:
        restored = ckpt["step"] + 1
        prior_plan = ckpt["schedule"]
        choice = cd.lock_choice(meter.out, meter.run_id, restored, prior_plan.get("cooldown_choice"))
        lr_horizon, lr_decay_start = cd.configure(schedule, choice)
        if args.resume:
            cd.validate_resume(prior_plan, restored, choice)
    full_start = lr_decay_start if args.full_softmax_at_decay else None
    if args.short_dense or future:
        schedule.update(optimization_steps=lr_horizon, cooldown_start=lr_decay_start,
                        cooldown_shape="linear" if args.matched_schedule else "1-sqrt(progress)",
                        full_head_start=full_start)
        print(f"Optimization cooldown and full head: updates {lr_decay_start+1}–{lr_horizon}; original corpus boundaries retained.")
    print(f"effective tokens/update: {tokens_per_step:,}")
    print(
        f"stage1 corpus horizon: {stage1_steps:,} steps ({stage1_scheduled_tokens:,} predicted tokens; "
        f"requested {stage1_tokens:,})"
    )
    print(f"data mix starts: step {mix_start_steps:,} after {mix_start_scheduled_tokens:,} tokens")
    print(
        f"decay:   {decay_steps:,} steps ({decay_scheduled_tokens:,} predicted tokens; "
        f"requested {decay_tokens:,})"
    )
    print(f"total:   {total_steps:,} steps ({total_scheduled_tokens:,} predicted tokens)")
    print(
        f"warmup:  {warmup_steps:,} steps ({warmup_scheduled_tokens:,} predicted tokens; "
        f"requested {args.warmup_tokens:,}) -> peak LR {args.lr:.2e}"
    )
    print(f"uniform-prediction NLL baseline: log(V)={math.log(vocab_size):.4f}")
    if sampled_builder is not None:
        transitions = schedule_transitions(
            total_steps, vocab_size,
            full_start_step=full_start,
        )
        summary = ", ".join(
            f"step {start:,}: {'full' if p == 0 else f'P={p:,}'}"
            for start, p in transitions
        )
        print(f"sampled softmax (PR #360 schedule): {summary}")
        print("validation loss remains full-vocabulary cross entropy")
    else:
        print("sampled softmax: off (full vocabulary for every training step)")

    start_step = 0
    if ckpt is not None:
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        for key in ("weight_decay", "beta1", "beta2", "grad_clip"):
            previous = ckpt.get("args", {}).get(key, getattr(args, key))
            if previous != getattr(args, key):
                raise ValueError(f"Resume optimizer mismatch for {key}: {previous} vs {getattr(args, key)}")
        if "scaler" in ckpt:
            if args.accelerator == "fp16" and any(
                ckpt["scaler"].get(k) != v for k, v in scaler.state_dict().items() if k != "_growth_tracker"
            ):
                raise ValueError("Unexpected FP16 scale or growth policy in checkpoint")
            scaler.load_state_dict(ckpt["scaler"])
        ckpt_schedule = ckpt.get("schedule")
        if ckpt_schedule is not None:
            if ckpt_schedule.get("dtype", str(dtype)) != str(dtype):
                raise ValueError("Resume dtype mismatch; keep --dtype unchanged")
            if ckpt_schedule.get("data_fingerprint") not in {None, data_fingerprint}:
                raise ValueError(
                    "Resume data fingerprint mismatch. Use the exact same prepared "
                    "data/tokenizer metadata when resuming or branching."
                )
            if ckpt_schedule.get("sampled_softmax", "off") != args.sampled_softmax:
                raise ValueError("Resume sampled-softmax mode mismatch; keep the loss schedule unchanged")
            if (sampled_builder is not None
                    and ckpt_schedule.get("full_softmax_at_decay", True) != args.full_softmax_at_decay):
                raise ValueError("Resume full-softmax-at-decay mismatch; keep the loss schedule unchanged")
            if (ckpt_schedule.get("data_mix_patterns") != schedule["data_mix_patterns"]
                    and int(ckpt["step"]) + 1 > mix_start_steps):
                raise ValueError("Cannot change the data-mixture schedule after the mix has started")
            for key in (
                "micro_batch",
                "grad_accum",
                "seq_len",
                "tokens_per_step",
                "stage1_steps",
                "decay_steps",
                "mix_start_steps",
                "total_steps",
                "warmup_tokens_requested",
                "warmup_steps",
                "warmup_scheduled_tokens",
            ):
                previous = ckpt_schedule.get(
                    key, ckpt_schedule.get("stage1_steps", -1) if key == "mix_start_steps" else -1
                )
                if int(previous) != int(schedule[key]):
                    raise ValueError(
                        f"Resume schedule mismatch for {key}: checkpoint={ckpt_schedule.get(key)}, "
                        f"current={schedule[key]}. Keep micro-batch, grad-accum, sequence length, "
                        "token budgets, and warmup unchanged when resuming/branching."
                    )
            ckpt_lr = float(ckpt_schedule.get("lr", float("nan")))
            if not math.isclose(ckpt_lr, float(schedule["lr"]), rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(
                    f"Resume peak-LR mismatch: checkpoint={ckpt_lr}, current={schedule['lr']}. "
                    "Keep --lr unchanged when resuming/branching."
                )
        if future and (args.resume or args.range_scaled_mlp and args.branch_from):
            future.restore(ckpt["track_c"]["future_supervision"])
        start_step = int(ckpt["step"]) + 1
        restore_loader_states(
            ckpt.get("loader_states", {}),
            stage1_loader,
            decay_l3_loader,
            decay_l2_loader,
            val_loader,
            sampled_builder,
        )
        if "torch_rng" in ckpt:
            torch.set_rng_state(ckpt["torch_rng"].cpu())
        if "numpy_rng" in ckpt:
            np.random.set_state(ckpt["numpy_rng"])
        if "python_rng" in ckpt:
            random.setstate(ckpt["python_rng"])
        if device.type == "cuda" and "cuda_rng" in ckpt:
            torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
        if device.type == "mps" and "mps_rng" in ckpt:
            torch.mps.set_rng_state(ckpt["mps_rng"])
        del ckpt
        print(f"resumed from {restore_path} at optimizer step {start_step}")

    model = raw_model
    if args.compile:
        print(f"compiling model with torch.compile(mode={args.compile_mode!r}) ...")
        model = (RangeScaledTrainingModel(raw_model, args.compile_mode, args.accelerator or "wide") if args.range_scaled_mlp
                 else compile_training_model(raw_model, args.compile_mode))

    if start_step > total_steps:
        raise ValueError("Checkpoint is already beyond the final update")

    stop_step = total_steps if args.stop_after_update is None else args.stop_after_update
    if args.short_dense or future:
        stop_step = lr_horizon if args.stop_after_update is None else args.stop_after_update
        if stop_step > lr_horizon:
            raise ValueError("Stop update exceeds the configured optimization horizon")
        if args.short_dense and (meter.first or (meter.out / "target.pt").exists()):
            raise ValueError("A qualifying save already exists")
        limit_seconds = schedule["clock_limit_seconds"] if future else tc.SHORT_LIMIT_SECONDS
        if args.matched_schedule:
            limit_seconds = math.inf
        inherited = (tc.future_prefix_seconds(meter.out, args.future_supervision, args.range_scaled_mlp)
                     if future else tc.SHORT_PREFIX_SECONDS)
        if args.range_scaled_mlp:
            schedule.update(execution=tc.execution_profile(args), inherited_process_seconds=inherited)
        charged_seconds = tc.short_prior_seconds(meter, inherited)
        if charged_seconds + meter.now() >= limit_seconds:
            raise ValueError("The continuation clock is exhausted")
        warm_seconds = 0.0
        warm_updates = 0
    if meter and meter.replay_bound:
        stop_step = min(stop_step, (tc.CAP - meter.replay_bound) // tokens_per_step)
    if (meter or args.stop_after_update is not None) and not start_step < stop_step <= total_steps:
        raise ValueError("Stop update must follow the restored state and lie within the horizon")
    raw_model.train()
    optimizer.zero_grad(set_to_none=True)
    # Keep loss accumulation on-device; calling .item() per microbatch would
    # force a CUDA synchronization and materially reduce single-GPU throughput.
    recent_loss = torch.zeros((), device=device, dtype=torch.float32)
    recent_hard = torch.zeros_like(recent_loss) if future else None
    recent_steps = 0
    window_tokens = 0
    window_start = time.perf_counter()
    start_fields = {}
    boundaries = set()
    widths = set()
    seen_regimes = set()
    if meter:
        transitions = [(0, 0)]
        if sampled_builder:
            transitions = schedule_transitions(
                total_steps, vocab_size, full_start_step=full_start
            )
        boundaries = {mix_start_steps, stage1_steps, warmup_steps, *(i for i, _ in transitions)}
        if future:
            boundaries.update((1500, 2999, 3000, lr_decay_start))
        schedule["vocabulary_transitions"] = transitions
        total_parameters = sum(p.numel() for p in raw_model.parameters())
        # Exact tied output reads every token-embedding row; each input uses one PLE row.
        exact_active = total_parameters - (cfg.vocab_size-1)*cfg.n_layers*cfg.ple_dim
        start_fields = dict(launch_monotonic_ns=meter.launch, active_exact_head=exact_active,
                            deployed=total_parameters, auxiliary=0, run_id=meter.run_id,
                            parent=meter.parent, tokens=meter.tokens,
                            inherited_first=meter.first, preceding=meter.previous, replay_bound=meter.replay_bound,
                            parameters=total_parameters,
                            trainable=raw_model.num_parameters(), device=device.type,
                            torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                            validation_batch=tc.EVAL_BATCH)
    emit("start", step=start_step, total_steps=total_steps,
         resume=str(args.resume) if args.resume else None,
         args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
         model_config=asdict(cfg), schedule=schedule, **start_fields)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def memory():
        if not meter or device.type != "cuda":
            return {}
        return dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device))

    if meter:
        sync()
        emit("training_start", step=start_step, tokens=meter.tokens)
        window_start = time.perf_counter()
    # A clock decision after the 9250 save can move both boundaries by 250.
    step = start_step
    while step < stop_step:
        lr_stage = "stable" if step < lr_decay_start else "decay"
        if step < mix_start_steps:
            data_stage = "L2"
        elif step < stage1_steps:
            data_stage = "l3_mix_75"
        else:
            data_stage = "l3_mix_50"
        stage = f"{lr_stage}-{data_stage}"
        if step >= mix_start_steps:
            pattern = (DecayMixtureLoader.stable_pattern if step < stage1_steps
                       else DecayMixtureLoader.cooldown_pattern)
            decay_l3_loader.set_pattern(pattern)
        active_loader = stage1_loader if step < mix_start_steps else decay_l3_loader

        lr = scheduled_learning_rate(optimizer, args.lr, step, lr_horizon, lr_decay_start,
                                     warmup_steps, bool(args.short_dense or (future and not args.matched_schedule)),
                                     schedule.get("lr_multiplier", 1.))
        optimizer.record_diagnostics = (step + 1) % args.log_interval == 0 or step == start_step

        loss_accum = torch.zeros((), device=device, dtype=torch.float32)
        requested_p = (
            pr360_candidate_count(
                step, total_steps, vocab_size,
                full_start_step=full_start,
            )
            if sampled_builder is not None else 0
        )
        actual_candidate_counts = []
        update_tokens = 0
        if future:
            future.update = step + 1
            weights = fs.future_weights(step + 1) if future.candidate else (0.0, 0.0)
        full_phase = args.accelerator == "phased" and not requested_p
        with contextlib.nullcontext() if full_phase else training_math():
            if args.accelerator:
                model.prepare_update(full=not requested_p)
            for _ in range(args.grad_accum):
                if future and requested_p:
                    batch_loss, width, counts, n, hard = fs.sampled_batch(
                        model, active_loader, sampled_builder, requested_p, device, dtype, weights, future.begin)
                    loss = batch_loss / args.grad_accum
                    recent_hard.add_(hard.float() / args.grad_accum)
                    actual_candidate_counts.append(width)
                    update_tokens += n
                elif requested_p:
                    x, y, cpu_targets = active_loader.next_batch(return_cpu_targets=True)
                    candidates_np, target_pos_np, actual_p = sampled_builder.build(
                        requested_p, cpu_targets
                    )
                    actual_candidate_counts.append(actual_p)
                    if candidates_np is not None:
                        candidates = torch.from_numpy(candidates_np)
                        target_pos = torch.from_numpy(target_pos_np)
                        if device.type == "cuda":
                            candidates = candidates.pin_memory()
                            target_pos = target_pos.pin_memory()
                        candidates = candidates.to(device, non_blocking=(device.type == "cuda"))
                        target_pos = target_pos.to(device, non_blocking=(device.type == "cuda"))
                        with autocast_context(device, dtype):
                            loss = model(
                                x, y, sampled_candidates=candidates, sampled_targets=target_pos
                            ) / args.grad_accum
                    else:
                        with autocast_context(device, dtype):
                            loss = model(x, y) / args.grad_accum
                else:
                    x, y = active_loader.next_batch()
                    actual_candidate_counts.append(vocab_size)
                    if future:
                        future.begin(x.numel(), (0, 0))
                    with autocast_context(device, dtype):
                        loss = model(x, y) / args.grad_accum
                    if future:
                        recent_hard.add_(loss.detach().float())
                if meter and not (future and requested_p):
                    update_tokens += x.numel()
                loss_accum.add_(loss.detach().float())
                scaler.scale(loss).backward()

        if args.range_scaled_mlp and not math.isfinite(float(loss_accum)):
            raise FloatingPointError(f"Nonfinite objective before optimizer update {step + 1}")
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            raw_model.parameters(), args.grad_clip, foreach=(device.type == "cuda"),
            error_if_nonfinite=True,
        )
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if future:
            sync()
            if args.accelerator:
                future.record_clip(step + 1, float(grad_norm))
            future.complete()

        recent_loss.add_(loss_accum)
        recent_steps += 1
        done = step + 1
        processed = done * tokens_per_step
        grid_position = None
        periodic = args.save_interval > 0 and done % args.save_interval == 0
        if meter:
            before = meter.tokens
            meter.tokens += update_tokens
            processed = meter.tokens
            grid_position = tc.scheduled_position(before + meter.replay_bound, processed + meter.replay_bound)
            widths.update(actual_candidate_counts)
        window_tokens += update_tokens if meter else tokens_per_step
        clip_stop = args.accelerator and future.peak_clips >= 10
        flush = clip_stop or optimizer.record_diagnostics or (meter and (
            done in boundaries or grid_position is not None or periodic or done == stop_step))
        if flush:
            sync()
            elapsed = time.perf_counter() - window_start
            if (args.short_dense or future) and done - recent_steps > start_step:
                warm_seconds += elapsed
                warm_updates += recent_steps
            tok_s = window_tokens / max(elapsed, 1e-9)
            avg_loss = float((recent_loss / max(1, recent_steps)).item())
            mem = ""
            if device.type == "cuda":
                mem = f" | peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB"
                if not meter:
                    torch.cuda.reset_peak_memory_stats()
            p_min = min(widths if meter else actual_candidate_counts)
            p_max = max(widths if meter else actual_candidate_counts)
            softmax_status = (
                "full" if p_min >= vocab_size else
                f"P={p_min:,}" if p_min == p_max else f"P={p_min:,}-{p_max:,}"
            )
            print(
                f"step {step+1:6d}/{total_steps} | {stage:18s} | "
                f"tokens {processed/1e6:7.1f}M | loss {avg_loss:.4f} | "
                f"lr {lr:.2e} | grad {float(grad_norm):.2f} | "
                f"softmax {softmax_status} | {tok_s:,.0f} tok/s{mem}"
            )
            window = dict(window_tokens=window_tokens, training_seconds=elapsed,
                          requested_width=requested_p or vocab_size, actual_widths=sorted(widths),
                          steady_window=(done-recent_steps >= warmup_steps and
                                         (stage, tuple(sorted(widths))) in seen_regimes),
                          **memory()) if meter else {}
            if future:
                hard_value = float(recent_hard.item()) / recent_steps
                if args.accelerator == "fp16":
                    window["backward_scale"] = scaler.get_scale()
                window.update(ordinary_training_ce=hard_value, auxiliary_correction=avg_loss-hard_value,
                              loss_kind="weighted_future_ce" if any(weights) else "ordinary_next_token_ce",
                              future_weights=list(weights), logical_second_events=future.second,
                              logical_third_events=future.third)
                recent_hard.zero_()
            emit("train", step=step + 1, tokens=processed,
                        stage=stage, loss=avg_loss, averaged_steps=recent_steps,
                        lr=lr, grad_norm=float(grad_norm), tokens_per_second=tok_s,
                        candidate_min=p_min, candidate_max=p_max, **window,
                        **{"muon_lr": optimizer.param_groups[0]["lr"],
                           **optimizer.diagnostics()})
            if meter:
                seen_regimes.add((stage, tuple(sorted(widths))))
            widths.clear()
            recent_loss.zero_()
            recent_steps = 0
            window_tokens = 0
            window_start = time.perf_counter()

        evaluate_now = grid_position is not None if meter else (
            (args.eval_interval > 0 and done % args.eval_interval == 0) or done == total_steps)
        deciding = cool72 and done == cd.SWITCH
        if future and (clip_stop or deciding or done in (5750, 6000, stop_step) or future.paired and done in (4000, 4250)):
            evaluate_now = True  # Off-grid recovery diagnostics never qualify.
        target_now = False
        goal_now = False
        if evaluate_now:
            t0 = time.perf_counter()
            # Evaluate the uncompiled, ordinary next-token head on frozen rows.
            probe = future.health_probe(raw_model) if args.accelerator else contextlib.nullcontext()
            with probe:
                val_loss = evaluate(raw_model, val_loader, args.eval_sequences, device, dtype)
            extra = {}
            if meter:
                sync()
                eligible = meter.exposure_exact and grid_position is not None
                extra = dict(validation_seconds=time.perf_counter()-t0, eligible=eligible,
                             grid_tokens=grid_position, overshoot_tokens=(
                                 processed+meter.replay_bound-grid_position if grid_position is not None else None))
                goal_now = bool(future and eligible and val_loss <= 3.0)
                target_now = meter.exposure_exact and meter.first is None and tc.qualifies(val_loss, grid_position)
            emit("validation", step=done, tokens=processed, loss=val_loss,
                 perplexity=(math.exp(val_loss) if val_loss < 709 else None) if meter else math.exp(min(val_loss, 20)),
                 sequences=args.eval_sequences, full_vocabulary=True, **extra, **memory())
            print(f"  validation L2 loss: {val_loss:.4f}")
            if meter:
                point = dict(step=done, tokens=processed, loss=val_loss, segment=meter.segment,
                             consumed_tokens=processed+meter.replay_bound if meter.exposure_exact else None)
                if target_now:
                    meter.first = dict(point, preceding=meter.previous)
                if grid_position is not None:
                    meter.previous = point

        finish_reason = None
        clock_fields = {}
        if deciding:
            clock_fields["cooldown_clock"] = dict(
                run_id=meter.run_id, prior=charged_seconds, validation=extra["validation_seconds"],
                sampled=warm_seconds / warm_updates if warm_updates else 2.50,
                healthy=eligible and not meter.replay_bound and not args.resume)
        if (args.short_dense or future) and evaluate_now:
            if future and future.gate(done, val_loss, raw_model, device, dtype):
                finish_reason = "numerical_health" if future.health_stop else "learning_futility"
            elif target_now and args.stop_on_target:
                finish_reason = "target"
            elif goal_now:
                finish_reason = "research_goal"
            elif args.joint_study in ("extend", "cool72") and future.gate_warnings and done < stop_step:
                # The last safe state stays resumable for a deliberate gradient review.
                finish_reason = "projection_review"
            elif target_now and not future:
                finish_reason = "target"
            elif done < stop_step and args.matched_schedule:
                pass  # No clock budget on the reference schedule.
            elif done < stop_step:
                # The cold first update is already charged. Forecast the next grid
                # from warm whole-update windows and allow for evaluation and publication.
                rate = warm_seconds / warm_updates if warm_updates else 2.50
                if future:
                    next_exact = done >= lr_decay_start
                    floor_rate = future.rates.get("exact", 2.37) if next_exact else future.rates["ordinary"]
                    rate = max(rate, floor_rate)
                remaining_tokens = tc.GRID - (processed + meter.replay_bound) % tc.GRID
                updates_to_grid = min(stop_step - done, math.ceil(remaining_tokens / tokens_per_step))
                projected = (charged_seconds + meter.now() + rate * updates_to_grid
                             + extra["validation_seconds"] + 20.0)
                emit("budget", step=done, projected_inclusive_seconds=projected,
                     seconds_per_update=rate, limit=limit_seconds)
                if projected > limit_seconds:
                    finish_reason = "clock"
                warm_seconds = 0.0
                warm_updates = 0
            else:
                finish_reason = "bounded_window" if stop_step < lr_horizon else "planned_endpoint"
            if finish_reason:
                stop_step = done
        roles = []
        if deciding:
            clock_fields["cooldown_clock"]["healthy"] &= not (finish_reason or future.gate_warnings)
            roles.append("milestone_9250.pt")
        if cool72 and done == 6250:
            roles.append("milestone_6250.pt")
        if target_now:
            roles.append("target.pt")
        if future:
            if goal_now:
                roles.append("research_goal.pt")
            if future.candidate and args.joint_study in (None, "extend") and done in (3000, 6000):
                roles.append(f"milestone_{done}.pt")
            if done == 1 and not periodic:
                roles.append("latest.pt")
        if done == mix_start_steps and mix_start_steps < stage1_steps:
            roles.append("mix_start.pt")
        if done == stage1_steps:
            roles.append("stage1_end.pt")
        if future and future.paired and done in (4000, 4250) and (not args.joint_study or done == 4250):
            roles.append(f"milestone_{done}.pt")
        if periodic or (args.range_scaled_mlp and evaluate_now):
            roles.append("latest.pt")
        if done == total_steps:
            roles.append("final_l3_mix.pt")
        elif done == stop_step:
            roles.append(f"partial_{done}.pt")
        if roles:
            t0 = time.perf_counter()
            states = all_loader_states(stage1_loader, decay_l3_loader, decay_l2_loader,
                                       val_loader, sampled_builder)

            def save(path):
                measurement = meter.state(done) if meter else None
                if future:
                    measurement["future_supervision"] = future.state()
                save_checkpoint(path, raw_model, optimizer, step, states, args, schedule,
                                scaler, measurement)

            if meter:
                destination = args.out_dir
                if args.joint_study == "control" and roles == ["latest.pt"]:
                    destination = args.out_dir / "rolling"
                publish = cd.publish if cool72 else tc.publish_checkpoint
                publish(destination, roles, save, segment=meter.segment)
                sync()
                emit("checkpoint", step=done, tokens=processed, roles=roles,
                     checkpoint_seconds=time.perf_counter()-t0, rolling_scratch=cool72 or destination != args.out_dir,
                     **clock_fields,
                     source_positions=dict(zip(tc.STREAMS, (stage1_loader.pos, l2_decay_source.pos,
                                                           qa_decay_source.pos, style_decay_source.pos))), **memory())
            else:
                for role in roles:
                    save(args.out_dir / role)
        if deciding:
            choice = cd.lock_choice(meter.out, meter.run_id, done)
            emit("cooldown_decision", step=done, decision=choice)
            if not finish_reason:
                lr_horizon, lr_decay_start = cd.configure(schedule, choice)
                full_start = lr_decay_start
                boundaries.add(full_start)
                stop_step = min(lr_horizon, (tc.CAP - meter.replay_bound) // tokens_per_step)
        if meter and flush:
            window_start = time.perf_counter()
        if finish_reason:
            emit("future_supervision_finish" if future else "short_dense_finish",
                 step=done, reason=finish_reason,
                 inclusive_seconds=charged_seconds + meter.now())
            break
        step = done

    if not meter and start_step == total_steps:
        # Legacy callers may reopen an already complete checkpoint.
        states = all_loader_states(stage1_loader, decay_l3_loader, decay_l2_loader, val_loader, sampled_builder)
        save_checkpoint(args.out_dir / "final_l3_mix.pt", raw_model, optimizer, total_steps - 1,
                        states, args, schedule, scaler)
    status = "complete" if stop_step == total_steps else "partial"
    final_role = "final_l3_mix.pt" if status == "complete" else f"partial_{stop_step}.pt"
    emit(status, step=stop_step, tokens=meter.tokens if meter else stop_step * tokens_per_step,
         checkpoint=final_role if meter else str(args.out_dir / final_role), **memory())
    if meter or args.stop_after_update is not None:
        (args.out_dir / "status").write_text(status + "\n")


if __name__ == "__main__":
    main()
