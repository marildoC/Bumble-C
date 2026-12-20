# PROFILE MARKERS. Format: PROFILE[<phase>/<region>] (<kind>): why it is selected.
# Phases: P0 SETUP (launch -> first update), P1 STEP (one optimizer update),
#         P2 LOG, P3 EVAL, P4 CKPT, P5 END.
# Kinds:  wall  = host-side monotonic timer.
#         cuda  = GPU work; only meaningful with --profile sync (CUDA synchronized
#                 at region boundaries) or inside a --profile trace window.
#         trace = only visible in a torch.profiler trace (--profile trace).
# "Wrapped" markers are timed by profiling.Profiler via prof.start()/prof.stop()
# calls (no re-indentation of the reference code). With --profile off (the
# default) every call is a no-op, so the reference run is unchanged.
#
# PROFILE[P0/process_start] (wall): the Track C primary timer starts at process
#   launch. Not wrapped: profiling.launch_monotonic() reads the kernel start
#   time from /proc, so interpreter start-up and imports are included.
from __future__ import annotations

import argparse
import contextlib
import atexit
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW
from profiling import NULL_PROFILER, Profiler, launch_monotonic
from sampled_softmax import PR360_CANDIDATE_COUNTS
from sampled_softmax import CandidateBuilder, pr360_candidate_count, schedule_transitions
from compiled_eval import CompiledEvaluator
from fp16_accum import (
    fp16_accumulation_context,
    fp16_accumulation_disabled,
    validate_fp16_accum,
)
from split_compile import SplitCompiledModel
from liger_head import validate_liger_fp16_mode
from fp16_mlp import validate_mlp_backend
from lr_schedule import check_resume_lr_schedule, lr_decay_bounds, stops_at_lr_end
from arch_options import (
    apply_overrides, check_parameter_band, check_resume_overrides, requested_overrides,
)
from eval_dtype import resolve_eval_dtype
from timing import TargetTracker, cuda_memory_stats
from data_progress import read_progress, wait_for_tokens
from validation_reference import (
    VALIDATION_TOKENS, verify_tokenizer_reference, verify_validation_reference,
)


class MemmapTokenLoader:
    """Sequential low-overhead loader for packed uint16 token streams."""

    # Training loaders get the run's Profiler; the validation loader keeps the
    # no-op one so eval reads are not counted as P1 data regions.
    profiler = NULL_PROFILER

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
            # PROFILE[P1/data_wait] (wall): progressive preparation can block
            #   here waiting for tokens. A data stall counts in the primary timer and
            #   must not hide inside the step time.
            #   Not wrapped separately: it is inside P1/data_fetch (the caller's
            #   region); progressive data is not used in the reference setup.
            if self.progressive:
                ready = wait_for_tokens(self.path, self.pos + need)
                self.tokens = np.memmap(self.path, dtype=np.uint16, mode="r", shape=(ready,))
            else:
                self._wrap_if_needed()

        # PROFILE[P1/data_read] (wall): synchronous memmap read plus int64 copy on
        #   the training thread (about 41k tokens per microbatch). It is cold on first
        #   touch (page cache), and nothing prefetches it, so the GPU can starve.
        #   Wrapped as "P1/data_read" (the wait/wrap check above is outside it but
        #   inside P1/data_fetch).
        self.profiler.start("P1/data_read")
        # One contiguous read. Rows overlap by one boundary token so every target
        # is the true next token in the packed stream.
        chunk = np.array(
            self.tokens[self.pos : self.pos + need],
            dtype=np.int64,
            copy=True,
        )
        self.pos += batch_size * self.seq_len
        self.profiler.stop("P1/data_read")

        # The packed stream lets us form B independent T-token rows without a
        # Python loop: y is simply x shifted by one token in the flat stream.
        # PROFILE[P1/data_h2d] (wall + trace): pin_memory() makes an extra host
        #   copy into a pinned buffer (from PyTorch's caching host allocator) on every
        #   call. The H2D copy is non_blocking, but the pinning copy is paid inline
        #   on the training thread before every forward.
        #   Wrapped as "P1/data_h2d". In sync mode the stop() synchronizes, so the
        #   non_blocking transfer is included.
        self.profiler.start("P1/data_h2d")
        chunk_cpu = torch.from_numpy(chunk)
        if self.device.type == "cuda":
            chunk_cpu = chunk_cpu.pin_memory()
        chunk_device = chunk_cpu.to(self.device, non_blocking=True)
        self.profiler.stop("P1/data_h2d")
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
    # BooleanOptionalAction (default off, as before) adds --no-compile so a local
    # smoke/profiling run can override the reference --compile flag.
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument(
        "--compile-mode",
        choices=["default", "max-autotune", "max-autotune-no-cudagraphs"],
        default="max-autotune-no-cudagraphs",
    )
    # Track C options (README section 1). Defaults keep the reference run unchanged.
    p.add_argument("--split-compile", action=argparse.BooleanOptionalAction, default=False,
                   help="With --compile: compile only the decoder, so a sampled-softmax "
                        "width change does not recompile it (same math)")
    p.add_argument("--liger-chunk-mem-const", type=int, default=1,
                   help="Liger chunk_mem_const for the training loss head (1 = Liger "
                        "default); validation keeps 1")
    p.add_argument("--sampled-fp32-weight", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="Keep sampled-softmax rows in FP32 so their gradient is not "
                        "rounded to BF16 (changes training numerics)")
    p.add_argument("--mlp-backend",
                   choices=["reference", "fused", "fused_prologue", "fused_fp16acc",
                            "fused_fp16acc_even"],
                   default="reference",
                   help="fused: ReLU^2 backward in the da GEMM epilogue (A7a); "
                        "fused_prologue: also saves only h and recomputes relu(h)^2 "
                        "inside the dW2 GEMM (A7b-lite); fused_fp16acc (M1, needs "
                        "--dtype fp16 --fp16-accum): ReLU^2 in FP16-accumulating fc1 "
                        "and da Triton GEMM epilogues; fused_fp16acc_even (M1-E): "
                        "M1 with an unmasked kernel path and two tile configs")
    p.add_argument("--qkv-backend", choices=["reference", "fused"], default="reference",
                   help="fused: qkv projection backward without the dq/dk/dv cat (#4)")
    p.add_argument("--norm-backend", choices=["reference", "fused", "fused_fwd"],
                   default="reference",
                   help="fused: residual add + MLP pre-norm with a one-pass backward (N1); "
                        "fused_fwd: N1 plus a one-pass forward writing s and the norm (N2a)")
    p.add_argument("--muon-buckets", choices=["shape", "merged"], default="shape",
                   help="merged: tall Muon matrices join their transpose's bucket (#5)")
    p.add_argument("--rope-impl", choices=["reference", "pairswap"], default="reference",
                   help="pairswap: interleaved RoPE without stack/cat, training only (A6)")
    p.add_argument("--attn-sink-rowsum", choices=["recompute", "flash"],
                   default="recompute",
                   help="flash: reuse FlashAttention's backward row sum for the sink "
                        "gradient (A5)")
    p.add_argument("--target-val-loss", type=float, default=None,
                   help="Track C: save target_reached.pt and stop timers at the first "
                        "scheduled validation <= this CE")
    p.add_argument("--stop-on-target", action="store_true", default=False,
                   help="Stop training immediately after saving the target checkpoint")
    p.add_argument("--compiled-eval", action=argparse.BooleanOptionalAction, default=False,
                   help="With --compile: run full validation batches through a compiled "
                        "decoder and fall back to eager on any partial tail batch (same math)")
    p.add_argument("--fp16-accum", action=argparse.BooleanOptionalAction, default=False,
                   help="Track C A11 (changes training numerics): with --dtype fp16, enable "
                        "cuBLAS FP16 accumulation and prefer ATEN GEMMs in Inductor")
    p.add_argument("--fp16-accum-mode", choices=("all", "forward"), default="all",
                   help="Scope of --fp16-accum: 'all' (forward+backward) or 'forward' only")
    p.add_argument("--liger-fp16-mode", choices=("default", "sum", "bf16"),
                   default="default",
                   help="Track C A11 (needs --dtype fp16): Liger head in training mode. "
                        "sum: reduction='sum' then divide by the token count (no FP16 "
                        "underflow of the in-forward gradients); bf16: head in BF16")
    p.add_argument("--eval-dtype", choices=("train", "bf16", "fp16", "fp32"),
                   default="train",
                   help="Track C: autocast dtype of the scheduled validations. train (default) "
                        "reuses --dtype; bf16 matches the reference's BF16 validation")
    p.add_argument("--lr-decay-start-step", type=int, default=None,
                   help="Track C Step 2b (training change): first update of the linear LR "
                        "decay (default: the data cooldown boundary, stage1_steps). Data order, "
                        "mixture boundaries, softmax schedule and validation are unchanged")
    p.add_argument("--lr-decay-end-step", type=int, default=None,
                   help="Track C Step 2b (training change): update at which the LR reaches "
                        "zero and the run ends (default: total_steps); a multiple of "
                        "--eval-interval")
    p.add_argument("--n-layers", type=int, default=None,
                   help="Track C Step 2b: number of blocks (fresh runs; needs "
                        "--attention-pattern of that length)")
    p.add_argument("--d-ff", type=int, default=None, help="Track C Step 2b: MLP width")
    p.add_argument("--ple-dim", type=int, default=None,
                   help="Track C Step 2b: per-layer embedding channels")
    p.add_argument("--attention-pattern", default=None,
                   help="Track C Step 2b: one G (global) or L (local) per layer")
    p.add_argument("--grad-scaler-init-scale", type=float, default=65536.0,
                   help="Initial loss scale for GradScaler when --dtype fp16 is active")
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--ce-chunk-size", type=int, default=2048)
    p.add_argument("--device", default="auto", help="auto, cuda, mps, cpu, cuda:0, ...")
    p.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")

    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--resume", type=Path, default=None)

    # Profiling and pilot options (Track C). Defaults leave the reference run unchanged.
    # Literal choices: scripts/check_starter.py executes parse_args() in isolation.
    # tests/test_profiling.py checks they equal profiling.MODES.
    p.add_argument("--profile", choices=("off", "sync", "trace"), default="off",
                   help="off: no profiling; sync: CUDA-synchronized region timers "
                        "(additive, but removes CPU/GPU overlap); trace: torch.profiler window")
    p.add_argument("--profile-skip-steps", type=int, default=3,
                   help="Updates excluded from steady-state profile statistics (compile/warm-up)")
    p.add_argument("--profile-trace-start", type=int, default=20,
                   help="--profile trace: start capturing after this many completed updates")
    p.add_argument("--profile-trace-steps", type=int, default=5,
                   help="--profile trace: number of updates captured")
    p.add_argument("--max-steps", type=int, default=0,
                   help="Pilot/profiling only: stop after N updates (0 = full schedule). "
                        "The run is incomplete: no final checkpoint is written.")
    p.add_argument("--force-candidates", type=int, default=-1,
                   help="Profiling only (requires --max-steps): use this sampled-softmax "
                        "width for every update (0 = full vocabulary) instead of the "
                        "schedule. Not a valid training run.")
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
        compile_ns=args.compile and device.type == "cuda",
        merge_transposed=args.muon_buckets == "merged",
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
) -> float:
    """Warmup -> Stable -> linear Decay to zero."""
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
    return base_lr * (1.0 - frac)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer,
    step: int,
    loader_states: dict[str, Any],
    args,
    schedule: dict[str, Any],
    scaler,
):
    # PROFILE[P4/ckpt_gather] (wall): building the payload copies RNG state and
    #   references GPU tensors. torch.save then moves about 1.4 GB (model + FP32
    #   Muon/AdamW state) device->host. It is fully synchronous and blocks training.
    #   Not wrapped here: timed by the callers (P4/*, P5/final_ckpt).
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
    if torch.cuda.is_available():
        payload["cuda_rng"] = torch.cuda.get_rng_state_all()
    if next(model.parameters()).device.type == "mps":
        payload["mps_rng"] = torch.mps.get_rng_state()

    # PROFILE[P4/ckpt_write] (wall): serialization plus a disk write of about 1.4 GB.
    #   It depends on storage speed and runs at least 21 times in the reference run
    #   (18 latest.pt, mix_start, stage1_end, final). The Track C target checkpoint
    #   write is part of the primary timer. Not wrapped here (see P4/ckpt_gather).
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
            # PROFILE[P3/eval_forward] (cuda + trace): the caller passes raw_model,
            #   so validation runs in eager mode (not compiled) with a full-vocabulary
            #   Liger CE. Batches are 20,20,...,8 (7 batches); the last one is partial.
    #   Not wrapped: covered by P3/eval; per-batch split only in a trace.
            with autocast_context(device, dtype):
                loss = model(x, y)
            # PROFILE[P3/eval_sync] (wall): float() forces a host sync per batch.
            #   This serializes the 7 eval batches (no CPU/GPU overlap). Not wrapped.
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


def sanitize_metric_value(value: float, allow_nonfinite: bool) -> float | None:
    """Convert non-finite metrics to None only when GradScaler may skip a step."""
    if allow_nonfinite and not math.isfinite(value):
        return None
    return value


def clip_gradients(parameters, max_norm: float, *, foreach: bool,
                   scaler_enabled: bool) -> torch.Tensor:
    """Clip gradients; allow non-finite norms only when GradScaler will skip."""
    return torch.nn.utils.clip_grad_norm_(
        parameters, max_norm, foreach=foreach,
        error_if_nonfinite=not scaler_enabled,
    )


def main():
    args = parse_args()
    # PROFILE[P0/data_validation] (wall): reads metadata, hashes the tokenizer and
    #   the frozen val_l2.bin (about 10 MB SHA256), stats every token file. It is a
    #   fixed setup cost inside the primary timer. Timed with a plain host clock and
    #   recorded as "P0/data_validation" once the profiler exists: validation must
    #   still run before any device/CUDA access or output creation (see
    #   tests/test_prepared_validation.py), and it is host-only, so no sync is needed.
    validation_start = time.perf_counter()
    meta = load_metadata(args.data_dir)
    validate_prepared_data(args.data_dir, meta)
    validation_seconds = time.perf_counter() - validation_start
    if args.validate_data_only:
        print(f"Prepared data and frozen validation/tokenizer verified: {args.data_dir}")
        return
    if args.split_compile and not args.compile:
        raise ValueError("--split-compile requires --compile")
    if args.compiled_eval and not args.compile:
        raise ValueError("--compiled-eval requires --compile")
    if args.stop_on_target and args.target_val_loss is None:
        raise ValueError("--stop-on-target requires --target-val-loss")
    if args.max_steps < 0:
        raise ValueError("--max-steps must be non-negative")
    if args.force_candidates >= 0:
        if args.max_steps == 0:
            raise ValueError("--force-candidates is profiling-only and requires --max-steps")
        if args.force_candidates and (args.sampled_softmax != "pr360"
                                      or args.force_candidates not in PR360_CANDIDATE_COUNTS):
            raise ValueError(f"--force-candidates must be 0 or one of {PR360_CANDIDATE_COUNTS} "
                             "with --sampled-softmax pr360")
    if args.profile != "off":
        args.out_dir.mkdir(parents=True, exist_ok=True)
    prof = Profiler(args.profile, args.out_dir, choose_device(args.device),
                    skip_steps=args.profile_skip_steps,
                    trace_start=args.profile_trace_start,
                    trace_steps=args.profile_trace_steps)
    target_tracker = TargetTracker(
        args.target_val_loss,
        stop_on_target=args.stop_on_target,
        launch_t=launch_monotonic(),
        sync=(torch.cuda.synchronize if choose_device(args.device).type == "cuda"
              else lambda: None),
    )
    prof.record("P0/data_validation", validation_seconds)
    for name in ("micro_batch", "grad_accum", "seq_len", "eval_sequences",
                 "log_interval", "ce_chunk_size", "liger_chunk_mem_const"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    args.out_dir.mkdir(parents=True, exist_ok=True)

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
    validate_fp16_accum(args.fp16_accum, dtype, device, mode=args.fp16_accum_mode)
    validate_liger_fp16_mode(args.liger_fp16_mode, dtype)
    validate_mlp_backend(args.mlp_backend, dtype, args.fp16_accum, args.fp16_accum_mode)
    eval_dtype = resolve_eval_dtype(args.eval_dtype, dtype)
    if not math.isfinite(args.grad_scaler_init_scale) or args.grad_scaler_init_scale <= 0:
        raise ValueError("--grad-scaler-init-scale must be finite and positive")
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
    # PROFILE[P0/resume_load] (wall): torch.load of a 1.4 GB pickle on CPU. Only
    #   used on resume, but resumed segments count fully in the timed total.
    #   Wrapped as "P0/resume_load" (the load only; restoring state is in setup).
    if args.resume is not None:
        # Check optimizer format before constructing the model.
        prof.start("P0/resume_load")
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        prof.stop("P0/resume_load")
        if ckpt.get("optimizer", {}).get("muon_version") != 1:
            raise ValueError("Resume requires a MuonAdamW v1 checkpoint")
        cfg = MiniPLEConfig.from_checkpoint(ckpt["model_config"])
        if cfg.vocab_size != vocab_size or cfg.max_seq_len != args.seq_len:
            raise ValueError("Resume vocabulary/context mismatch; keep data and --seq-len unchanged")
    else:
        cfg = MiniPLEConfig(vocab_size=vocab_size, max_seq_len=args.seq_len)
    # Track C Step 2b: opt-in architecture (fresh runs only; resume must match).
    if ckpt is not None:
        check_resume_overrides(cfg, requested_overrides(args))
    else:
        apply_overrides(cfg, requested_overrides(args))
    cfg.attn_backend = args.attn
    cfg.loss_backend = args.loss_backend
    cfg.gradient_checkpointing = args.grad_checkpointing
    cfg.ce_chunk_size = args.ce_chunk_size
    if ckpt is not None:
        # Track C A2/A3 change training rounding: keep them fixed on resume.
        for name in ("liger_chunk_mem_const", "sampled_fp32_weight", "mlp_backend",
                     "qkv_backend", "norm_backend", "rope_impl", "attn_sink_rowsum",
                     "liger_fp16_mode"):
            if getattr(cfg, name) != getattr(args, name):
                raise ValueError(
                    f"Resume {name} mismatch: checkpoint={getattr(cfg, name)}, "
                    f"current={getattr(args, name)}. Keep it unchanged when resuming."
                )
    cfg.liger_chunk_mem_const = args.liger_chunk_mem_const
    cfg.sampled_fp32_weight = args.sampled_fp32_weight
    cfg.liger_fp16_mode = args.liger_fp16_mode
    cfg.mlp_backend = args.mlp_backend
    cfg.qkv_backend = args.qkv_backend
    cfg.norm_backend = args.norm_backend
    cfg.rope_impl = args.rope_impl
    cfg.attn_sink_rowsum = args.attn_sink_rowsum
    # PROFILE[P0/model_build] (wall): CPU init of 146M params (normal_ on large
    #   embeddings) followed by .to(device). This also creates the CUDA context
    #   (first CUDA call), which can take seconds. Wrapped as "P0/model_build".
    prof.start("P0/model_build")
    raw_model = MiniPLE(cfg).to(device)
    prof.stop("P0/model_build")
    check_parameter_band(raw_model.num_parameters())
    print(f"device: {device}; autocast dtype: {dtype}")
    if eval_dtype != dtype:
        print(f"validation autocast dtype: {eval_dtype}")
    print(
        f"trainable parameters: {raw_model.num_parameters():,} "
        f"({raw_model.num_parameters()/1e6:.3f}M)"
    )
    print(f"position encoding: local=RoPE; global={'NoPE' if cfg.global_nope else 'RoPE'}")
    print(f"attention layout: {cfg.attention_pattern}")
    print(f"attention windows: local={cfg.local_window}; global/context={cfg.max_seq_len}")
    print(f"learned attention sinks: {cfg.n_layers * cfg.n_heads} (one logit per head)")

    # PROFILE[P0/optimizer_build] (wall): groups params and wraps the Muon bucket
    #   update in torch.compile (lazy: the real compile cost lands in the first step).
    #   Wrapped as "P0/optimizer_build". The optimizer gets the profiler so the
    #   Muon/AdamW split is timed inside MuonAdamW.step (see muon.py).
    prof.start("P0/optimizer_build")
    optimizer = make_optimizer(raw_model, args, device)
    optimizer.profiler = prof
    prof.stop("P0/optimizer_build")
    scaler = torch.amp.GradScaler(
        device.type,
        init_scale=args.grad_scaler_init_scale,
        enabled=(device.type in {"cuda", "mps"} and dtype == torch.float16),
    )

    def loader(filename: str, seed_offset: int):
        return MemmapTokenLoader(
            args.data_dir / filename,
            args.micro_batch,
            args.seq_len,
            device,
            args.seed + seed_offset,
            progressive=bool(meta.get("progressive_preparation")),
        )

    # PROFILE[P0/loader_build] (wall): opens five memmaps. This should be cheap;
    #   it is timed to confirm it (progressive mode reads progress files).
    #   Wrapped as "P0/loader_build"; training loaders get the profiler for the
    #   P1/data_read and P1/data_h2d regions.
    prof.start("P0/loader_build")
    stage1_loader = loader("stage1_l2.bin", 10)
    l2_decay_source = loader("decay_l2.bin", 20)
    qa_decay_source = loader("decay_l3_qa.bin", 30)
    style_decay_source = loader("decay_l3_style.bin", 40)
    val_loader = loader("val_l2.bin", 50)
    for training_loader in (stage1_loader, l2_decay_source, qa_decay_source, style_decay_source):
        training_loader.profiler = prof
    prof.stop("P0/loader_build")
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

    lr_decay_start, lr_decay_end = lr_decay_bounds(
        stage1_steps, total_steps, warmup_steps, args.eval_interval,
        args.lr_decay_start_step, args.lr_decay_end_step,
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

    print(f"effective tokens/update: {tokens_per_step:,}")
    print(
        f"stable LR: {stage1_steps:,} steps ({stage1_scheduled_tokens:,} predicted tokens; "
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
    if (lr_decay_start, lr_decay_end) != (stage1_steps, total_steps):
        print(f"LR decay (Track C Step 2b): updates {lr_decay_start:,} -> {lr_decay_end:,}; "
              "data, mixture and softmax schedules unchanged")
    if sampled_builder is not None:
        transitions = schedule_transitions(
            total_steps, vocab_size,
            full_start_step=stage1_steps if args.full_softmax_at_decay else None,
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
            scaler.load_state_dict(ckpt["scaler"])
        check_resume_lr_schedule(ckpt.get("args", {}), args)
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
        print(f"resumed from {args.resume} at optimizer step {start_step}")

    # PROFILE[P0/compile_wrap] (wall): torch.compile only wraps the model here.
    #   Tracing, Inductor codegen and max-autotune benchmarking happen lazily in
    #   the first forward/backward (see P1/first_step_compile).
    #   Wrapped as "P0/compile_wrap" to confirm it is cheap.
    prof.start("P0/compile_wrap")
    fp16_accum_stack = contextlib.ExitStack()
    fp16_accum_stack.enter_context(fp16_accumulation_context(args.fp16_accum))
    atexit.register(fp16_accum_stack.close)
    model = raw_model
    eval_model = raw_model
    if args.compile:
        print(f"compiling model with torch.compile(mode={args.compile_mode!r}) ...")
        if args.split_compile:
            model = SplitCompiledModel(raw_model, args.compile_mode)
        else:
            model = compile_training_model(raw_model, args.compile_mode)
        if args.compiled_eval:
            eval_model = CompiledEvaluator(raw_model, args.micro_batch)
    prof.stop("P0/compile_wrap")

    if start_step > total_steps:
        raise ValueError("Checkpoint is already beyond the final update")

    raw_model.train()
    optimizer.zero_grad(set_to_none=True)
    # Keep loss accumulation on-device; calling .item() per microbatch would
    # force a CUDA synchronization and materially reduce single-GPU throughput.
    recent_loss = torch.zeros((), device=device, dtype=torch.float32)
    recent_steps = 0
    window_tokens = 0
    # PROFILE[P0/setup_end] (wall): end of setup and start of the Track C
    #   secondary timer ("immediately before the first update"). The historical
    #   "start" event below is logged at this boundary. prof.setup_end() writes the
    #   setup record (P0 regions, seconds since launch, environment facts).
    window_start = time.perf_counter()
    target_tracker.mark_training_start()
    log_metrics(args.out_dir, "start", step=start_step, total_steps=total_steps,
                resume=str(args.resume) if args.resume else None,
                args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                model_config=asdict(cfg), schedule=schedule)
    prof.setup_end(start_step=start_step, total_steps=total_steps,
                   parameters=raw_model.num_parameters(),
                   force_candidates=args.force_candidates, max_steps=args.max_steps)
    stopped_early = False
    completed_steps = total_steps  # earlier with --lr-decay-end-step (Track C Step 2b)

    # PROFILE[P1/step_total] (cuda + wall): time each full optimizer update
    #   (4 microbatches + optimizer). Wrapped as "P1/update" (loop top to
    #   zero_grad). prof.end_step() also records the whole iteration (update +
    #   log + eval + checkpoints) as wall_s, the denominator for every share.
    # PROFILE[P1/first_step_compile] (wall): the first update (start_step)
    #   includes lazy compilation of model fwd/bwd (max-autotune) and the Muon
    #   update_bucket. This is the largest one-off cost in the primary timer and
    #   is sensitive to the cache state (cold vs warm). Not a separate region: the
    #   summary reports the first --profile-skip-steps updates apart from the
    #   steady state. Recompiles also happen when the sampled-softmax width
    #   changes (10,240 -> 14,336 at update 10,438; full-vocab path from update
    #   12,818). Log them with TORCH_LOGS=recompiles; profile each width with
    #   --force-candidates.
    for step in range(start_step, total_steps):
        prof.start("P1/update")
        lr_stage = "stable" if step < stage1_steps else "decay"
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

        lr_factor = wsd_lr(
            step,
            lr_decay_end,  # total_steps unless --lr-decay-end-step (Track C Step 2b)
            lr_decay_start,  # stage1_steps unless --lr-decay-start-step
            1.0,
            warmup_steps,
        )
        lr = args.lr * lr_factor
        for group in optimizer.param_groups:
            group["lr"] = group.get("initial_lr", args.lr) * lr_factor
        optimizer.record_diagnostics = (step + 1) % args.log_interval == 0 or step == start_step

        loss_accum = torch.zeros((), device=device, dtype=torch.float32)
        requested_p = (
            pr360_candidate_count(
                step, total_steps, vocab_size,
                full_start_step=stage1_steps if args.full_softmax_at_decay else None,
            )
            if sampled_builder is not None else 0
        )
        if args.force_candidates >= 0:
            # Profiling only: pin one softmax width so each phase's cost can be
            # measured in a short run (the data source stays the scheduled one).
            requested_p = args.force_candidates
        actual_candidate_counts = []
        for _ in range(args.grad_accum):
            if requested_p:
                # PROFILE[P1/data_fetch] (wall): see data_read/data_h2d in
                #   MemmapTokenLoader. This is the per-microbatch host-side input cost.
                #   Wrapped as "P1/data_fetch" (contains data_read and data_h2d).
                prof.start("P1/data_fetch")
                x, y, cpu_targets = active_loader.next_batch(return_cpu_targets=True)
                prof.stop("P1/data_fetch")
                # PROFILE[P1/candidate_build] (wall): CPU NumPy work over a
                #   32k-entry mask for 40,960 targets per microbatch, on the training
                #   thread, in updates 1-12,817 (70% of the run). If it is slower
                #   than GPU work for the previous microbatch, the GPU idles.
                #   Wrapped as "P1/candidate_build".
                prof.start("P1/candidate_build")
                candidates_np, target_pos_np, actual_p = sampled_builder.build(
                    requested_p, cpu_targets
                )
                prof.stop("P1/candidate_build")
                actual_candidate_counts.append(actual_p)
                if candidates_np is not None:
                    # PROFILE[P1/candidate_h2d] (wall): two more pinning copies and
                    #   H2D transfers per microbatch (target_pos is 40,960 int64).
                    #   Wrapped as "P1/candidate_h2d".
                    prof.start("P1/candidate_h2d")
                    candidates = torch.from_numpy(candidates_np)
                    target_pos = torch.from_numpy(target_pos_np)
                    if device.type == "cuda":
                        candidates = candidates.pin_memory()
                        target_pos = target_pos.pin_memory()
                    candidates = candidates.to(device, non_blocking=(device.type == "cuda"))
                    target_pos = target_pos.to(device, non_blocking=(device.type == "cuda"))
                    prof.stop("P1/candidate_h2d")
                    # PROFILE[P1/forward] (cuda + trace): compiled decoder plus the
                    #   sampled linear-CE. Use a trace for the per-layer split (see model.py
                    #   markers): attention, MLP, PLE, loss head. Wrapped as "P1/forward".
                    prof.start("P1/forward")
                    with autocast_context(device, dtype):
                        loss = model(
                            x, y, sampled_candidates=candidates, sampled_targets=target_pos
                        ) / args.grad_accum
                    prof.stop("P1/forward")
                else:
                    prof.start("P1/forward")
                    with autocast_context(device, dtype):
                        loss = model(x, y) / args.grad_accum
                    prof.stop("P1/forward")
            else:
                # PROFILE[P1/data_fetch] + PROFILE[P1/forward] (full-vocab path):
                #   cooldown updates 12,818-18,310 (30% of the run) use the full
                #   32,768-way Liger CE. Expect a slower forward/backward than the
                #   sampled phase, so profile both phases separately
                #   (--force-candidates 0). Same region names as the sampled path.
                prof.start("P1/data_fetch")
                x, y = active_loader.next_batch()
                prof.stop("P1/data_fetch")
                actual_candidate_counts.append(vocab_size)
                prof.start("P1/forward")
                with autocast_context(device, dtype):
                    loss = model(x, y) / args.grad_accum
                prof.stop("P1/forward")
            loss_accum.add_(loss.detach().float())
            # PROFILE[P1/backward] (cuda + trace): usually the largest GPU region
            #   (about 2x forward). It includes the Liger CE backward and the gradient
            #   scatter into the tied FP32 embedding. Wrapped as "P1/backward".
            prof.start("P1/backward")
            if args.fp16_accum and args.fp16_accum_mode == "forward":
                with fp16_accumulation_disabled():
                    scaler.scale(loss).backward()
            else:
                scaler.scale(loss).backward()
            prof.stop("P1/backward")

        # PROFILE[P1/grad_clip] (cuda + wall): error_if_nonfinite=True makes
        #   clip_grad_norm_ check the norm on the host. This is a hidden CUDA sync
        #   on every update that drains the GPU queue, so the next step's CPU work
        #   (data read, candidate build) cannot overlap GPU work.
        #   Wrapped as "P1/grad_clip" (unscale + clip). In trace mode the sync
        #   shows up as a GPU idle gap after this range.
        prof.start("P1/grad_clip")
        scaler.unscale_(optimizer)
        grad_norm = clip_gradients(
            raw_model.parameters(), args.grad_clip,
            foreach=(device.type == "cuda"),
            scaler_enabled=scaler.is_enabled(),
        )
        prof.stop("P1/grad_clip")
        # PROFILE[P1/optimizer_step] (cuda + trace): Muon Newton-Schulz on
        #   bucketed hidden matrices (5 iterations in BF16) plus fused AdamW on the
        #   58.7M embedding/PLE params. See muon.py markers for the split.
        #   Wrapped as "P1/optimizer_step" (contains P1/opt_muon and P1/opt_adamw).
        prof.start("P1/optimizer_step")
        scaler.step(optimizer)
        scaler.update()
        prof.stop("P1/optimizer_step")
        # PROFILE[P1/zero_grad] (trace): set_to_none frees gradients. The cost
        #   is reallocation in the next backward; only visible in a trace.
        #   Not wrapped: freeing is host-only and negligible.
        optimizer.zero_grad(set_to_none=True)
        prof.stop("P1/update")
        # Peak memory must be read before the log block resets the CUDA peak stats.
        prof.note_memory()

        recent_loss.add_(loss_accum)
        recent_steps += 1
        window_tokens += tokens_per_step

        # PROFILE[P2/log] (wall): every 10 updates. Explicit synchronize, .item(),
        #   float(grad_norm), Muon diagnostics (extra GPU reductions on these steps),
        #   print, and a JSONL append. The existing tok/s window includes eval and
        #   checkpoint time when they fall in the window, so it is not a clean
        #   steady-state throughput figure. Wrapped as "P2/log" (only on log steps).
        log_step = (step + 1) % args.log_interval == 0 or step == start_step
        if log_step:
            prof.start("P2/log")
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - window_start
            tok_s = window_tokens / max(elapsed, 1e-9)
            avg_loss = float((recent_loss / max(1, recent_steps)).item())
            mem = ""
            if device.type == "cuda":
                target_tracker.note_memory(cuda_memory_stats(device))
                mem = f" | peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB"
                torch.cuda.reset_peak_memory_stats()
            processed = (step + 1) * tokens_per_step
            p_min = min(actual_candidate_counts)
            p_max = max(actual_candidate_counts)
            softmax_status = (
                "full" if p_min >= vocab_size else
                f"P={p_min:,}" if p_min == p_max else f"P={p_min:,}-{p_max:,}"
            )
            grad_norm_value = float(grad_norm)
            print(
                f"step {step+1:6d}/{total_steps} | {stage:18s} | "
                f"tokens {processed/1e6:7.1f}M | loss {avg_loss:.4f} | "
                f"lr {lr:.2e} | grad {grad_norm_value:.2f} | "
                f"softmax {softmax_status} | {tok_s:,.0f} tok/s{mem}"
            )
            log_metrics(
                args.out_dir, "train", step=step + 1, tokens=processed,
                stage=stage,
                loss=sanitize_metric_value(avg_loss, scaler.is_enabled()),
                averaged_steps=recent_steps, lr=lr,
                grad_norm=sanitize_metric_value(grad_norm_value, scaler.is_enabled()),
                tokens_per_second=tok_s,
                candidate_min=p_min, candidate_max=p_max,
                **{"muon_lr": optimizer.param_groups[0]["lr"],
                   **optimizer.diagnostics()},
            )
            recent_loss.zero_()
            recent_steps = 0
            window_tokens = 0
            window_start = time.perf_counter()
            prof.stop("P2/log")

        if (args.eval_interval > 0 and (step + 1) % args.eval_interval == 0) or step + 1 == total_steps:
            # PROFILE[P3/eval_total] (wall, with CUDA synced at the end): scheduled
            #   validation every 250 updates (74 times in the reference run). It is
            #   part of the primary timer and is the hook point for Track C target
            #   detection: the first val_loss <= 3.0082439556717873 stops the timer
            #   after the target checkpoint is saved (not implemented yet).
            #   Wrapped as "P3/eval" (the evaluate() call; eval_forward/eval_sync
            #   inside it are only split in a trace).
            # Avoid compiling a second train/eval graph and a partial-batch graph.
            prof.start("P3/eval")
            with fp16_accumulation_disabled():
                val_loss = evaluate(eval_model, val_loader, args.eval_sequences, device,
                                    eval_dtype)
            prof.stop("P3/eval")
            print(f"  validation L2 loss: {val_loss:.4f} | ppl {math.exp(min(val_loss, 20)):.2f}")
            log_metrics(args.out_dir, "validation", step=step + 1,
                        tokens=(step + 1) * tokens_per_step, loss=val_loss,
                        perplexity=math.exp(min(val_loss, 20)),
                        sequences=args.eval_sequences, full_vocabulary=True)
            reached = target_tracker.record_validation(
                step=step + 1,
                tokens=(step + 1) * tokens_per_step,
                val_loss=val_loss,
                perplexity=math.exp(min(val_loss, 20)),
                save_target_checkpoint=lambda p, ckpt_step=step: save_checkpoint(
                    p, raw_model, optimizer, ckpt_step,
                    all_loader_states(stage1_loader, decay_l3_loader, decay_l2_loader,
                                      val_loader, sampled_builder),
                    args, schedule, scaler,
                ),
                out_dir=args.out_dir,
                memory_stats=lambda: cuda_memory_stats(device),
            )
            if reached is not None:
                print(
                    f"  target CE reached at step {step + 1:,} | "
                    f"primary {reached['primary_wall_s']:.2f}s | "
                    f"secondary {reached['secondary_wall_s']:.2f}s | "
                    f"sha256 {reached['checkpoint_sha256'][:12]}"
                )
                log_metrics(args.out_dir, "target_reached", **reached)
                if target_tracker.should_stop():
                    prof.end_step(step + 1)
                    prof.close(stopped_early=False)
                    return

        # PROFILE[P4/ckpt_branch] (wall): one-off branch checkpoints (mix_start.pt,
        #   stage1_end.pt). They cost time in the primary timer; whether they are
        #   needed for Track C is a policy decision that must match the reference.
        #   Wrapped as "P4/ckpt_branch" (both sites). ckpt_gather/ckpt_write are not
        #   split: torch.save does the device->host copy and the write together.
        if step + 1 == mix_start_steps and mix_start_steps < stage1_steps:
            branch_path = args.out_dir / "mix_start.pt"
            prof.start("P4/ckpt_branch")
            save_checkpoint(
                branch_path, raw_model, optimizer, step,
                all_loader_states(stage1_loader, decay_l3_loader, decay_l2_loader, val_loader, sampled_builder),
                args, schedule, scaler,
            )
            prof.stop("P4/ckpt_branch")
            print(f"saved data-mixture branch checkpoint: {branch_path}")

        # Save the learning-rate cooldown point once.
        if step + 1 == stage1_steps:
            branch_path = args.out_dir / "stage1_end.pt"
            prof.start("P4/ckpt_branch")
            save_checkpoint(
                branch_path,
                raw_model,
                optimizer,
                step,
                all_loader_states(stage1_loader, decay_l3_loader, decay_l2_loader, val_loader, sampled_builder),
                args,
                schedule,
                scaler,
            )
            prof.stop("P4/ckpt_branch")
            print(f"saved common stage-1 branch checkpoint: {branch_path}")

        # PROFILE[P4/ckpt_periodic] (wall): latest.pt every 1,000 updates. This
        #   is a recurring synchronous 1.4 GB write. Wrapped as "P4/ckpt_periodic".
        if args.save_interval > 0 and (step + 1) % args.save_interval == 0:
            prof.start("P4/ckpt_periodic")
            latest = args.out_dir / "latest.pt"
            states = all_loader_states(
                stage1_loader, decay_l3_loader, decay_l2_loader, val_loader, sampled_builder
            )
            save_checkpoint(latest, raw_model, optimizer, step, states, args, schedule, scaler)
            prof.stop("P4/ckpt_periodic")

        prof.end_step(step + 1)
        # Only an update before the end of the schedule counts as stopping early;
        # reaching the last update still writes the final checkpoint.
        if args.max_steps and step + 1 - start_step >= args.max_steps and step + 1 < total_steps:
            stopped_early = True
            break
        if stops_at_lr_end(step + 1, lr_decay_end, total_steps):
            completed_steps = step + 1  # the LR reached zero: the shortened schedule ends
            break

    if stopped_early:
        # Pilot/profiling run: incomplete by design, so no final checkpoint.
        print(f"stopped early after {args.max_steps} updates (--max-steps); no final checkpoint")
        log_metrics(args.out_dir, "stopped_early", step=step + 1,
                    tokens=(step + 1) * tokens_per_step, max_steps=args.max_steps,
                    force_candidates=args.force_candidates)
        prof.close(stopped_early=True)
        target_tracker.write_not_reached(
            args.out_dir, total_tokens=(step + 1) * tokens_per_step, stopped_early=True,
            memory_stats=lambda: cuda_memory_stats(device),
        )
        fp16_accum_stack.close()
        return

    # PROFILE[P5/final_ckpt] (wall): the final checkpoint plus the "complete" event.
    #   This is the end of the reference run's full-run timer. For the baseline,
    #   the target is first met only here (step 18,310), so this is its time-to-target.
    #   Wrapped as "P5/final_ckpt" and recorded in the profile summary.
    prof.start("P5/final_ckpt")
    states = all_loader_states(stage1_loader, decay_l3_loader, decay_l2_loader, val_loader, sampled_builder)
    final_path = args.out_dir / "final_l3_mix.pt"
    save_checkpoint(final_path, raw_model, optimizer, completed_steps - 1, states, args, schedule,
                    scaler)
    prof.stop("P5/final_ckpt")
    print(f"saved {final_path}")
    log_metrics(args.out_dir, "complete", step=completed_steps,
                tokens=completed_steps * tokens_per_step, checkpoint=str(final_path))
    prof.close(stopped_early=False)
    target_tracker.write_not_reached(
        args.out_dir, total_tokens=completed_steps * tokens_per_step, stopped_early=False,
        memory_stats=lambda: cuda_memory_stats(device),
    )
    fp16_accum_stack.close()


if __name__ == "__main__":
    main()
