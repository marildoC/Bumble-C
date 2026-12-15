"""Track C timers, target-CE crossing detection, and immediate target checkpointing."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Callable
from pathlib import Path

import torch

TRACK_C_TARGET_CE = 3.0082439556717873


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA256 hex digest of ``path``."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def cuda_memory_stats(device: torch.device) -> dict[str, float]:
    """Return peak allocated and reserved CUDA memory in GiB, or {} off CUDA."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return {}
    return {
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
    }


def _write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


class TargetTracker:
    """Track primary/secondary monotonic timers and first scheduled target crossing."""

    def __init__(
        self,
        target_val_loss: float | None,
        *,
        stop_on_target: bool = False,
        launch_t: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        sync: Callable[[], None] = lambda: None,
    ) -> None:
        if target_val_loss is not None:
            target = float(target_val_loss)
            if not math.isfinite(target) or target <= 0.0:
                raise ValueError("--target-val-loss must be finite and positive")
            target_val_loss = target
        elif stop_on_target:
            raise ValueError("--stop-on-target requires --target-val-loss")
        self.target_val_loss = target_val_loss
        self.stop_on_target = bool(stop_on_target)
        self.clock = clock
        self.sync = sync
        self.launch_t = float(clock() if launch_t is None else launch_t)
        self.secondary_start_t: float | None = None
        self.previous_eval: dict | None = None
        self.best_eval: dict | None = None
        self.reached: dict | None = None
        self.peak_memory_stats: dict[str, float] = {}

    def mark_training_start(self) -> None:
        """Start the secondary timer immediately before the first update."""
        self.secondary_start_t = float(self.clock())

    def note_memory(self, stats: dict[str, float] | None) -> None:
        """Keep the run-wide maximum of each memory counter across periodic resets."""
        if not stats:
            return
        for key, value in stats.items():
            val = float(value)
            prev = self.peak_memory_stats.get(key)
            if prev is None or val > prev:
                self.peak_memory_stats[key] = val

    def peak_memory(self, current: dict[str, float] | None = None) -> dict[str, float]:
        """Fold ``current`` into the run-wide maxima and return a copy."""
        self.note_memory(current)
        return dict(self.peak_memory_stats)

    def record_validation(
        self,
        *,
        step: int,
        tokens: int,
        val_loss: float,
        perplexity: float,
        save_target_checkpoint: Callable[[Path], None],
        out_dir: Path,
        memory_stats: Callable[[], dict] | None = None,
    ) -> dict | None:
        """Record a scheduled validation; save checkpoint and stop timers on first crossing."""
        current = {
            "step": int(step),
            "tokens": int(tokens),
            "loss": float(val_loss),
            "perplexity": float(perplexity),
        }
        if self.best_eval is None or val_loss < self.best_eval["loss"]:
            self.best_eval = current
        if (
            self.target_val_loss is not None
            and self.reached is None
            and val_loss <= self.target_val_loss
        ):
            ckpt_path = Path(out_dir) / "target_reached.pt"
            save_target_checkpoint(ckpt_path)
            self.sync()
            stop_t = float(self.clock())
            primary_s = stop_t - self.launch_t
            secondary_s = (
                None
                if self.secondary_start_t is None
                else stop_t - self.secondary_start_t
            )
            record = {
                "target_val_loss": self.target_val_loss,
                "reached": True,
                "qualifying_eval": current,
                "preceding_eval": self.previous_eval,
                "primary_wall_s": primary_s,
                "secondary_wall_s": secondary_s,
                "checkpoint": str(ckpt_path),
                "checkpoint_sha256": sha256_file(ckpt_path),
                "memory": self.peak_memory(
                    memory_stats() if memory_stats is not None else None
                ),
            }
            _write_json(Path(out_dir) / "target_result.json", record)
            self.reached = record
            self.previous_eval = current
            return record
        self.previous_eval = current
        return None

    def should_stop(self) -> bool:
        return bool(self.stop_on_target and self.reached is not None)

    def write_not_reached(
        self,
        out_dir: Path,
        *,
        total_tokens: int,
        stopped_early: bool,
        memory_stats: Callable[[], dict] | None = None,
    ) -> dict | None:
        """Write target_result.json if a target was set and never crossed."""
        if self.target_val_loss is None or self.reached is not None:
            return self.reached
        self.sync()
        stop_t = float(self.clock())
        record = {
            "target_val_loss": self.target_val_loss,
            "reached": False,
            "best_eval": self.best_eval,
            "last_eval": self.previous_eval,
            "total_tokens": int(total_tokens),
            "stopped_early": bool(stopped_early),
            "primary_wall_s": stop_t - self.launch_t,
            "secondary_wall_s": (
                None
                if self.secondary_start_t is None
                else stop_t - self.secondary_start_t
            ),
            "memory": self.peak_memory(
                memory_stats() if memory_stats is not None else None
            ),
        }
        _write_json(Path(out_dir) / "target_result.json", record)
        return record
