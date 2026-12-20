"""Capture hardware, driver, package, and Track C env metadata for result.json."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

SELECTED_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "TORCHINDUCTOR_COMPILE_THREADS",
    "TORCHINDUCTOR_CACHE_DIR",
    "TRITON_CACHE_DIR",
    "MINIPLE_SOURCE_COMMIT",
    "MINIPLE_SOURCE_DIRTY",
    "DTYPE",
    "FP16_ACCUM",
    "LIGER_FP16_MODE",
    "EVAL_DTYPE",
    "MLP_BACKEND",
    "SPLIT_COMPILE",
    "LIGER_CHUNK_MEM_CONST",
    "ATTN_SINK_ROWSUM",
    "NORM_BACKEND",
    "MUON_LR",
    "ADAMW_LR",
    "LR_DECAY_START_STEP",
    "LR_DECAY_END_STEP",
    "COMPILED_EVAL",
    "TARGET_VAL_LOSS",
    "STOP_ON_TARGET",
)

GPU_SNAPSHOT_FIELDS = (
    "name,uuid,driver_version,power.limit,power.default_limit,"
    "clocks.max.sm,clocks.max.mem,temperature.gpu,memory.total"
)


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_package_versions() -> dict[str, str | None]:
    """Return versions of Python, torch, CUDA, and key training packages."""
    cuda_ver = None
    try:
        import torch

        cuda_ver = getattr(torch.version, "cuda", None)
    except (ImportError, AttributeError):
        cuda_ver = None
    return {
        "python": platform.python_version(),
        "torch": _pkg_version("torch"),
        "cuda": cuda_ver,
        "flash_attn": _pkg_version("flash-attn"),
        "liger_kernel": _pkg_version("liger-kernel"),
        "triton": _pkg_version("triton"),
        "datasets": _pkg_version("datasets"),
        "numpy": _pkg_version("numpy"),
    }


def _read_ram_gib() -> float | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    for line in meminfo.read_text(errors="replace").splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return round(int(parts[1]) / (1024.0 * 1024.0), 2)
    return None


def collect_host_info(path: Path) -> dict:
    """Return OS, CPU count, RAM GiB, and disk total/free GiB at ``path``."""
    usage = shutil.disk_usage(path)
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "ram_gib": _read_ram_gib(),
        "disk_total_gib": round(usage.total / (2**30), 2),
        "disk_free_gib": round(usage.free / (2**30), 2),
    }


def parse_gpu_snapshot(line: str) -> dict:
    """Parse one CSV line from ``nvidia-smi --query-gpu=... --format=csv,noheader``."""
    fields = [f.strip() for f in line.strip().split(",")]
    if len(fields) != 9:
        raise ValueError(f"Expected 9 GPU snapshot fields, got {len(fields)}: {line!r}")
    return {
        "name": fields[0],
        "uuid": fields[1],
        "driver_version": fields[2],
        "power_limit": fields[3],
        "power_default_limit": fields[4],
        "clocks_max_sm": fields[5],
        "clocks_max_mem": fields[6],
        "temperature_gpu": fields[7],
        "memory_total": fields[8],
    }


def collect_selected_env(environ: Mapping[str, str]) -> dict[str, str]:
    """Return only whitelisted Track C/runtime environment variables (no secrets)."""
    return {k: environ[k] for k in SELECTED_ENV_KEYS if k in environ}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--arm", default="unknown")
    parser.add_argument("--gpu-id", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu_info: dict | None = None
    if shutil.which("nvidia-smi"):
        q_csv = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                str(args.gpu_id),
                f"--query-gpu={GPU_SNAPSHOT_FIELDS}",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if q_csv.returncode == 0 and q_csv.stdout.strip():
            gpu_info = parse_gpu_snapshot(q_csv.stdout.splitlines()[0])

        q_full = subprocess.run(
            ["nvidia-smi", "-q", "-i", str(args.gpu_id)],
            capture_output=True,
            text=True,
            check=False,
        )
        if q_full.returncode == 0 and q_full.stdout:
            (out_dir / "nvidia_smi_before.txt").write_text(q_full.stdout)

    freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        capture_output=True,
        text=True,
        check=False,
    )
    if freeze.returncode == 0 and freeze.stdout:
        (out_dir / "packages.txt").write_text(freeze.stdout)

    snapshot = {
        "arm": args.arm,
        "gpu": gpu_info,
        "packages": collect_package_versions(),
        "host": collect_host_info(out_dir),
        "env": collect_selected_env(os.environ),
    }
    (out_dir / "environment.json").write_text(json.dumps(snapshot, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
