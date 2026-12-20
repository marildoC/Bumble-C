"""Prepare the 3B Ultra-FineWeb corpus, verify SHA256s, and validate for training."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_sha256_file(path: Path) -> dict[str, str]:
    """Parse a ``sha256sum`` manifest into ``{filename: expected_hex}``."""
    expected: dict[str, str] = {}
    for line_no, raw in enumerate(path.read_text().splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"Malformed SHA256 line {line_no} in {path}: {raw!r}")
        digest, name = parts[0].lower(), parts[-1]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(
                f"Invalid SHA256 digest on line {line_no} in {path}: {digest!r}"
            )
        expected[name] = digest
    if not expected:
        raise ValueError(f"No SHA256 entries found in {path}")
    return expected


def sha256_file(path: Path) -> str:
    """Compute SHA256 hex digest of ``path`` using 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_data_hashes(data_dir: Path, expected: Mapping[str, str]) -> dict[str, dict]:
    """Verify every expected file exists in ``data_dir`` and matches its SHA256."""
    results: dict[str, dict] = {}
    problems: list[str] = []
    for name, expected_hash in expected.items():
        target = data_dir / name
        if not target.is_file():
            problems.append(f"missing: {target}")
            continue
        actual = sha256_file(target)
        size_bytes = target.stat().st_size
        results[name] = {
            "expected": expected_hash,
            "actual": actual,
            "size_bytes": size_bytes,
            "match": actual == expected_hash,
        }
        if actual != expected_hash:
            problems.append(
                f"mismatch for {name}: expected {expected_hash}, got {actual}"
            )
    if problems:
        raise ValueError("Data SHA256 verification failed: " + "; ".join(problems))
    return results


def build_prepare_command(
    python_bin: str, data_dir: Path, repo_root: Path = ROOT
) -> list[str]:
    """Build the exact 3B ``prepare_data.py`` command matching ``scripts/train.sh``."""
    return [
        python_bin,
        "-u",
        str(repo_root / "prepare_data.py"),
        "--out-dir",
        str(data_dir),
        "--stage1-tokens",
        "2100000000",
        "--decay-tokens",
        "900000000",
        "--mix-start-tokens",
        "1500000000",
        "--val-tokens",
        "5000000",
        "--validation-reference",
        str(repo_root / "baselines" / "validation" / "val_l2.bin"),
        "--tokenizer-json",
        str(repo_root / "baselines" / "validation" / "tokenizer.json"),
    ]


def build_validate_command(
    python_bin: str, data_dir: Path, repo_root: Path = ROOT
) -> list[str]:
    """Build ``train.py --validate-data-only`` command for ``data_dir``."""
    return [
        python_bin,
        "-u",
        str(repo_root / "train.py"),
        "--data-dir",
        str(data_dir),
        "--validate-data-only",
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ultrafineweb_3b"))
    parser.add_argument(
        "--sha256-file", type=Path, default=Path("baselines/3b/data.sha256")
    )
    parser.add_argument("--clean-hf-cache", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data_dir = args.data_dir if args.data_dir.is_absolute() else ROOT / args.data_dir
    sha_path = (
        args.sha256_file if args.sha256_file.is_absolute() else ROOT / args.sha256_file
    )

    t_total_start = time.monotonic()
    prepared_fresh = False
    t_prep_start = time.monotonic()
    if not (data_dir / "metadata.json").is_file():
        if data_dir.exists():
            shutil.rmtree(data_dir)
        prep_cmd = build_prepare_command(sys.executable, data_dir, ROOT)
        print("+", " ".join(prep_cmd), flush=True)
        subprocess.run(prep_cmd, cwd=ROOT, check=True)
        prepared_fresh = True
    else:
        print(
            f"Found existing prepared corpus metadata at {data_dir / 'metadata.json'}"
        )
    prepare_seconds = time.monotonic() - t_prep_start

    t_verify_start = time.monotonic()
    expected_hashes = parse_sha256_file(sha_path)
    hash_results = verify_data_hashes(data_dir, expected_hashes)
    print(
        f"PASS: verified {len(hash_results)}/{len(expected_hashes)} SHA256s in {data_dir}"
    )

    val_cmd = build_validate_command(sys.executable, data_dir, ROOT)
    val_env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    print("+", " ".join(val_cmd), flush=True)
    subprocess.run(val_cmd, cwd=ROOT, env=val_env, check=True)
    verify_seconds = time.monotonic() - t_verify_start

    cleaned_hf_cache = False
    if args.clean_hf_cache:
        hf_cache = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
        if hf_cache.exists():
            shutil.rmtree(hf_cache, ignore_errors=True)
            cleaned_hf_cache = True
            print(f"Cleaned HuggingFace cache: {hf_cache}", flush=True)

    total_seconds = time.monotonic() - t_total_start
    summary = {
        "data_dir": str(data_dir),
        "sha256_file": str(sha_path),
        "prepared_fresh": prepared_fresh,
        "cleaned_hf_cache": cleaned_hf_cache,
        "prepare_seconds": round(prepare_seconds, 3),
        "verify_seconds": round(verify_seconds, 3),
        "total_seconds": round(total_seconds, 3),
        "files": hash_results,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
