"""Rebuild the exact src/ of an exploratory run or prefix from its changes.patch (standard library only).

The result is a new directory with ``src/`` (the patched baseline, checked against every
SHA-256 digest in ``configs/source.json``) and a copy of ``configs/``, so that it can be
passed to ``scripts/prepare_layout.py`` like a reference-run folder.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

if __package__:
    from .verify import BASE_SRC, apply_unified_patch, read, verify_tree
else:
    from verify import BASE_SRC, apply_unified_patch, read, verify_tree


def reconstruct(folder: Path, dest: Path) -> int:
    configs = folder / "configs"
    patch = configs / "changes.patch"
    source_manifest = configs / "source.json"
    if not patch.is_file() or not source_manifest.is_file():
        raise ValueError(f"{folder} has no configs/changes.patch and configs/source.json")
    if dest.exists():
        raise ValueError(f"Refusing to write into existing {dest}")
    if dest.resolve().is_relative_to(configs.resolve()):
        raise ValueError(f"Refusing to write inside {configs}")
    published = read(source_manifest)["published_files"]
    dest.mkdir(parents=True)
    try:
        apply_unified_patch(BASE_SRC, patch, dest / "src")
        verify_tree(dest / "src", published, folder)
        shutil.copytree(configs, dest / "configs")
    except BaseException:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    return len(published)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="experiments/<run> or experiments/prefixes/<name>")
    parser.add_argument("dest", type=Path, help="New output directory (must not exist)")
    args = parser.parse_args()
    try:
        count = reconstruct(args.folder, args.dest)
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Verified {count} reconstructed files in {args.dest / 'src'}")


if __name__ == "__main__":
    sys.exit(main())
