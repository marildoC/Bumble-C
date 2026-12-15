"""Build each arm's training source: the published snapshot plus its matched-schedule patch.

The published snapshot is checked against its ``configs/source.json`` digests before
the patch is applied, so the suite never trains a modified snapshot by accident.
The frozen validation references are installed with ``resources/prepare_layout.py``.

Usage:

  python development/matched-schedule/scripts/materialize.py --suite-dir DIR --out OUT [--arms A ...]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from common import ROOT, SUITE, load_arms, sha256_file, write_json

SKIP = {".venv", "__pycache__", "baselines", "distribution.json"}


def check_snapshot(folder: Path) -> str:
    """Raise unless every published file matches its recorded digest; return the revision."""
    manifest = json.loads((folder / "configs" / "source.json").read_text())
    for name, expected in manifest["published_files"].items():
        if sha256_file(folder / "src" / name) != expected:
            raise ValueError(f"{folder.name}/src/{name} differs from its published digest")
    return manifest["revision"]


def patched_files(patch: Path) -> list[str]:
    """Paths a ``diff -ruN orig/<arm> work/<arm>`` patch changes, relative to the source root."""
    return [line[4:].split("\t")[0].split("/", 2)[2] for line in patch.read_text().splitlines()
            if line.startswith("+++ ")]


def materialize(arm: str, spec: dict, suite_dir: Path) -> dict:
    snapshot = ROOT / spec["snapshot"]
    revision = check_snapshot(snapshot)
    dest = suite_dir / "sources" / arm
    src = dest / "src"
    if dest.exists():
        raise FileExistsError(f"{dest} exists; use a fresh suite directory")
    shutil.copytree(snapshot / "src", src, ignore=lambda d, names: [n for n in names if n in SKIP])
    patch = SUITE / spec["patch"]
    # Inside a repository, git apply resolves paths from the repository root and silently
    # skips files outside the current directory. Stop repository discovery at dest.
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(dest.resolve()))
    subprocess.run(["git", "apply", "-p2", "--check", str(patch)], cwd=src, check=True, env=env)
    subprocess.run(["git", "apply", "-p2", str(patch)], cwd=src, check=True, env=env)
    for name in patched_files(patch):
        if sha256_file(src / name) == sha256_file(snapshot / "src" / name):
            raise RuntimeError(f"{arm}: patch left {name} unchanged")
    subprocess.run([sys.executable, str(ROOT / "resources" / "prepare_layout.py"), str(dest)], check=True)
    files = {str(p.relative_to(src)): sha256_file(p) for p in sorted(src.rglob("*"))
             if p.is_file() and not ({"baselines", "__pycache__"} & set(p.relative_to(src).parts))
             and p.name != "distribution.json"}
    record = {"arm": arm, "snapshot": spec["snapshot"], "snapshot_revision": revision,
              "patch": spec["patch"], "patch_sha256": sha256_file(patch), "files": files}
    write_json(dest / "materialized.json", record)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+")
    args = parser.parse_args(argv)
    arms = load_arms()["arms"]
    selected = args.arms or list(arms)
    unknown = set(selected) - set(arms)
    if unknown:
        parser.error(f"unknown arms {sorted(unknown)}")
    records = {arm: materialize(arm, arms[arm], args.suite_dir) for arm in selected}
    write_json(args.out / "materialized.json", records)
    for arm, record in records.items():
        print(f"{arm}: {record['snapshot']} at {record['snapshot_revision'][:10]} + {record['patch']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
