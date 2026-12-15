"""Prepare the 3B corpus once, check it against the Bumble-C runs and freeze it for Track C launches.

All three snapshots ship the same ``prepare_data.py``. The four training streams, the
tokenizer and the validation file must match ``resources/track_c_manifest.json``, the
digests of the corpus behind every published Bumble-C run. Preparation is excluded from
training time and recorded separately.

Usage:

  python development/matched-schedule/scripts/prepare_data.py --suite-dir DIR --data-dir data/ultrafineweb_3b --out OUT
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from common import ROOT, load_arms, sha256_file, write_json

CHECKED = ("stage1_l2.bin", "decay_l2.bin", "decay_l3_qa.bin", "decay_l3_style.bin",
           "tokenizer.json", "val_l2.bin")
PREPARE_ARGS = ["--stage1-tokens", "2100000000", "--decay-tokens", "900000000",
                "--mix-start-tokens", "1500000000", "--val-tokens", "5000000",
                "--validation-reference", "baselines/validation/val_l2.bin",
                "--tokenizer-json", "baselines/validation/tokenizer.json"]


def any_source(suite_dir: Path) -> Path:
    for arm in load_arms()["arms"]:
        src = suite_dir / "sources" / arm / "src"
        if (src / "prepare_data.py").is_file():
            return src
    raise FileNotFoundError("Materialize at least one arm first")


def compare(data: Path, expected: dict) -> dict:
    result = {}
    for name in CHECKED:
        actual = sha256_file(data / name)
        result[name] = {"expected": expected[name], "actual": actual, "match": actual == expected[name]}
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clean-hf-cache", action="store_true")
    args = parser.parse_args(argv)
    data = (ROOT / args.data_dir).resolve() if not args.data_dir.is_absolute() else args.data_dir
    src = any_source(args.suite_dir)
    record = {"data_dir": str(args.data_dir), "source": str(src.relative_to(args.suite_dir))}
    start = time.monotonic()
    if (data / "metadata.json").is_file():
        record["prepared_fresh"] = False
    else:
        subprocess.run([sys.executable, "-u", "prepare_data.py", "--out-dir", str(data), *PREPARE_ARGS],
                       cwd=src, check=True)
        record["prepared_fresh"] = True
    record["prepare_seconds"] = time.monotonic() - start
    start = time.monotonic()
    expected = json.loads((ROOT / "resources" / "track_c_manifest.json").read_text())
    record["files"] = compare(data, expected)
    record["metadata_sha256"] = sha256_file(data / "metadata.json")
    record["metadata_matches_published_runs"] = record["metadata_sha256"] == expected["metadata.json"]
    subprocess.run([sys.executable, "-u", "train.py", "--data-dir", str(data), "--validate-data-only"],
                   cwd=src, check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    subprocess.run([sys.executable, "scripts/track_c_launch.py", "freeze", str(data)], cwd=src, check=True)
    record["frozen_manifest_sha256"] = sha256_file(data / "track_c_manifest.json")
    record["verify_seconds"] = time.monotonic() - start
    if args.clean_hf_cache:
        cache = Path.home() / ".cache" / "huggingface"
        shutil.rmtree(cache, ignore_errors=True)
        record["cleaned_hf_cache"] = str(cache)
    write_json(args.out / "data.json", record)
    bad = [name for name, item in record["files"].items() if not item["match"]]
    print(json.dumps(record, indent=2))
    if bad:
        print(f"PROBLEM: {bad} differ from the corpus of the published runs", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
