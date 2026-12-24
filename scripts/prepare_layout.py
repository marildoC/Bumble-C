"""Prepare the relative paths expected by one archived training snapshot."""

from pathlib import Path
import argparse
import hashlib
import json
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REFERENCE = ROOT / "reference"
MANIFESTS = REFERENCE / "manifests"


def install(source, dest):
    if dest.exists():
        if dest.read_bytes() != source.read_bytes():
            raise ValueError(f"Refusing to overwrite {dest}")
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Model or prefix directory with src/ and configs/")
    parser.add_argument("--receipts", type=Path, help="New run directory for archived measurement inputs")
    args = parser.parse_args()
    src = args.folder / "src"
    if not (src / "train.py").exists():
        parser.error("Choose a model directory with a training implementation")
    ref = REFERENCE / "validation"
    for name, spec in json.loads((ref / "manifest.json").read_text(encoding="utf-8")).items():
        if hashlib.sha256((ref / name).read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError(f"Corrupt reference file {name}")
    for name in ("manifest.json", "val_l2.bin", "metadata.json", "tokenizer.json"):
        install(ref / name, src / "baselines" / "validation" / name)
    # A snapshot built on a different upstream release records its own metadata in configs/upstream/.
    upstream = args.folder / "configs" / "upstream"
    distribution = upstream / "distribution.json"
    manifest = upstream / "manifest.json"
    install(distribution if distribution.is_file() else MANIFESTS / "distribution.json", src / "distribution.json")
    install(manifest if manifest.is_file() else MANIFESTS / "upstream-manifest.json",
            src / "baselines" / "manifest.json")
    if (upstream / "3b").is_dir():
        for record in sorted((upstream / "3b").iterdir()):
            install(record, src / "baselines" / "3b" / record.name)
    if args.receipts:
        if (args.receipts / "run_id").exists():
            parser.error("Choose a new run directory")
        for name in ("preflight.json", "gate-reference.json"):
            p = args.folder / "configs" / name
            if not p.is_file():
                parser.error(f"No archived {name} for this run")
            install(p, args.receipts / name)
    print(f"Prepared {src}. No training launched.")


if __name__ == "__main__":
    main()
