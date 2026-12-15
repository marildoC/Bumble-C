"""Verify the publication using only the Python standard library. No training or network."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import re

if __package__:
    from .model_release import index_models
else:
    from model_release import index_models

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TASKS = (("hellaswag", "HellaSwag", "acc_norm", 10042),
         ("piqa", "PIQA", "acc", 1838),
         ("arc_easy", "ARC-Easy", "acc", 2376),
         ("arc_challenge", "ARC-Challenge", "acc_norm", 1172))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(value, context):
    if not value:
        raise ValueError(f"Unexpected data in {context}")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_run(row):
    folder = ROOT / row["folder"]
    results = folder / "results"
    summary = read(results / "summary.json")
    require(all(("" if summary[k] is None else str(summary[k])) == v for k, v in row.items()), folder)
    with (results / "validation.csv").open(encoding="utf-8") as f:
        curve = list(csv.DictReader(f))
    for a, b in zip(curve, curve[1:]):
        require(int(a["update"]) < int(b["update"]) and
                float(a["elapsed_seconds"]) < float(b["elapsed_seconds"]), folder)
    last = curve[-1]
    require(math.isclose(math.exp(summary["ce"]), summary["perplexity"], rel_tol=1e-6), folder)
    require(int(last["update"]) == summary["updates"] and float(last["ce"]) == summary["ce"]
            and int(last["processed_tokens"]) == summary["processed_tokens"], folder)
    stages = read(folder / "configs/lineage.json")
    start = 0
    for stage in stages:
        require(stage["from_update"] == start, folder)
        start = stage["through_update"]
        require((folder / stage["source"] / "train.py").exists(), folder)
    require(start == summary["updates"], folder)
    require(abs(sum(s["seconds"] for s in stages) - summary["seconds"]) < .005, folder)
    if all(summary[column] is None for _, column, _, _ in TASKS):
        # Not yet scored. The table must leave every benchmark column empty.
        require(not (results / "benchmarks.json").exists(), folder)
        return None, len(curve), 0
    scores = read(results / "benchmarks.json")
    require(scores["zero_shot"] and scores["limit"] is None and scores["truncated_requests"] == 0
            and scores["step"] == summary["updates"]
            and scores["checkpoint_sha256"] == summary["checkpoint_sha256"], folder)
    for task, column, metric, n in TASKS:
        score = scores["results"][task]
        require(score["sample_len"] == n and
                math.isclose(score[metric + ",none"] * 100, summary[column]), folder)
    return scores["dataset_revisions"], len(curve), len(TASKS)


def main():
    for name, spec in read(HERE / "validation/manifest.json").items():
        require(digest(HERE / "validation" / name) == spec["sha256"], name)
    manifests = list(ROOT.glob("0[1-4]-*/configs/source.json"))
    manifests += list((ROOT / "05-All-Experiments").glob("*/configs/source.json"))
    manifests += list((HERE / "prefixes").glob("*/configs/source.json"))
    require(len(manifests) == 17, "source snapshots")
    for path in manifests:
        for name, expected in read(path)["published_files"].items():
            file = path.parent.parent / "src" / name
            require(digest(file) == expected, file)
            if file.suffix == ".py":
                ast.parse(file.read_text(encoding="utf-8"), str(file))
    with (ROOT / "05-All-Experiments/results.csv").open(encoding="utf-8") as f:
        runs = list(csv.DictReader(f))
    require(len({r["folder"] for r in runs}) == len(runs) == 14, "experiment count")
    revisions, counts, scored = zip(*(verify_run(row) for row in runs))
    revisions = [rev for rev in revisions if rev is not None]
    require(all(rev == revisions[0] for rev in revisions), "benchmark revisions")
    models = index_models(read(HERE / "models.json"))
    for spec in models.values():
        folder = ROOT / spec["folder"]
        require(spec == read(folder / "checkpoints/manifest.json"), folder)
        require(spec["sha256"] == read(folder / "results/summary.json")["checkpoint_sha256"], folder)
    for doc in ROOT.rglob("README.md"):
        if any(part in (".venv", "data", "runs", ".git") for part in doc.relative_to(ROOT).parts):
            continue
        for ref in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            if not ref.startswith(("https://", "#")):
                require((doc.parent / ref.split("#")[0]).exists(), f"{doc} → {ref}")
    print(f"Verified {len(manifests)} source snapshots, {len(runs)} runs, "
          f"{sum(counts)} validation points, {sum(scored)} scores, {len(models)} manifests "
          "and documentation links.")


if __name__ == "__main__":
    main()
