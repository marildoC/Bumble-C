"""Verify the publication using only the Python standard library. No training or network."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

if __package__:
    from .model_release import index_models
else:
    from model_release import index_models

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REFERENCE = ROOT / "reference"
MANIFESTS = REFERENCE / "manifests"
PREFIXES = ROOT / "experiments" / "prefixes"
BASE_SRC = ROOT / "01-Baseline-MiniPLE" / "src"
HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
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


def copy_published(src_dir: Path, dest: Path) -> None:
    """Copy only the files listed in the snapshot's configs/source.json.

    Local products such as __pycache__/, .venv/, data/ or the files staged by
    prepare_layout.py are not part of the published tree and must not leak into
    a reconstruction.
    """
    published = read(src_dir.parent / "configs" / "source.json")["published_files"]
    for rel in published:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_dir / rel, target)


def apply_unified_patch(base_src: Path, patch_path: Path, dest: Path) -> None:
    """Apply a standard unified diff (a/<rel> -> b/<rel>) onto a copy of base_src using stdlib only."""
    copy_published(base_src, dest)
    lines = patch_path.read_text(encoding="utf-8").splitlines(keepends=True)
    i, n = 0, len(lines)
    while i < n:
        if not lines[i].startswith("--- "):
            i += 1
            continue
        old_raw = lines[i][4:].split("\t", 1)[0].strip()
        i += 1
        require(i < n and lines[i].startswith("+++ "), f"{patch_path}: missing +++ header")
        new_raw = lines[i][4:].split("\t", 1)[0].strip()
        i += 1
        old_rel = None if old_raw == "/dev/null" else old_raw.removeprefix("a/")
        new_rel = None if new_raw == "/dev/null" else new_raw.removeprefix("b/")
        if old_rel is None:
            orig: list[str] = []
        else:
            src_file = dest / old_rel
            require(src_file.is_file(), f"{patch_path}: missing base file {old_rel}")
            orig = src_file.read_text(encoding="utf-8").splitlines(keepends=True)

        out: list[str] = []
        pos = 0
        while i < n and lines[i].startswith("@@ "):
            m = HUNK_RE.match(lines[i])
            require(m is not None, f"{patch_path}: bad hunk header {lines[i]!r}")
            old_start = int(m.group(1))
            old_count = int(m.group(2)) if m.group(2) is not None else 1
            target_idx = 0 if old_count == 0 else old_start - 1
            require(pos <= target_idx <= len(orig), f"{patch_path}: hunk out of bounds for {old_rel or new_rel}")
            out.extend(orig[pos:target_idx])
            pos = target_idx
            i += 1
            last_op = ""
            while i < n and not lines[i].startswith(("@@ ", "diff --git ", "--- ")):
                line = lines[i]
                next_no_nl = i + 1 < n and lines[i + 1].startswith("\\ No newline at end of file")
                if line.startswith("\\ No newline at end of file"):
                    if last_op == "+" and out and out[-1].endswith("\n"):
                        out[-1] = out[-1][:-1]
                elif line.startswith(" "):
                    expected_line = line[1:-1] if next_no_nl and line.endswith("\n") else line[1:]
                    require(pos < len(orig) and orig[pos] == expected_line,
                            f"{patch_path}: context mismatch in {old_rel or new_rel}")
                    out.append(orig[pos])
                    pos += 1
                    last_op = " "
                elif line.startswith("-"):
                    expected_line = line[1:-1] if next_no_nl and line.endswith("\n") else line[1:]
                    require(pos < len(orig) and orig[pos] == expected_line,
                            f"{patch_path}: delete mismatch in {old_rel or new_rel}")
                    pos += 1
                    last_op = "-"
                elif line.startswith("+"):
                    out.append(line[1:])
                    last_op = "+"
                else:
                    raise ValueError(f"{patch_path}: unexpected patch line {line!r}")
                i += 1
        out.extend(orig[pos:])

        if new_rel is None:
            (dest / old_rel).unlink()
        else:
            target_file = dest / new_rel
            target_file.parent.mkdir(parents=True, exist_ok=True)
            target_file.write_text("".join(out), encoding="utf-8")


def verify_tree(src_dir: Path, published_files: dict[str, str], label: Path) -> None:
    actual = {str(p.relative_to(src_dir)) for p in src_dir.rglob("*") if p.is_file()}
    require(actual == set(published_files), f"{label}: file list mismatch")
    for name, expected in published_files.items():
        file = src_dir / name
        require(digest(file) == expected, file)
        if file.suffix == ".py":
            ast.parse(file.read_text(encoding="utf-8"), str(file))


def heading_anchors(text):
    """GitHub-style anchors of the Markdown headings in text (code blocks already removed)."""
    anchors, seen = set(), {}
    for heading in re.findall(r"^#{1,6}\s+(.*?)\s*$", text, flags=re.M):
        slug = re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")
        count = seen.get(slug, 0)
        anchors.add(slug if count == 0 else f"{slug}-{count}")
        seen[slug] = count + 1
    return anchors


def verify_run(row, verified_patched: set[Path]):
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
        stage_src = (folder / stage["source"]).resolve()
        if stage_src.name == "src" and stage_src.parent in verified_patched:
            require((stage_src.parent / "configs/changes.patch").is_file(), folder)
        else:
            require((stage_src / "train.py").exists(), folder)
    require(start == summary["updates"], folder)
    require(abs(sum(s["seconds"] for s in stages) - summary["seconds"]) < .005, folder)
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
    for name, spec in read(REFERENCE / "validation/manifest.json").items():
        require(digest(REFERENCE / "validation" / name) == spec["sha256"], name)
    full_manifests = sorted(ROOT.glob("0[1-4]-*/configs/source.json"))
    patched_manifests = sorted((ROOT / "experiments").glob("*/configs/source.json"))
    patched_manifests += sorted(PREFIXES.glob("*/configs/source.json"))
    require(len(full_manifests) == 4 and len(patched_manifests) == 16, "source snapshots")

    for path in full_manifests:
        # configs/constraints.txt must pin exactly the recorded environment (flash_attn is installed by URL).
        recorded = read(path.parent / "execution.json")["packages"]
        expected = sorted((p for p in recorded if p.split("==")[0].lower().replace("-", "_") != "flash_attn"),
                          key=str.lower)
        pins = [line for line in (path.parent / "constraints.txt").read_text(encoding="utf-8").splitlines()
                if line and not line.startswith("#")]
        require(pins == expected, path.parent / "constraints.txt")
        src_dir = path.parent.parent / "src"
        for name, expected in read(path)["published_files"].items():
            file = src_dir / name
            require(digest(file) == expected, file)
            if file.suffix == ".py":
                ast.parse(file.read_text(encoding="utf-8"), str(file))

    verified_patched: set[Path] = set()
    for path in patched_manifests:
        folder = path.parent.parent
        patch_path = path.parent / "changes.patch"
        require(not (folder / "src").exists(), f"Unexpected src/ directory in {folder}")
        require(patch_path.is_file(), f"Missing {patch_path}")
        published = read(path)["published_files"]
        with tempfile.TemporaryDirectory() as tmp:
            reconstructed = Path(tmp) / "src"
            apply_unified_patch(BASE_SRC, patch_path, reconstructed)
            verify_tree(reconstructed, published, folder)
            require((reconstructed / "train.py").is_file(), f"{folder}: reconstructed train.py missing")
        verified_patched.add(folder.resolve())

    with (ROOT / "experiments/results.csv").open(encoding="utf-8") as f:
        runs = list(csv.DictReader(f))
    require(len({r["folder"] for r in runs}) == len(runs) == 17, "experiment count")
    revisions, counts, scored = zip(*(verify_run(row, verified_patched) for row in runs))
    require(all(rev == revisions[0] for rev in revisions), "benchmark revisions")
    models = index_models(read(MANIFESTS / "models.json"))
    for spec in models.values():
        folder = ROOT / spec["folder"]
        require(spec == read(folder / "checkpoints/manifest.json"), folder)
        require(spec["sha256"] == read(folder / "results/summary.json")["checkpoint_sha256"], folder)
    md_files = [
        doc for doc in sorted(ROOT.rglob("*.md"))
        if not any(part in (".venv", "data", "runs", ".git") for part in doc.relative_to(ROOT).parts)
    ]
    readme_links = set()
    texts = {doc.resolve(): re.sub(r"```.*?```", "", doc.read_text(encoding="utf-8"), flags=re.S)
             for doc in md_files}
    anchors = {doc: heading_anchors(text) for doc, text in texts.items()}
    for doc in md_files:
        for ref in re.findall(r"\]\(([^)]+)\)", texts[doc.resolve()]):
            if ref.startswith(("http://", "https://", "mailto:")):
                continue
            path, _, fragment = ref.partition("#")
            target = (doc.parent / path).resolve() if path else doc.resolve()
            require(target.exists(), f"{doc} → {ref}")
            if fragment and target in anchors:
                require(fragment in anchors[target], f"{doc} → {ref} (missing heading anchor)")
            if path and doc == ROOT / "README.md":
                readme_links.add(target)
    for doc in md_files:
        if doc != ROOT / "README.md":
            require(doc.resolve() in readme_links, f"README.md missing link to {doc.relative_to(ROOT)}")
    print(f"Verified {len(full_manifests)} full + {len(patched_manifests)} patched source snapshots, "
          f"{len(runs)} runs, {sum(counts)} validation points, {sum(scored)} scores, "
          f"{len(models)} manifests and {len(md_files)} documentation files.")


if __name__ == "__main__":
    main()
