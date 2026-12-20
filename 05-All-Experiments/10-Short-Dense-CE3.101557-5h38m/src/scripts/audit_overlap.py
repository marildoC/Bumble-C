"""One-time CPU screen of frozen train streams against held-out token documents."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from track_c import MANIFEST, STREAMS, write_json
from validation_reference import sha256_file


def documents(path, bos):
    tokens = np.memmap(path, dtype=np.uint16, mode="r")
    start = None
    for off in range(0, len(tokens), 1 << 20):
        for boundary in np.flatnonzero(tokens[off:off+(1 << 20)] == bos) + off:
            if start is not None and boundary > start:
                yield tokens[start:boundary]
            start = boundary + 1
    if start is not None and start < len(tokens):
        yield tokens[start:]


def shingles(doc):
    # All consecutive 8-token strings as stable uint64 polynomial hashes.
    n = len(doc)-7
    h = np.zeros(n, dtype=np.uint64)
    for i in range(8):
        h *= np.uint64(1000003)
        h += doc[i:i+n]
    # Mix to prevent prefixes with small token ids dominating bottom-k selection.
    h ^= h >> 30
    h *= np.uint64(0xbf58476d1ce4e5b9)
    h ^= h >> 27
    return np.unique(h)


def audit(data, heldout=()):
    manifest = json.loads((data/MANIFEST).read_text())
    for name in (*STREAMS, "val_l2.bin", "metadata.json", "tokenizer.json"):
        if sha256_file(data/name) != manifest[name]:
            raise ValueError(f"Corpus changed: {name}")
    bos = json.loads((data/"metadata.json").read_text())["bos_token_id"]
    exact, anchors, refs = defaultdict(list), defaultdict(list), {}
    examples, counts = [], Counter()
    coverage = {}
    def index(label, docs):
        total = 0
        for total, doc in enumerate(docs, 1):
            key = (label, total)
            exact[hashlib.sha256(doc).digest()].append(key)
            if len(doc) >= 32:
                hashes = shingles(doc)
                refs[key] = hashes
                for h in hashes[:8]:
                    anchors[int(h)].append(key)
        coverage[label] = total
    index("val_l2.bin", documents(data/"val_l2.bin", bos))
    for path in heldout:
        # Optional BOS-delimited held-out or pinned benchmark examples under the same tokenizer.
        index(f"{path.name}@{sha256_file(path)}", documents(path, bos))
    for name in STREAMS:
        for i, doc in enumerate(documents(data/name, bos), 1):
            counts[f"{name}:documents"] += 1
            hits = exact.get(hashlib.sha256(doc).digest(), [])
            kind = "exact"
            if not hits and len(doc) >= 32:
                kind = "near"
                hashes = shingles(doc)
                candidates = {key for h in hashes[:8] for key in anchors.get(int(h), ())}
                hits = []
                for key in sorted(candidates):
                    ref = refs[key]
                    if min(len(ref), len(hashes)) < .8 * max(len(ref), len(hashes)):
                        continue
                    shared = np.intersect1d(ref, hashes, assume_unique=True).size
                    if shared >= .8 * (len(ref)+len(hashes)-shared):
                        hits.append(key)
            if hits:
                counts[f"{name}:{kind}_documents"] += 1
                if len(examples) < 100:
                    examples.append(dict(stream=name, document=i, kind=kind, heldout=hits[:3]))
    return dict(corpus_manifest_sha256=sha256_file(data/MANIFEST), heldout_documents=coverage,
                counts=dict(counts), first_matches=examples, method="Exact token document SHA256; for >=32 tokens, "
                "8-token shingles, bottom-8 candidate selection, verified set Jaccard >=0.8. "
                "Heuristic near-duplicate screen; partial documents, excerpts and paraphrases may be missed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--heldout-bin", type=Path, action="append", default=[])
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    output = args.out or args.data/"overlap_audit.json"
    write_json(output, audit(args.data, args.heldout_bin))
    print(output)
