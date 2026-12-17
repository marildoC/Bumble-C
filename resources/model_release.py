"""Download a pinned model, check its digest, or run portable greedy decoding."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = "marildoC/Bumble-C"
MODEL_FOLDERS = {
    "baseline": "01-Baseline-MiniPLE",
    "accelerated": "02-Accelerated-MTP",
    "original": "03-Original-MTP",
    "fast16": "04-Fast16",
    "reference-accelerated": "05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m",
    "reference-original": "05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m",
    "reference-baseline": "05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m",
}


def index_models(entries):
    """Resolve CLI names by folder, independent of manifest order."""
    by_folder = {spec["folder"]: spec for spec in entries}
    if len(entries) != len(MODEL_FOLDERS) or by_folder.keys() != set(MODEL_FOLDERS.values()):
        raise ValueError("Expected exactly one release manifest for each model folder")
    return {key: by_folder[folder] for key, folder in MODEL_FOLDERS.items()}


def verify(path, spec):
    if not path.is_file() or path.stat().st_size != spec.get("size", spec.get("bytes")):
        raise ValueError(f"Missing file or unexpected size: {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path}")


def fetch(spec, target):
    if target.exists():
        verify(target, spec)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        subprocess.run(["gh", "release", "download", spec["tag"], "--repo", REPO,
                        "--pattern", spec["asset"], "--dir", tmp], check=True)
        candidate = Path(tmp) / spec["asset"]
        verify(candidate, spec)
        candidate.rename(target)


def generate(spec, path, prompt, count):
    import torch

    sys.path.insert(0, str(ROOT / spec["folder"] / "src"))
    from model import MiniPLE, MiniPLEConfig
    from tokenizer_utils import load_fixed_nanochat_tokenizer

    reference = HERE / "validation"
    verify(reference / "tokenizer.json", json.loads(
        (reference / "manifest.json").read_text())["tokenizer.json"])
    tokenizer, _ = load_fixed_nanochat_tokenizer(reference)
    # Full training states include Python objects. Verify before unpickling.
    verify(path, spec)
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if state["step"] + 1 != spec["step"]:
        raise ValueError("Unexpected update count")
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    cfg.attn_backend = "sdpa"
    cfg.loss_backend = "chunked"
    cfg.gradient_checkpointing = False
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True, assign=True)
    del state
    model.float().eval()
    bos = tokenizer.token_to_id("<|bos|>")
    ids = [bos, *tokenizer.encode(prompt, add_special_tokens=False).ids]
    if count < 1 or len(ids) + count - 1 > cfg.max_seq_len:
        raise ValueError("Choose at least one new token and stay within the context window")
    with torch.inference_mode():
        for _ in range(count):
            logits = model(torch.tensor([ids]), return_logits=True)["logits"][0, -1]
            if logits.numel() != 32768 or not torch.isfinite(logits).all():
                raise RuntimeError("Unexpected logits")
            token = int(logits.argmax())
            if token == bos:
                break
            ids.append(token)
    print(tokenizer.decode(ids[1:], skip_special_tokens=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "verify", "generate"))
    parser.add_argument("model", choices=MODEL_FOLDERS)
    parser.add_argument("--checkpoint", type=Path, help="Override the local checkpoint path")
    parser.add_argument("--prompt", default="The history of science")
    parser.add_argument("--tokens", type=int, default=16)
    args = parser.parse_args()
    entries = json.loads((HERE / "models.json").read_text(encoding="utf-8"))
    spec = index_models(entries)[args.model]
    target = args.checkpoint or ROOT / spec["folder"] / "checkpoints" / spec["asset"]
    if args.action == "generate":
        generate(spec, target, args.prompt, args.tokens)
    else:
        if args.action == "fetch":
            if not target.exists() and not shutil.which("gh"):
                parser.error("Install GitHub CLI and sign in, or download from Releases manually")
            fetch(spec, target)
        else:
            verify(target, spec)
        print(f"Verified {target.name}  {spec['sha256']}")


if __name__ == "__main__":
    main()
