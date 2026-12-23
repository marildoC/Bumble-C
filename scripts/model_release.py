"""Download a pinned model, check its digest, or run portable greedy decoding."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REFERENCE = ROOT / "reference"
REPO = "marildoC/Bumble-C"
CHUNK_BYTES = 1024 * 1024
PROGRESS_STEP_BYTES = 64 * 1024 * 1024
MODEL_FOLDERS = {
    "fast16": "04-Fast16",
    "reference-accelerated": "03-Accelerated-MTP",
    "reference-original": "02-Original-MTP",
    "reference-baseline": "01-Baseline-MiniPLE",
}


def index_models(entries):
    """Resolve CLI names by folder, independent of manifest order."""
    by_folder = {spec["folder"]: spec for spec in entries}
    if len(entries) != len(MODEL_FOLDERS) or by_folder.keys() != set(MODEL_FOLDERS.values()):
        raise ValueError("Expected exactly one release manifest for each model folder")
    return {key: by_folder[folder] for key, folder in MODEL_FOLDERS.items()}


def release_url(spec):
    tag = quote(spec["tag"], safe="")
    asset = quote(spec["asset"], safe="")
    return f"https://github.com/{REPO}/releases/download/{tag}/{asset}"


def expected_size(spec):
    return spec.get("size", spec.get("bytes"))


def verify(path, spec):
    if not path.is_file() or path.stat().st_size != expected_size(spec):
        raise ValueError(f"Missing file or unexpected size: {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path}")


def fetch(spec, target, url=None):
    if target.exists():
        verify(target, spec)
        return
    expected = expected_size(spec)
    download_url = url or release_url(spec)
    target.parent.mkdir(parents=True, exist_ok=True)
    request = Request(download_url, headers={"User-Agent": "bumble-c-model-release"})
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        candidate = Path(tmp) / spec["asset"]
        digest = hashlib.sha256()
        total = 0
        next_report = PROGRESS_STEP_BYTES
        print(f"Downloading {spec['asset']} ({expected / 1e9:.2f} GB)...", flush=True)
        with urlopen(request, timeout=60) as response, candidate.open("wb") as stream:
            while chunk := response.read(CHUNK_BYTES):
                total += len(chunk)
                if total > expected:
                    raise ValueError(f"Download exceeds expected size: {candidate}")
                stream.write(chunk)
                digest.update(chunk)
                if total >= next_report and expected:
                    print(f"  {total / expected:.0%}", flush=True)
                    next_report += PROGRESS_STEP_BYTES
        if total != expected:
            raise ValueError(f"Unexpected download size for {candidate}: expected {expected}, got {total}")
        if digest.hexdigest() != spec["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {candidate}")
        candidate.replace(target)


def generate(spec, path, prompt, count):
    import torch

    sys.path.insert(0, str(ROOT / spec["folder"] / "src"))
    from model import MiniPLE, MiniPLEConfig
    from tokenizer_utils import load_fixed_nanochat_tokenizer

    reference = REFERENCE / "validation"
    verify(reference / "tokenizer.json", json.loads(
        (reference / "manifest.json").read_text(encoding="utf-8"))["tokenizer.json"])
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
    entries = json.loads((REFERENCE / "manifests" / "models.json").read_text(encoding="utf-8"))
    spec = index_models(entries)[args.model]
    target = args.checkpoint or ROOT / spec["folder"] / "checkpoints" / spec["asset"]
    try:
        if args.action == "generate":
            generate(spec, target, args.prompt, args.tokens)
        else:
            if args.action == "fetch":
                fetch(spec, target)
            else:
                verify(target, spec)
            print(f"Verified {target.name}  {spec['sha256']}")
    except HTTPError as exc:
        parser.exit(1, f"Download failed (HTTP {exc.code}): {release_url(spec)}\n"
                       "Check release access or download the checkpoint manually from GitHub Releases.\n")
    except URLError as exc:
        parser.exit(1, f"Download failed ({exc.reason}): {release_url(spec)}\n")
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
