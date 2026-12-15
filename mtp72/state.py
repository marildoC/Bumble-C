"""Corpus identity, recovery and atomic checkpoint publication."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import uuid

import torch

from .recipe import BASE, MODEL, PARENTS, RECIPE, ROOT, SRC, TOKENS, Plan
import track_c
from validation_reference import sha256_file


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_hashes():
    files = [*SRC.glob("*.py"), SRC / "scripts/track_c_launch.py",
             *Path(__file__).parent.glob("*.py"), MODEL / "configs/training.json"]
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(files)}


def verify_data(data):
    import train
    from scripts.track_c_launch import check_manifest

    hashes = check_manifest(data)
    expected = read(ROOT / "resources/track_c_manifest.json")
    # metadata.json embeds the absolute tokenizer path. Compare actual token streams.
    for name in (*track_c.STREAMS, "tokenizer.json", "val_l2.bin"):
        if hashes[name] != expected[name]:
            raise ValueError(f"{name} differs from the original corpus")
    meta = train.load_metadata(data)
    train.validate_prepared_data(data, meta)
    reference = read(ROOT / "resources/corpus.json")
    for field in ("curriculum", "datasets", "files", "stage1_tokens", "decay_tokens",
                  "mix_start_tokens", "bos_token_id"):
        if meta[field] != reference[field]:
            raise ValueError(f"Different prepared corpus field: {field}")
    return hashes


def verified_load(stream):
    # Called only after checking the digest on this same open file.
    stream.seek(0)
    return torch.load(stream, map_location="cpu", weights_only=False)


def historical_parent(path, plan):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest not in PARENTS:
            raise ValueError("Use the original 4250, 6000 or 9250 parent. The finished release is not a parent.")
        update = PARENTS[digest]
        plan.validate_parent(update)
        state = verified_load(stream)
    if state["step"] + 1 != update or state["schedule"]["data_fingerprint"] != BASE["data_fingerprint"]:
        raise ValueError("Parent schedule mismatch")
    return state, {"sha256": digest, "update": update}


def validate_state(state):
    done = state["step"] + 1
    counters = state["track_c"]
    loaders = state["loader_states"]
    if (state["model_config"] != RECIPE["model"] or counters["tokens"] != done * TOKENS
            or state["schedule"]["tokens_per_step"] != TOKENS
            or state["optimizer"].get("muon_version") != 2 or state["scaler"]["scale"] != 65536
            or not {"stage1", "decay_l3", "decay_l2", "val", "sampled_softmax"} <= loaders.keys()
            or not {"torch_rng", "numpy_rng", "python_rng", "cuda_rng"} <= state.keys()
            or len(state["cuda_rng"]) != 1):
        raise ValueError("Incomplete or incompatible Accelerated MTP training state")
    if loaders["stage1"]["pos"] != min(done, BASE["mix_start_steps"]) * TOKENS:
        raise ValueError("Stage-one loader position does not match the update")
    mixed = sum(item["pos"] for item in loaders["decay_l3"]["loaders"].values())
    if mixed != max(0, done - BASE["mix_start_steps"]) * TOKENS:
        raise ValueError("Mixture loader positions do not match the update")


def resume(out, hashes):
    config = read(out / "run.json")
    plan = Plan(**config["plan"])
    if config["sources"] != source_hashes() or config["corpus"] != hashes:
        raise ValueError("Resume requires the same source and prepared data")
    index = read(out / "checkpoints.json")
    latest = index["latest"]
    if latest["update"] >= plan.updates:
        raise ValueError("This run is complete. Use a new run directory for another schedule.")
    with (out / latest["file"]).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != latest["sha256"]:
            raise ValueError("Latest checkpoint SHA-256 mismatch")
        state = verified_load(stream)
    if (state["step"] + 1 != latest["update"] or state["schedule"] != plan.schedule()
            or state["track_c"]["run_id"] != config["run_id"] or state["args"]["seed"] != plan.seed):
        raise ValueError("Checkpoint does not belong to this run and schedule")
    return config, state, index


def publish(out, index, roles, done, loss, save):
    """Commit all checkpoint roles with one index rename. Retain the previous state on failure."""
    name = f"update-{done}-{uuid.uuid4().hex}.pt"
    path = out / name
    with tempfile.TemporaryDirectory(dir=out) as directory:
        staged = Path(directory) / "state.pt"
        save(staged)
        with staged.open("rb") as stream:
            os.fsync(stream.fileno())
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        os.replace(staged, path)
    record = dict(file=name, sha256=digest, update=done, ce=loss)
    updated = dict(index, latest=record)
    updated.update({role: record for role in roles})
    manifest = out / "checkpoints.json"
    track_c.write_json(manifest, updated)
    if os.name == "posix":
        with manifest.open("rb") as committed:
            os.fsync(committed.fileno())
        descriptor = os.open(out, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    # Only rotate files this driver created in this run. Multiple roles may share a file.
    kept = {item["file"] for item in updated.values()}
    for old in {item["file"] for item in index.values()} - kept:
        if Path(old).name == old and old.startswith("update-") and old.endswith(".pt"):
            (out / old).unlink(missing_ok=True)
    return updated
