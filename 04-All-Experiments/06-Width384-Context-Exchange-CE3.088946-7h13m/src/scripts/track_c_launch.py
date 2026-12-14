"""Freeze/check prepared bytes, then supervise a single instrumented training process."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_progress import read_progress
from track_c import MANIFEST, STREAMS, EXCHANGE_TRAIN_SECONDS, WIDTH_TRAIN_SECONDS, prior_training_seconds, finish_interrupted_append, write_json
from validation_reference import sha256_file, verify_tokenizer_reference, verify_validation_reference


def corpus(data):
    meta = json.loads((data / "metadata.json").read_text())
    verify_tokenizer_reference(data / "tokenizer.json")
    verify_validation_reference(data / "val_l2.bin", meta["files"]["val_l2.bin"])
    for name in (*STREAMS, "val_l2.bin"):
        count = meta["files"][name]
        if meta.get("progressive_preparation"):
            state = read_progress(data / name)
            if (state["error"] or not state["complete"] or state["tokens"] != count
                    or state["target_tokens"] != count):
                raise ValueError(f"Data preparation has not completed for {name}")
        if (data / name).stat().st_size != count * 2:
            raise ValueError(f"Incomplete training stream {name}")
    return {name: sha256_file(data / name) for name in
            (*STREAMS, "metadata.json", "tokenizer.json", "val_l2.bin")}


def check_manifest(data, freeze=False):
    path = data / MANIFEST
    hashes = corpus(data)
    if freeze and not path.exists():
        # Never replace a manifest produced by another preparation process.
        with tempfile.NamedTemporaryFile(mode="w", dir=data, delete=False) as temp:
            json.dump(hashes, temp, indent=2)
        try:
            os.link(temp.name, path)
        finally:
            os.unlink(temp.name)
    if json.loads(path.read_text()) != hashes:
        raise ValueError("Frozen training corpus content mismatch")
    return hashes


def query(*command):
    return subprocess.check_output(command, cwd=ROOT, text=True).strip()


def failed_first_step(out, data, command):
    """Authorize a cold seed reset only for a documented first-step Muon compile failure."""
    from track_c import events
    rows = events(out)
    attempts = [json.loads(line)["segment"] for line in (out/"attempts.jsonl").read_text().splitlines()]
    if len(attempts) != 1 or [r["event"] for r in rows] != ["start", "training_start"]:
        raise ValueError("First-step retry requires exactly one pre-update failed segment")
    directory = out/"segments"/attempts[0]
    env = json.loads((directory/"environment.json").read_text())
    exit_record = json.loads((directory/"exit.json").read_text())
    trace = (out/"train.log").read_text()
    if (exit_record["returncode"] == 0 or any(out.glob("*.pt")) or
            env["command"] != [arg for arg in command if arg != "--retry-first-muon-step"] or
            env["run_id"] != (out/"run_id").read_text().strip() or
            any(r["segment"] != attempts[0] or r["step"] != 0 for r in rows) or
            env["corpus"] != json.loads((data/MANIFEST).read_text()) or
            "scaler.step(optimizer)" not in trace or "function: 'update_bucket'" not in trace or
            "torch._dynamo.exc.FailOnRecompileLimitHit:" not in trace):
        raise ValueError("Cannot establish exact first-step exposure from immutable run evidence")
    tokens = rows[0]["schedule"]["tokens_per_step"]
    return dict(segment=attempts[0], tokens=tokens, seconds=exit_record["seconds"],
                reason="first Muon step failed after accumulated backward",
                train_log_sha256=sha256_file(out/"train.log"))


def launch(out, data, command):
    retry = failed_first_step(out, data, command) if "--retry-first-muon-step" in command else None
    segment = uuid.uuid4().hex
    directory = out / "segments" / segment
    directory.mkdir(parents=True)
    finish_interrupted_append(out / "metrics.jsonl", directory / "interrupted_metrics_tail.bin")
    identity = out / "run_id"
    if not identity.exists():
        with identity.open("x") as f:
            f.write(uuid.uuid4().hex + "\n")
    # Keep snapshots portable. Record only relevant environment fields.
    source = sorted([*ROOT.glob("*.py"), *(ROOT / "scripts").glob("*.py"),
                     *(ROOT / "scripts").glob("*.sh"), *ROOT.glob("requirements*.txt")])
    with tarfile.open(directory / "source.tar.gz", "w:gz") as archive:
        for file in source:
            archive.add(file, arcname=file.relative_to(ROOT))
    source_hashes = {str(f.relative_to(ROOT)): sha256_file(f) for f in source}
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    fields = "name,uuid,memory.total,driver_version,power.limit,clocks.max.sm,clocks.max.memory,temperature.gpu,pstate,clocks.current.sm,clocks.current.memory"
    hardware = dict(zip(fields.split(","), query("nvidia-smi", "-i", gpu,
                        "--query-gpu=" + fields, "--format=csv,noheader,nounits").split(", ")))
    packages = sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions())
    facts = dict(run_id=identity.read_text().strip(), segment=segment, command=command,
                 revision=query("git", "rev-parse", "HEAD"), source_sha256=source_hashes,
                 gpu=hardware, packages=packages, platform=platform.platform(), cpu=next((line.partition(":")[2].strip() for line in
                 Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")), platform.processor()),
                 python=sys.version, cpu_threads=os.cpu_count(),
                 ram_bytes=os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
                 storage_total_bytes=shutil.disk_usage(out).total,
                 storage_free_bytes=shutil.disk_usage(out).free,
                 threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "TORCHINDUCTOR_COMPILE_THREADS")},
                 compile_cache_policy="fresh local Inductor/Triton/CUDA caches per process; remote disabled",
                 corpus=json.loads((data / MANIFEST).read_text()), data_metadata=json.loads((data / "metadata.json").read_text()))
    (directory / "source.patch").write_bytes(subprocess.check_output(
        ["git", "diff", "--binary", "HEAD", "--", "*.py", "*.sh", "requirements*.txt"], cwd=ROOT))
    audit = data / "overlap_audit.json"
    if audit.exists():
        facts["overlap_audit"] = json.loads(audit.read_text())
        if facts["overlap_audit"]["corpus_manifest_sha256"] != sha256_file(data / MANIFEST):
            raise ValueError("The overlap audit belongs to a different corpus")
    facts["runtime_flags"] = {key: os.environ.get(key) for key in (
        "CUDA_MODULE_LOADING", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF",
        "NVIDIA_TF32_OVERRIDE", "TORCH_COMPILE_DISABLE", "CUDA_LAUNCH_BLOCKING",
        "CUBLAS_WORKSPACE_CONFIG", "MKL_NUM_THREADS", "MAX_JOBS")}
    proposal = out / "experiment.json"
    if proposal.exists():
        facts["proposal_at_launch"] = json.loads(proposal.read_text())
    facts["storage_filesystem"] = query("stat", "-f", "-c", "%T", out)
    if retry:
        facts["failed_first_step"] = retry
    remaining = None
    if "--width384-ngram" in command:
        prior = prior_training_seconds(out)
        limit = EXCHANGE_TRAIN_SECONDS if "--context-exchange" in command else WIDTH_TRAIN_SECONDS
        remaining = limit - prior
        if remaining <= 120:
            raise ValueError("Insufficient cumulative training budget")
        facts["prior_training_seconds"] = prior
    write_json(directory / "environment.json", facts)
    with (out / "attempts.jsonl").open("a") as attempts:
        attempts.write(json.dumps(dict(segment=segment, time_unix=time.time())) + "\n")
    with tempfile.TemporaryDirectory(prefix="miniple-compile-") as cache:
        env = dict(os.environ, MINIPLE_SEGMENT=segment, TORCHINDUCTOR_CACHE_DIR=cache+"/inductor",
                   TRITON_CACHE_DIR=cache+"/triton", CUDA_CACHE_PATH=cache+"/cuda",
                   TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE="0", TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE="0")
        start_wall = time.time()
        start = time.monotonic_ns()
        env["MINIPLE_LAUNCH_NS"] = str(start)
        rc = 1
        try:
            rc = subprocess.call(command, env=env, timeout=remaining)
        finally:
            end = time.monotonic_ns()
            write_json(directory / "exit.json", dict(start_unix=start_wall, end_unix=time.time(),
                       launch_monotonic_ns=start, seconds=(end-start)/1e9, returncode=rc))
    return rc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "verify", "launch"])
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path)
    # The trainer command follows a literal --.
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    if args.action == "launch":
        sys.exit(launch(args.out, args.data, argv[split+1:]))
    check_manifest(args.data, args.action == "freeze")
    print("Verified prepared corpus", args.data / MANIFEST)
