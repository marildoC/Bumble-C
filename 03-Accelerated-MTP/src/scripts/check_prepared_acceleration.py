"""Reproduce the receipt and exercise launcher arguments and restart locks. No training entry point."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import track_c as tc
import train
from future_run import FutureRun
from scripts.prepare_acceleration import analyze, prepare
from scripts.run_future_supervision import GPU, gpu_idle
from scripts.track_c_launch import check_manifest, checkpoint_capacity
from validation_reference import sha256_file


def capture_cli(plan, root, resume, branch=None):
    # Only the shell is present in this sandbox. Stub out *both* the Python
    # interpreter and nvidia-smi, and point all paths at disposable files.
    out = root / "prepared"
    env = dict(PATH=f"{root}:/usr/bin:/bin", PYTHON=str(root/"capture"), GPU_ID="0",
               DATA_DIR=str(root), OUT_DIR=str(out))
    command = list(plan["command"])
    if command[:2] != ["bash", "scripts/train.sh"]:
        raise ValueError("Unexpected entry point")
    if resume:
        (out/"run_id").write_text("test-only")
        (out/"latest.pt").touch()
        command.extend(["--resume", str(out/"latest.pt")])
    subprocess.run(command, env=env, cwd=root, check=True, stdout=subprocess.DEVNULL)
    captured = (out/"argv").read_bytes().decode().rstrip("\0").split("\0")
    prefix = ["scripts/track_c_launch.py", "launch", str(root), "--out", str(out),
              "--", env["PYTHON"], "-u", "train.py"]
    if captured[:len(prefix)] != prefix:
        raise ValueError("Unexpected launcher arguments")
    with patch.object(sys, "argv", captured[len(prefix)-1:]):
        args = train.parse_args()
    if (args.out_dir != out or args.data_dir != root or args.branch_from != branch or
            args.resume != (out/"latest.pt" if resume else None) or
            not (args.track_c and args.compile and args.normuon and args.range_scaled_mlp
                 and args.future_supervision == "candidate" and args.full_softmax_at_decay
                 and args.sampled_softmax == "pr360" and args.attn == "flash" and args.dtype == "bf16"
                 and args.loss_backend == "liger" and args.compile_mode == "max-autotune-no-cudagraphs")):
        raise ValueError("Unexpected training recipe")
    return args


def rehearse(out, project, report):
    plan = json.loads((out/"experiment.json").read_text())
    data = project / "data/ultrafineweb_3b"
    meta = train.load_metadata(data)
    train.validate_prepared_data(data, meta)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        copy = prepare(report, project, root/"prepared", plan["horizon"])
        expected = json.loads((copy/"experiment.json").read_text())
        expected["environment"]["OUT_DIR"] = str(out)
        if expected != plan or any((copy/f).read_bytes() != (out/f).read_bytes()
                                   for f in ("gate-reference.json", "preflight.json")):
            raise ValueError("Release, receipt or plan differs from verified configuration")
        for f in ("metadata.json", "baselines/validation/val_l2.bin", "baselines/validation/tokenizer.json"):
            (root/f).parent.mkdir(exist_ok=True, parents=True)
            (root/f).touch()
        (root/"scripts").mkdir()
        shutil.copyfile(ROOT/"scripts/train.sh", root/"scripts/train.sh")
        (root/"capture").write_text('#!/bin/bash\nif [[ "$2" == launch ]]; then printf "%s\\0" "$@" > "$OUT_DIR/argv"; fi\n')
        (root/"nvidia-smi").write_text('#!/bin/bash\nif [[ "$3" == --query-gpu=uuid ]]; then echo test-only; fi\n')
        for f in ("capture", "nvidia-smi"):
            (root/f).chmod(0o700)
        sources = {f: sha256_file(ROOT/f) for f in tc.training_sources(True, True)}
        for segment in ("first", "resume"):
            args = capture_cli(plan, root, segment == "resume")
            (copy/"segments"/segment).mkdir(parents=True)
            meter = SimpleNamespace(out=copy, segment=segment, sources=sources)
            study = FutureRun(args, meter, data, meta)
            study.journal.close()
            if segment == "first":
                study.record_clip(3000, 3.)
                study.gate_warnings = 1
                study.window_first = 3.396
                saved = study.state()
            else:
                study.restore(saved)
                if study.state() != saved:
                    raise ValueError("Gate history lost across recovery")
        with patch.object(args, "muon_lr", 2*args.muon_lr):
            try:
                invalid = FutureRun(args, meter, data, meta)
            except ValueError as exc:
                if "measured optimizer" not in str(exc):
                    raise
            else:
                invalid.journal.close()
                raise ValueError("Changed learning rate accepted")
        try:
            prepare(report, project, copy, plan["horizon"])
        except FileExistsError:
            pass
        else:
            raise ValueError("Failed to refuse occupied output")
    return plan


def check(args):
    out = args.out.resolve()
    files = {"gate-reference.json", "preflight.json", "experiment.json"}
    if {p.name for p in out.iterdir()} != files:
        raise ValueError("Only check a fresh prepared directory")
    report = analyze(args.reference, args.candidate, args.precision)
    plan = rehearse(out, args.project.resolve(), report)
    check_manifest(Path(plan["environment"]["DATA_DIR"]))
    gpu_idle()
    card = subprocess.check_output(["nvidia-smi", "-i", GPU, "--query-gpu=name,uuid,power.limit,driver_version",
                                    "--format=csv,noheader"], text=True).strip()
    if card != report["setup"]["gpu"] or torch.__version__ != report["setup"]["torch"]:
        raise RuntimeError("Measured hardware or library changed")
    required = checkpoint_capacity(out)
    print(json.dumps(dict(prepared=True, revision=plan["candidate_revision"], gpu=card,
                          profile=plan["acceleration"]["execution"], horizon=plan["horizon"],
                          storage_required=required, storage_free=shutil.disk_usage(out).free,
                          checked=["corpus", "sources", "receipt", "fresh CLI", "resume CLI", "gate state",
                                   "no overwrite", "recipe lock", "idle GPU"], training_updates=0)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "candidate", "precision", "project", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    check(parser.parse_args())
