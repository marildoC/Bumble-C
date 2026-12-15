"""Accelerated MTP 72% on a single GPU. No training occurs in plan or check."""
import time

START = time.monotonic()

import argparse
from dataclasses import asdict
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import uuid

from .recipe import SRC, Plan, settings

# All the archived modules use sibling imports such as "from model import MiniPLE".
sys.path.insert(0, str(SRC))


def arguments():
    parser = argparse.ArgumentParser(prog="python -m mtp72", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name, description in (
        ("plan", "show schedule and token count only"),
        ("check", "verify the prepared corpus and construct the model without training"),
        ("train", "start a new run in a new directory"),
        ("resume", "recover the last committed checkpoint of this driver"),
    ):
        command = commands.add_parser(name, help=description)
        if name != "resume":
            command.add_argument("--updates", type=int, default=Plan.updates, help="total updates including parent")
            command.add_argument("--cooldown", type=int, default=Plan.cooldown, help="last N updates")
            command.add_argument("--seed", type=int, default=Plan.seed)
        if name != "plan":
            command.add_argument("--data", type=Path, default=Path("data/ultrafineweb_3b"))
        if name in ("check", "train"):
            command.add_argument("--parent", type=Path, help="verified original 4250, 6000 or 9250 checkpoint")
        if name in ("train", "resume"):
            command.add_argument("--out", type=Path, required=True, help="run directory")
        if name == "check":
            command.add_argument("--cuda", action="store_true", help="check the CUDA installation on the selected GPU")
    locate = commands.add_parser("checkpoint", help="verify and print the path of a saved state")
    locate.add_argument("--out", type=Path, required=True)
    locate.add_argument("--role", choices=["best", "latest", "final", "target", "before_cooldown"],
                        default="best")
    return parser.parse_args()


def execute(cli):
    import torch
    import track_c
    from . import state
    from .engine import Engine, require_cuda

    checking = cli.action == "check"
    device = torch.device("cpu" if checking and not cli.cuda else "cuda")
    if device.type == "cuda":
        require_cuda()
    data = cli.data.resolve()
    out = None if checking else cli.out.resolve()
    hashes = state.verify_data(data)
    if cli.action == "resume":
        config, checkpoint, index = state.resume(out, hashes)
        plan = Plan(**config["plan"])
    else:
        plan = Plan(cli.updates, cli.cooldown, cli.seed)
        checkpoint, parent = state.historical_parent(cli.parent, plan) if cli.parent else (None, None)
        config = dict(run_id=uuid.uuid4().hex, plan=asdict(plan), parent=parent, corpus=hashes,
                      sources=state.source_hashes())
        index = {}

    args = settings(plan, data, out)
    engine = Engine(args, device, checkpoint)
    previous = checkpoint["track_c"]["future_supervision"] if checkpoint else {}
    del checkpoint
    if checking:
        print(json.dumps(dict(device=str(device), parameters=engine.raw.num_parameters(),
                              restored_update=engine.done, **plan.describe()), indent=2))
        print("Check passed. No training updates executed.")
        return

    from .run import run

    if cli.action == "train":
        config.update(arguments=vars(args), schedule=plan.schedule(), python=sys.version,
                      packages={p.metadata["Name"]: p.version for p in importlib.metadata.distributions()})
        track_c.write_json(out / "run.json", config)
    run(engine, plan, config, index, out, START, previous)


def main():
    cli = arguments()
    if cli.action == "checkpoint":
        from validation_reference import sha256_file

        index = json.loads((cli.out / "checkpoints.json").read_text())
        if cli.role not in index:
            raise SystemExit(f"No saved checkpoint for {cli.role} in {cli.out}")
        path = cli.out / index[cli.role]["file"]
        if sha256_file(path) != index[cli.role]["sha256"]:
            raise SystemExit(f"Checkpoint SHA-256 mismatch: {path}")
        print(path)
        return
    if cli.action != "resume":
        try:
            plan = Plan(cli.updates, cli.cooldown, cli.seed)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        if cli.action == "plan":
            print(json.dumps(plan.describe(), indent=2))
            return
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
    os.environ.setdefault("TRITON_STORE_BINARY_ONLY", "1")
    if cli.action == "check":
        execute(cli)
        return

    if sys.platform != "linux":
        raise RuntimeError("Training requires Linux and one CUDA GPU")
    import fcntl

    # New runs never write into an existing directory. Resume uses a full run, not a loose file.
    if cli.action == "train":
        cli.out.mkdir(parents=True, exist_ok=False)
    elif not (cli.out / "checkpoints.json").is_file():
        raise ValueError("No committed checkpoint index in this run directory")
    with (cli.out / ".lock").open("a") as lock, tempfile.TemporaryDirectory() as cache:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if shutil.disk_usage(cli.out).free < (8 if cli.action == "train" else 2) * 1024**3:
            raise OSError("Insufficient free space for the retained states and checkpoint staging")
        for variable in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH"):
            os.environ[variable] = str(Path(cache) / variable)
        os.environ["TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE"] = "0"
        os.environ["TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE"] = "0"
        execute(cli)


if __name__ == "__main__":
    main()
