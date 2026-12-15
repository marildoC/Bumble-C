"""Run Track C profiling on Modal: development GPU only, never a Track C timing.

Modal has no RTX 3090. The A10 (default) is the closest match: Ampere sm_86
(same chip family), 24 GB, BF16 and FlashAttention-2, same shared-memory limit.
It has lower power and memory bandwidth, so time shares are indicative only and
must be confirmed on a 3090.

Run from the repository root after filling in .env (see .env.example):

  python scripts/modal_profile.py check
  python scripts/modal_profile.py smoke-data --name smoke_ref
  python scripts/modal_profile.py prepare-data
  python scripts/modal_profile.py profile --name a10_sync_p10240
  python scripts/modal_profile.py download --name a10_sync_p10240
  python scripts/modal_profile.py suite experiments/suites/<plan>.json

profile.sh settings come from .env; process environment variables override
them, e.g. ``FORCE_CANDIDATES=0 python scripts/modal_profile.py profile ...``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal_config as config
import run_suite

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = config.load_settings(ROOT / ".env", os.environ)
# Credentials go to the local Modal client only (read from the environment);
# they are never added to the image, the container or any run record.
for _key in config.SECRET_KEYS:
    if SETTINGS.get(_key) and _key not in os.environ:
        os.environ[_key] = SETTINGS[_key]

import modal


def git_source_files(root: Path) -> set[str] | None:
    """Tracked plus new non-ignored files, as git sees them (None without git)."""
    try:
        listing = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    # Deleted-but-tracked files are listed by --cached; keep only existing ones.
    return {f for f in listing.splitlines() if (root / f).is_file()}


REMOTE_ROOT = "/root/miniple"
DATA_MOUNT = "/vol/data"
RUNS_MOUNT = "/vol/runs"

image = (
    modal.Image.debian_slim(python_version=config.PYTHON_VERSION)
    # Triton compiles small C launchers at run time; git for revision records.
    .apt_install("gcc", "g++", "git")
    .pip_install(f"torch=={config.TORCH_VERSION}", index_url=config.TORCH_INDEX_URL)
    .pip_install(*config.REQUIREMENTS, *config.BUILD_PACKAGES)
    .pip_install(f"liger-kernel=={config.LIGER_VERSION}", extra_options="--no-deps")
    .pip_install(config.FLASH_ATTN_WHEEL, extra_options="--no-deps")
    .env(
        {
            "PYTHONPATH": f"{REMOTE_ROOT}:{REMOTE_ROOT}/scripts",
            # Only the stable MODAL_* names the container needs at import time;
            # profiling settings are function arguments, so changing them never
            # touches the image.
            config.SETTINGS_ENV: json.dumps(config.container_settings(SETTINGS)),
        }
    )
    .add_local_dir(
        ROOT,
        REMOTE_ROOT,
        ignore=config.make_upload_filter(
            git_source_files(ROOT) if modal.is_local() else None
        ),
    )
)
app = modal.App(SETTINGS["MODAL_APP_NAME"], image=image)
data_volume = modal.Volume.from_name(
    SETTINGS["MODAL_DATA_VOLUME"], create_if_missing=True
)
runs_volume = modal.Volume.from_name(
    SETTINGS["MODAL_RUNS_VOLUME"], create_if_missing=True
)
# Imports the pinned CUDA stack and runs one BF16 matmul on the GPU.
CUDA_PROBE = (
    "import torch, flash_attn, liger_kernel, triton; "
    "x = torch.ones(1024, 1024, device='cuda', dtype=torch.bfloat16); "
    "print(torch.__version__, torch.version.cuda, flash_attn.__version__, "
    "triton.__version__, torch.cuda.get_device_name(0), "
    "torch.cuda.get_device_capability(0), float((x @ x).sum()))"
)
GPU_OPTIONS = {
    "gpu": SETTINGS["MODAL_GPU"],
    "cpu": float(SETTINGS["MODAL_CPU"]),
    "memory": int(SETTINGS["MODAL_MEMORY_MB"]),
}


def run(command: list[str], *, check: bool, **kwargs) -> subprocess.CompletedProcess:
    print("+", " ".join(command), flush=True)
    return subprocess.run(command, check=check, cwd=REMOTE_ROOT, **kwargs)


def replace_symlinks_with_copies(directory: Path) -> None:
    """Volumes may not keep symlinks; store real copies of the references."""
    for path in directory.iterdir():
        if path.is_symlink():
            target = path.resolve()
            path.unlink()
            shutil.copy2(target, path)


@app.function(timeout=600, **GPU_OPTIONS)
def check_environment() -> str:
    """Show the GPU and confirm that the pinned CUDA stack imports and runs."""
    smi = run(["nvidia-smi"], check=False, capture_output=True, text=True).stdout
    probe = run(
        [sys.executable, "-c", CUDA_PROBE], check=False, capture_output=True, text=True
    )
    tests = run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
        check=False,
        capture_output=True,
        text=True,
    )
    return "\n".join(
        [smi, probe.stdout, probe.stderr, tests.stderr[-2000:], tests.stdout[-500:]]
    )


@app.function(volumes={DATA_MOUNT: data_volume}, cpu=4, timeout=1800)
def make_smoke(
    name: str, micro_batch: int, grad_accum: int, seq_len: int, updates: int
):
    """Synthetic smoke data in the data volume (plumbing only, not a corpus)."""
    out = Path(DATA_MOUNT) / name
    if out.exists():
        raise FileExistsError(f"{out} exists in the data volume")
    local = Path("/tmp/smoke") / name
    run(
        [
            sys.executable,
            "scripts/make_smoke_data.py",
            "--out-dir",
            str(local),
            "--micro-batch",
            str(micro_batch),
            "--grad-accum",
            str(grad_accum),
            "--seq-len",
            str(seq_len),
            "--updates",
            str(updates),
        ],
        check=True,
    )
    replace_symlinks_with_copies(local)
    shutil.copytree(local, out)
    data_volume.commit()


@app.function(volumes={DATA_MOUNT: data_volume}, cpu=8, memory=16384, timeout=8 * 3600)
def prepare_corpus(name: str) -> dict:
    """Reconstruct the canonical corpus, verify it and store it in the volume.

    CPU and network only. The four training streams must match
    baselines/3b/data.sha256; a mismatch is stored under <name>_hash_mismatch.
    """
    if (Path(DATA_MOUNT) / name).exists():
        raise FileExistsError(f"{name} already exists in the data volume")
    local = Path("/tmp/prepare") / name
    start = time.monotonic()
    run([sys.executable, "-u", "prepare_data.py", "--out-dir", str(local)], check=True)
    seconds = time.monotonic() - start
    run(
        [sys.executable, "train.py", "--data-dir", str(local), "--validate-data-only"],
        check=True,
    )
    manifest = Path(REMOTE_ROOT) / "baselines/3b/data.sha256"
    check = subprocess.run(
        ["sha256sum", "--check", str(manifest)],
        check=False,
        cwd=local,
        capture_output=True,
        text=True,
    )
    print(check.stdout, check.stderr)
    verified = check.returncode == 0
    destination = Path(DATA_MOUNT) / (name if verified else f"{name}_hash_mismatch")
    replace_symlinks_with_copies(local)
    shutil.copytree(local, destination)
    (destination / "modal_prepare.json").write_text(
        json.dumps(
            {
                "preparation_seconds": seconds,
                "sha256_check": check.stdout,
                "verified": verified,
            },
            indent=2,
        )
    )
    data_volume.commit()
    if not verified:
        raise RuntimeError(f"training-stream SHA256 mismatch; kept as {destination}")
    return {"preparation_seconds": seconds, "verified": verified}


def source_revision_env(record: dict) -> dict:
    """Variables that let profiling.git_revision record the launched commit."""
    source = record.get("source", {})
    if not source.get("commit"):
        return {}
    return {
        "MINIPLE_SOURCE_COMMIT": source["commit"],
        "MINIPLE_SOURCE_DIRTY": "1" if source.get("dirty") else "0",
    }


@app.function(
    volumes={DATA_MOUNT: data_volume, RUNS_MOUNT: runs_volume},
    timeout=int(SETTINGS["MODAL_TIMEOUT_MINUTES"]) * 60,
    **GPU_OPTIONS,
)
def profile_remote(name: str, data_dir: str, profile_env: dict, record: dict) -> int:
    """Copy the data to local disk, run scripts/profile.sh, store the outputs."""
    runs_volume.reload()
    destination = Path(RUNS_MOUNT) / name
    if destination.exists():
        raise FileExistsError(f"run {name} already exists in the runs volume")
    source = Path(DATA_MOUNT) / data_dir
    if not (source / "metadata.json").is_file():
        available = sorted(p.name for p in Path(DATA_MOUNT).iterdir())
        raise FileNotFoundError(
            f"no prepared data {data_dir!r}; volume has {available}"
        )
    # Data on local disk so memmap reads are not network-volume reads. The copy
    # happens before profile.sh starts and is outside every training timer.
    local_data = Path("/tmp/data") / data_dir
    start = time.monotonic()
    shutil.copytree(source, local_data)
    copy_seconds = time.monotonic() - start
    env = {**os.environ, **profile_env, **source_revision_env(record)}
    env.update(
        OUT_DIR=f"runs/{name}",
        DATA_DIR=str(local_data),
        PYTHON=sys.executable,
        COMPILE_CACHE="cold",
    )
    smoke_args = local_data / "smoke_args.txt"
    if smoke_args.is_file():
        # Smoke data needs its own geometry/budget flags (synthetic, plumbing only).
        env["EXTRA_ARGS"] = (
            f"{smoke_args.read_text().strip()} {env.get('EXTRA_ARGS', '')}"
        )
    result = run(["bash", "scripts/profile.sh"], check=False, env=env)
    out = Path(REMOTE_ROOT) / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    record = {
        **record,
        "exit_code": result.returncode,
        "data_dir": data_dir,
        "synthetic_smoke_data": smoke_args.is_file(),
        "data_copy_seconds": copy_seconds,
        "profile_env": {k: env.get(k) for k in (*config.PROFILE_KEYS, "COMPILE_CACHE")},
        "note": "Modal development GPU: not a Track C timing; confirm on a 3090.",
    }
    (out / "modal_run.json").write_text(json.dumps(record, indent=2) + "\n")
    # Checkpoints and compiler caches stay behind: large and not needed for analysis.
    shutil.copytree(
        out, destination, ignore=shutil.ignore_patterns("*.pt", "compiler_cache")
    )
    runs_volume.commit()
    return result.returncode


@app.function(
    volumes={DATA_MOUNT: data_volume, RUNS_MOUNT: runs_volume},
    timeout=int(SETTINGS["MODAL_TIMEOUT_MINUTES"]) * 60,
    **GPU_OPTIONS,
)
def suite_remote(plan: dict, record: dict) -> dict:
    """Run a whole suite (scripts/run_suite.py) in this one container and GPU."""
    gpu = run_suite.query_gpu()
    reason = run_suite.gpu_mismatch(plan["gpu"], gpu)
    if reason is not None:
        # Nothing is copied or stored, so the same suite can simply be restarted.
        return {"status": "wrong_gpu", "reason": reason, "gpu": gpu}
    runs_volume.reload()
    destination = Path(RUNS_MOUNT) / plan["suite"]
    if destination.exists():
        raise FileExistsError(
            f"suite {plan['suite']} already exists in the runs volume"
        )
    source = Path(DATA_MOUNT) / plan["data_dir"]
    if not (source / "metadata.json").is_file():
        raise FileNotFoundError(f"no prepared data {plan['data_dir']!r}")
    local_data = Path("/tmp/data") / plan["data_dir"]
    shutil.copytree(source, local_data)  # once, before the first step
    suite_dir = Path(REMOTE_ROOT) / "runs" / plan["suite"]
    ignore = shutil.ignore_patterns("*.pt", "compiler_cache")

    def store(step_dir: Path) -> None:
        # Keep each finished step even if a later one hits the timeout.
        if step_dir.exists():
            shutil.copytree(step_dir, destination / step_dir.name, ignore=ignore)
        shutil.copy2(suite_dir / "suite.json", destination / "suite.json")
        runs_volume.commit()

    destination.mkdir(parents=True)
    (destination / "modal_suite.json").write_text(json.dumps(record, indent=2) + "\n")
    # Every step's process inherits this: the image's source copy has no .git.
    os.environ.update(source_revision_env(record))
    code, result = run_suite.run_suite(plan, suite_dir, local_data, on_step_done=store)
    shutil.copy2(suite_dir / "suite.json", destination / "suite.json")
    runs_volume.commit()
    return {"status": result["status"], "exit_code": code, "gpu": result["gpu"]}


# Exit code when the local client loses a running suite (not a wrong GPU, so
# scripts/suite_until_gpu.sh does not relaunch).
CLIENT_LOST_EXIT = 6


def local_source_record() -> tuple[dict, str]:
    """Git revision of the local tree and its uncommitted diff."""

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout

    diff = git("diff", "HEAD")
    record = {
        "commit": git("rev-parse", "HEAD").strip(),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no").strip()),
        "untracked": git("ls-files", "--others", "--exclude-standard").split(),
        "diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
    }
    return record, diff


def download(name: str) -> Path:
    """Fetch runs/<name> from the runs volume into the local runs/ directory."""
    target = ROOT / "runs"
    target.mkdir(exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "modal",
            "volume",
            "get",
            SETTINGS["MODAL_RUNS_VOLUME"],
            f"/{name}",
            str(target),
        ],
        check=True,
    )
    return target / name


def run_suite_on_modal(plan_path: Path) -> None:
    """Validate a suite locally, run it in one container, then download it."""
    plan = run_suite.load_plan(plan_path)
    config.validate_run_name(plan["suite"])
    if "data_dir" not in plan or "timeout_minutes" not in plan:
        raise SystemExit("a Modal suite plan needs data_dir and timeout_minutes")
    source, _ = local_source_record()
    if source["dirty"] or source["untracked"]:
        raise SystemExit("commit every change first: a suite runs a clean revision")
    suite_dir = ROOT / "runs" / plan["suite"]
    problems = run_suite.dry_run(plan, suite_dir, Path(plan["data_dir"]))
    if problems:
        raise SystemExit("suite plan problems:\n" + "\n".join(problems))
    record = {
        "source": source,
        "plan_file": str(plan_path),
        "modal": config.public_settings(SETTINGS),
        "launched_at_unix": time.time(),
    }
    # The plan's "modal" block may pin the GPU type and cloud (e.g. the A10G
    # exists only on AWS); the in-container guard still checks the actual GPU.
    options = {"timeout": int(plan["timeout_minutes"]) * 60}
    options.update(
        {k: v for k, v in plan.get("modal", {}).items() if k in ("gpu", "cloud")}
    )
    record["modal_options"] = options
    remote = suite_remote.with_options(**options)
    # Detached: if this client loses its connection (sleep, network, an expired
    # token), the container keeps running and stores each finished step on the
    # runs volume. Without it, Modal stops the app and kills the suite.
    try:
        with modal.enable_output(), app.run(detach=True):
            result = remote.remote(plan, record)
    except (modal.exception.Error, OSError) as error:
        print(f"lost the Modal client connection ({type(error).__name__}: {error}).")
        print(
            "The suite keeps running in its detached container (or has ended). "
            f"Later: python scripts/modal_profile.py download --name {plan['suite']}"
            " and read runs/<suite>/suite.json; stop it with `modal app stop` if needed."
        )
        raise SystemExit(CLIENT_LOST_EXIT) from error
    if result["status"] == "wrong_gpu":
        attempts = ROOT / "runs" / "suite_attempts.jsonl"
        attempts.parent.mkdir(exist_ok=True)
        with attempts.open("a") as f:
            f.write(json.dumps({**record, "suite": plan["suite"], **result}) + "\n")
        print(f"wrong GPU: {result['reason']}. Nothing was run; restart the suite.")
        raise SystemExit(run_suite.WRONG_GPU_EXIT)
    local = download(plan["suite"])
    print(f"suite {plan['suite']}: {result['status']}; outputs in {local}")
    if result["exit_code"]:
        raise SystemExit(result["exit_code"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="GPU, pinned CUDA stack and unit tests on Modal")
    smoke = sub.add_parser(
        "smoke-data", help="synthetic data at the reference geometry"
    )
    smoke.add_argument("--name", default="smoke_ref")
    smoke.add_argument("--micro-batch", type=int, default=20)
    smoke.add_argument("--grad-accum", type=int, default=4)
    smoke.add_argument("--seq-len", type=int, default=2048)
    smoke.add_argument("--updates", type=int, default=120)
    prepare = sub.add_parser("prepare-data", help="canonical corpus (CPU, hours)")
    prepare.add_argument("--name", default="ultrafineweb_3b")
    prof = sub.add_parser("profile", help="run scripts/profile.sh on the Modal GPU")
    prof.add_argument("--name", required=True, help="fresh run name (runs/<name>)")
    prof.add_argument("--data-dir", default=SETTINGS["MODAL_DATA_DIR"])
    suite = sub.add_parser("suite", help="run a prepared suite on one Modal GPU")
    suite.add_argument("plan", type=Path, help="experiments/suites/<plan>.json")
    get = sub.add_parser("download", help="download runs/<name> from the runs volume")
    get.add_argument("--name", required=True)
    args = parser.parse_args()

    if args.command == "download":
        print(download(config.validate_run_name(args.name)))
        return
    if args.command == "suite":
        run_suite_on_modal(args.plan)
        return
    if args.command == "profile":
        config.validate_run_name(args.name)
        if (ROOT / "runs" / args.name).exists():
            raise SystemExit(f"runs/{args.name} exists locally; use a fresh --name")
    with modal.enable_output(), app.run():
        if args.command == "check":
            print(check_environment.remote())
        elif args.command == "smoke-data":
            make_smoke.remote(
                config.validate_run_name(args.name),
                args.micro_batch,
                args.grad_accum,
                args.seq_len,
                args.updates,
            )
        elif args.command == "prepare-data":
            print(prepare_corpus.remote(config.validate_run_name(args.name)))
        else:
            source, diff = local_source_record()
            record = {
                "source": source,
                "modal": config.public_settings(SETTINGS),
                "launched_at_unix": time.time(),
            }
            code = profile_remote.remote(
                args.name, args.data_dir, config.profile_environment(SETTINGS), record
            )
    if args.command == "profile":
        local = download(args.name)
        (local / "source.diff").write_text(diff)
        print(f"profile.sh exit code {code}; outputs in {local}")
        if code:
            raise SystemExit(code)


if __name__ == "__main__":
    main()
