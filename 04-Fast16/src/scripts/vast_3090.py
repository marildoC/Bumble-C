"""Automate RTX 3090 experiment suites on Vast.ai (search, rent, run, download, destroy)."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_starter
import modal_config
import run_suite

VAST_BASE_URL = "https://console.vast.ai/api/v0"
DEFAULT_PLAN = ROOT / "experiments" / "suites" / "rtx3090_cal01.json"
TRACK_C_TARGET_CE_STR = "3.0082439556717873"
DEFAULT_3B_DISK_GB = 90
DEFAULT_3B_TIMEOUT_MIN = {"candidate": 600, "reference": 840}
TRACK_C_3B_ARMS = {
    # Verified Step 2a + Step 2c stack (ledger rows 81, 83, 86): A11 d4 + M1,
    # eager BF16 validation (COMPILED_EVAL reads 2.3e-4 lower on the release
    # checkpoint), confirmed Muon 1.6e-3 / AdamW 1.2e-3, reference schedule
    # (18,310) + STOP_ON_TARGET (pre-registered row-86 decision).
    "candidate": {
        "DTYPE": "fp16",
        "FP16_ACCUM": "1",
        "LIGER_FP16_MODE": "bf16",
        "EVAL_DTYPE": "bf16",
        "MLP_BACKEND": "fused_fp16acc",
        "SPLIT_COMPILE": "1",
        "LIGER_CHUNK_MEM_CONST": "8",
        "ATTN_SINK_ROWSUM": "flash",
        "NORM_BACKEND": "fused",
        "MUON_LR": "1.6e-3",
        "ADAMW_LR": "1.2e-3",
        "TORCHINDUCTOR_COMPILE_THREADS": "8",
        "OMP_NUM_THREADS": "4",
        "TARGET_VAL_LOSS": TRACK_C_TARGET_CE_STR,
        "STOP_ON_TARGET": "1",
    },
    "reference": {
        "TORCHINDUCTOR_COMPILE_THREADS": "4",
        "OMP_NUM_THREADS": "4",
        "TARGET_VAL_LOSS": TRACK_C_TARGET_CE_STR,
        "STOP_ON_TARGET": "1",
    },
}
VAST_DEFAULTS = {
    "VAST_API_KEY": "",
    "VAST_MAX_PRICE_USD_HR": "0.45",
    "VAST_DISK_GB": "50",
    "VAST_MIN_CUDA": "12.8",
    "VAST_IMAGE": "nvidia/cuda:12.8.1-devel-ubuntu24.04",
    "VAST_SSH_KEY_PATH": "~/.ssh/id_ed25519",
}


def load_vast_settings(env_file: Path, environ: Mapping[str, str]) -> dict[str, str]:
    """Load Vast.ai settings with precedence: process env > .env > defaults."""
    settings = dict(VAST_DEFAULTS)
    if env_file.is_file():
        parsed = modal_config.parse_env_text(env_file.read_text())
        for key in VAST_DEFAULTS:
            if key in parsed:
                settings[key] = parsed[key]
    for key in VAST_DEFAULTS:
        if key in environ:
            settings[key] = environ[key]
    return settings


def public_vast_settings(settings: Mapping[str, str]) -> dict[str, str]:
    """Return Vast.ai settings without credentials (safe for logs and metadata)."""
    return {k: v for k, v in settings.items() if k != "VAST_API_KEY"}


def offer_search_query(
    settings: Mapping[str, str],
    *,
    gpu_name: str = "RTX 3090",
    max_price: float | None = None,
    disk_gb: int | None = None,
    min_cuda: float | None = None,
) -> dict:
    """Build the Vast.ai /api/v0/bundles/ search payload for one RTX 3090."""
    price = float(settings["VAST_MAX_PRICE_USD_HR"] if max_price is None else max_price)
    disk = int(settings["VAST_DISK_GB"] if disk_gb is None else disk_gb)
    cuda = float(settings["VAST_MIN_CUDA"] if min_cuda is None else min_cuda)
    return {
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "type": "on-demand",
        "gpu_name": {"eq": gpu_name},
        "num_gpus": {"eq": 1},
        "gpu_ram": {"gte": 23000},
        "cuda_max_good": {"gte": cuda},
        "dph_total": {"lte": price},
        "disk_space": {"gte": disk},
        "reliability2": {"gte": 0.95},
        "order": [["dph_total", "asc"]],
    }


def format_offers_table(offers: list[dict]) -> str:
    """Format Vast.ai bundle offers into a concise table."""
    if not offers:
        return "No matching offers found."
    header = (
        f"{'ID':>10}  {'GPU':14}  {'$/hr':>6}  {'CPU':>4}  "
        f"{'RAM':>6}  {'CUDA':>5}  {'Rel':>5}  {'DLPerf':>7}  Location"
    )
    lines = [header, "-" * len(header)]
    for offer in offers:
        ram_gb = float(offer.get("cpu_ram", 0)) / 1024.0
        lines.append(
            f"{int(offer['id']):10d}  "
            f"{str(offer.get('gpu_name', '?'))[:14]:14}  "
            f"{float(offer.get('dph_total', 0.0)):6.3f}  "
            f"{int(offer.get('cpu_cores_effective', 0)):4d}  "
            f"{ram_gb:5.0f}G  "
            f"{float(offer.get('cuda_max_good', 0.0)):5.1f}  "
            f"{float(offer.get('reliability2', 0.0)):5.3f}  "
            f"{float(offer.get('dlperf', 0.0)):7.1f}  "
            f"{offer.get('geolocation', '?')}"
        )
    return "\n".join(lines)


class VastClient:
    """Minimal stdlib REST client for Vast.ai v0."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = VAST_BASE_URL,
        opener: Callable = urllib.request.urlopen,
    ) -> None:
        if not api_key:
            raise ValueError("VAST_API_KEY is required (set it in .env or environment)")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.opener = opener

    def _request(
        self,
        method: str,
        path: str,
        payload: dict | None = None,
        *,
        api_version: str | None = None,
    ) -> dict:
        base = self.base_url
        if api_version is not None and base.endswith("/api/v0"):
            base = f"{base[: -len('/api/v0')]}/api/{api_version}"
        url = f"{base}{path}"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        data = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self.opener(req, timeout=30) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Vast.ai {method} {path} HTTP {exc.code}: {body}"
            ) from exc

    def search_offers(self, query: dict) -> list[dict]:
        resp = self._request("POST", "/bundles/", query)
        return list(resp.get("offers", []))

    def create_instance(
        self, offer_id: int, *, image: str, disk_gb: int, label: str
    ) -> int:
        resp = self._request(
            "PUT",
            f"/asks/{int(offer_id)}/",
            {
                "client_id": "me",
                "image": image,
                "disk": int(disk_gb),
                "runtype": "ssh",
                "label": label,
            },
        )
        instance_id = resp.get("new_contract")
        if not instance_id:
            raise RuntimeError(
                f"Vast.ai create_instance returned no new_contract: {resp}"
            )
        return int(instance_id)

    def list_instances(self) -> list[dict]:
        resp = self._request("GET", "/instances/", api_version="v1")
        return list(resp.get("instances", []))

    def get_instance(self, instance_id: int) -> dict | None:
        for inst in self.list_instances():
            if int(inst.get("id", -1)) == int(instance_id):
                return inst
        return None

    def destroy_instance(self, instance_id: int) -> dict:
        return self._request("DELETE", f"/instances/{int(instance_id)}/")


def local_git_revision(repo_root: Path) -> tuple[str, bool]:
    """Return (HEAD commit, dirty) for ``repo_root``."""
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    return commit, dirty


def export_clean_archive(
    repo_root: Path, dest_tar: Path, *, allow_dirty: bool = False
) -> tuple[str, bool]:
    """Create a clean tar.gz archive of ``HEAD`` (excluding .env, runs, data, .git)."""
    commit, dirty = local_git_revision(repo_root)
    if dirty and not allow_dirty:
        raise RuntimeError(
            "Working tree has uncommitted tracked changes; commit first or pass --allow-dirty"
        )
    subprocess.run(
        ["git", "archive", "--format=tar.gz", f"--output={dest_tar}", "HEAD"],
        cwd=repo_root,
        check=True,
    )
    return commit, dirty


def build_remote_script(
    plan_rel_path: str,
    *,
    commit: str,
    dirty: bool,
    data_mode: str = "smoke_ref",
) -> str:
    """Build the bash script executed on the Vast.ai RTX 3090 instance."""
    if data_mode == "smoke_ref":
        data_block = (
            "if [[ ! -f data/smoke_ref/metadata.json ]]; then\n"
            "  .venv/bin/python scripts/make_smoke_data.py --out-dir data/smoke_ref "
            "--micro-batch 20 --grad-accum 4 --seq-len 2048 --updates 120\n"
            "fi\n"
            'DATA_DIR="data/smoke_ref"\n'
        )
    else:
        data_block = f"DATA_DIR={shlex.quote(data_mode)}\n"
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "mkdir -p ~/miniple\n"
        "rm -f ~/miniple/suite.exit\n"
        'trap \'code=$?; printf "%s\\n" "$code" > ~/miniple/suite.exit\' EXIT\n'
        "cd ~/miniple\n"
        "tar -xzf ~/miniple_src.tar.gz -C ~/miniple\n"
        "if ! python3.12 -c 'import ensurepip, venv' >/dev/null 2>&1 "
        "|| [[ ! -f /usr/include/python3.12/Python.h ]] "
        "|| ! command -v g++ >/dev/null 2>&1; then\n"
        "  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
        "python3.12 python3.12-venv python3.12-dev gcc g++ git\n"
        "fi\n"
        "if ! .venv/bin/python -c 'import torch, flash_attn, liger_kernel' "
        ">/dev/null 2>&1; then\n"
        "  rm -rf .venv\n"
        "  bash scripts/install.sh\n"
        "fi\n"
        f"{data_block}"
        f"export MINIPLE_SOURCE_COMMIT={shlex.quote(commit)}\n"
        f"export MINIPLE_SOURCE_DIRTY={'1' if dirty else '0'}\n"
        f".venv/bin/python -u scripts/run_suite.py {shlex.quote(plan_rel_path)} "
        '--data-dir "$DATA_DIR"\n'
    )


def _ssh_options() -> list[str]:
    return [
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=20",
        "-o",
        "TCPKeepAlive=yes",
    ]


def _ssh_base(ssh_host: str, ssh_port: int, ssh_key_path: str) -> list[str]:
    key = str(Path(ssh_key_path).expanduser())
    opts = _ssh_options()
    if Path(key).is_file():
        opts.extend(["-i", key])
    return ["ssh", *opts, "-p", str(ssh_port), f"root@{ssh_host}"]


def _scp_to(
    local_path: Path, remote_path: str, ssh_host: str, ssh_port: int, ssh_key_path: str
) -> None:
    key = str(Path(ssh_key_path).expanduser())
    opts = [*_ssh_options(), "-P", str(ssh_port)]
    if Path(key).is_file():
        opts.extend(["-i", key])
    subprocess.run(
        ["scp", *opts, str(local_path), f"root@{ssh_host}:{remote_path}"],
        check=True,
    )


def poll_remote_suite(
    ssh_host: str,
    ssh_port: int,
    ssh_key_path: str,
    *,
    timeout_s: float,
    poll_s: float = 30.0,
    run_cmd: Callable = subprocess.run,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> int:
    """Poll a detached remote suite until exit, death, or timeout."""
    ssh_cmd = _ssh_base(ssh_host, ssh_port, ssh_key_path)
    deadline = monotonic() + timeout_s
    offset = 0
    while True:
        probe_script = (
            "size=0; "
            "if [ -f ~/miniple_suite.log ]; then "
            "size=$(wc -c < ~/miniple_suite.log); "
            "fi; "
            'printf "SIZE:%s\\n" "$size"; '
            "if [ -f ~/miniple/suite.exit ]; then "
            'printf "STATUS:EXIT:%s\\n" "$(cat ~/miniple/suite.exit)"; '
            "elif [ -f ~/miniple_suite.pid ] && "
            'kill -0 "$(cat ~/miniple_suite.pid)" 2>/dev/null; then '
            'printf "STATUS:RUNNING\\n"; '
            "else "
            'printf "STATUS:DEAD\\n"; '
            "fi; "
            f'if [ "$size" -gt {offset} ]; then '
            f"tail -c +{offset + 1} ~/miniple_suite.log; "
            "fi"
        )
        try:
            proc = run_cmd(
                [*ssh_cmd, probe_script],
                capture_output=True,
                text=True,
                timeout=45,
                check=False,
            )
        except subprocess.TimeoutExpired:
            print(
                "WARNING: SSH poll timed out; retrying...",
                flush=True,
            )
            proc = None

        if proc is not None and proc.returncode == 0:
            lines = proc.stdout.splitlines(keepends=True)
            status_line = ""
            log_start = 0
            if (
                len(lines) >= 2
                and lines[0].startswith("SIZE:")
                and lines[1].startswith("STATUS:")
            ):
                try:
                    offset = int(lines[0].split(":", 1)[1].strip())
                except ValueError:
                    pass
                status_line = lines[1].strip()
                log_start = 2
            chunk = "".join(lines[log_start:])
            if chunk:
                print(chunk, end="", flush=True)
            if status_line.startswith("STATUS:EXIT:"):
                try:
                    return int(status_line.split(":", 2)[2].strip())
                except ValueError:
                    return 1
            if status_line == "STATUS:DEAD":
                print(
                    "WARNING: remote suite process died without writing suite.exit",
                    flush=True,
                )
                return 1
        elif proc is not None:
            err = (proc.stderr or "").strip().splitlines()
            msg = err[-1] if err else f"exit {proc.returncode}"
            print(f"WARNING: SSH poll failed ({msg}); retrying...", flush=True)

        remaining = deadline - monotonic()
        if remaining <= 0:
            print(
                f"WARNING: remote suite timed out after {timeout_s:.0f}s; "
                "proceeding to download & destroy",
                flush=True,
            )
            return 124
        sleep(min(poll_s, remaining))


def download_suite_outputs(
    ssh_host: str,
    ssh_port: int,
    ssh_key_path: str,
    suite_name: str,
    local_runs_dir: Path,
    *,
    include_target_ckpt: bool = False,
) -> Path:
    """Stream runs/<suite_name> back over SSH, skipping large checkpoints/caches."""
    dest = local_runs_dir / suite_name
    ssh_cmd = _ssh_base(ssh_host, ssh_port, ssh_key_path)
    remote_dir = f"~/miniple/runs/{shlex.quote(suite_name)}"
    probe = subprocess.run([*ssh_cmd, f"test -d {remote_dir}"], check=False)
    if probe.returncode != 0:
        print(f"WARNING: remote {remote_dir} does not exist; nothing to download")
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    if include_target_ckpt:
        excludes = (
            "--exclude='compiler_cache' --exclude='latest.pt' "
            "--exclude='mix_start.pt' --exclude='stage1_end.pt'"
        )
    else:
        excludes = "--exclude='*.pt' --exclude='compiler_cache'"
    remote_tar = f"tar -czf - {excludes} -C ~/miniple/runs {shlex.quote(suite_name)}"
    proc = subprocess.Popen([*ssh_cmd, remote_tar], stdout=subprocess.PIPE)
    assert proc.stdout is not None
    subprocess.run(
        ["tar", "-xzf", "-", "-C", str(local_runs_dir)], stdin=proc.stdout, check=True
    )
    proc.stdout.close()
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"Remote tar stream exited with {code}")
    return dest


def arm_env(arm: str, *, stop_on_target: bool = True) -> dict[str, str]:
    """Return environment variables for ``arm`` ('candidate' or 'reference')."""
    if arm not in TRACK_C_3B_ARMS:
        raise ValueError(
            f"Unknown 3B arm {arm!r}; expected one of {sorted(TRACK_C_3B_ARMS)}"
        )
    env = dict(TRACK_C_3B_ARMS[arm])
    if not stop_on_target:
        env.pop("STOP_ON_TARGET", None)
    return env


def validate_3b_arm_flags(env: Mapping[str, str]) -> list[str]:
    """Build and validate ``train.py`` CLI flags produced by ``env``."""
    argv = ["--data-dir", "data/ultrafineweb_3b"]
    for variable, flag in run_suite.SWITCH_FLAGS.items():
        if env.get(variable) == "1":
            argv.append(flag)
    for variable, flag in run_suite.VALUE_FLAGS.items():
        if env.get(variable):
            argv += [flag, env[variable]]
    check_starter.parser_defaults("train.py", argv)
    return argv


def build_remote_3b_script(
    run_name: str,
    *,
    arm: str,
    env: Mapping[str, str],
    commit: str,
    dirty: bool,
    min_power_w: float = 345.0,
) -> str:
    """Build the bash script that runs one full 3B Track C arm on Vast.ai."""
    exports = "\n".join(
        f"export {k}={shlex.quote(str(v))}" for k, v in sorted(env.items())
    )
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "mkdir -p ~/miniple\n"
        "rm -f ~/miniple/suite.exit\n"
        'trap \'code=$?; printf "%s\\n" "$code" > ~/miniple/suite.exit\' EXIT\n'
        "cd ~/miniple\n"
        "tar -xzf ~/miniple_src.tar.gz -C ~/miniple\n"
        "if ! python3.12 -c 'import ensurepip, venv' >/dev/null 2>&1 "
        "|| [[ ! -f /usr/include/python3.12/Python.h ]] "
        "|| ! command -v g++ >/dev/null 2>&1; then\n"
        "  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
        "python3.12 python3.12-venv python3.12-dev gcc g++ git\n"
        "fi\n"
        "if ! .venv/bin/python -c 'import torch, flash_attn, liger_kernel' "
        ">/dev/null 2>&1; then\n"
        "  rm -rf .venv\n"
        "  bash scripts/install.sh\n"
        "fi\n"
        f".venv/bin/python -c {shlex.quote(_gpu_check_oneliner(min_power_w))}\n"
        f"OUT_DIR={shlex.quote(f'runs/{run_name}')}\n"
        'mkdir -p "$OUT_DIR"\n'
        ".venv/bin/python -u scripts/prepare_and_verify_3b.py "
        "--data-dir data/ultrafineweb_3b "
        "--sha256-file baselines/3b/data.sha256 "
        "--clean-hf-cache "
        '--out "$OUT_DIR/data_verify.json"\n'
        'export TORCHINDUCTOR_CACHE_DIR="$PWD/$OUT_DIR/compiler_cache/inductor"\n'
        'export TRITON_CACHE_DIR="$PWD/$OUT_DIR/compiler_cache/triton"\n'
        'mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"\n'
        f"export MINIPLE_SOURCE_COMMIT={shlex.quote(commit)}\n"
        f"export MINIPLE_SOURCE_DIRTY={'1' if dirty else '0'}\n"
        "export OUT_DIR\n"
        'export DATA_DIR="data/ultrafineweb_3b"\n'
        'export PYTHON="$PWD/.venv/bin/python"\n'
        f"{exports}\n"
        ".venv/bin/python -u scripts/capture_env_snapshot.py "
        f'--out-dir "$OUT_DIR" --arm {shlex.quote(arm)}\n'
        "rc=0\n"
        "bash scripts/train.sh || rc=$?\n"
        'CKPT=""\n'
        'if [[ -f "$OUT_DIR/target_reached.pt" ]]; then\n'
        '  CKPT="$OUT_DIR/target_reached.pt"\n'
        'elif [[ -f "$OUT_DIR/final_l3_mix.pt" ]]; then\n'
        '  CKPT="$OUT_DIR/final_l3_mix.pt"\n'
        "fi\n"
        'if [[ -n "$CKPT" ]]; then\n'
        '  .venv/bin/python -u scripts/evaluate_loss.py --checkpoint "$CKPT" '
        "--data-dir baselines/validation --batch-size 20 --dtype bf16 "
        '--out "$OUT_DIR/validation.json" || true\n'
        "fi\n"
        '.venv/bin/python -u loss_plots.py "$OUT_DIR" || true\n'
        ".venv/bin/python -u scripts/make_track_c_report.py "
        '--candidate-dir "$OUT_DIR" --reference-dir baselines/3b '
        '--out-dir "$OUT_DIR/report" || true\n'
        'nvidia-smi -q -i 0 > "$OUT_DIR/nvidia_smi_after.txt" 2>/dev/null || true\n'
        'rm -rf "$OUT_DIR/compiler_cache"\n'
        'exit "$rc"\n'
    )


def _gpu_check_oneliner(min_power_w: float) -> str:
    return (
        "import subprocess, sys; "
        "line = subprocess.check_output(['nvidia-smi', '-i', '0', "
        "'--query-gpu=name,power.limit', '--format=csv,noheader,nounits'], "
        "text=True).splitlines()[0]; "
        "name, pwr = [x.strip() for x in line.split(',', 1)]; "
        f"ok = (name == 'NVIDIA GeForce RTX 3090' and float(pwr) >= {min_power_w} - 0.5); "
        "print(f'GPU check: {name} {pwr} W (ok={ok})', flush=True); "
        "sys.exit(0 if ok else 3)"
    )


def wait_for_ssh(
    client: VastClient,
    instance_id: int,
    ssh_key_path: str,
    *,
    timeout_s: float = 600.0,
    poll_s: float = 10.0,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[str, int]:
    """Poll Vast.ai until the instance is running and SSH answers."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        inst = client.get_instance(instance_id)
        if inst and inst.get("actual_status") == "running":
            host = inst.get("ssh_host")
            port = inst.get("ssh_port")
            if host and port:
                probe = subprocess.run(
                    [*_ssh_base(str(host), int(port), ssh_key_path), "true"],
                    capture_output=True,
                    check=False,
                )
                if probe.returncode == 0:
                    return str(host), int(port)
        sleep(poll_s)
    raise TimeoutError(
        f"Instance {instance_id} SSH did not become ready within {timeout_s}s"
    )


def run_suite_on_vast(
    plan_path: Path,
    *,
    settings: Mapping[str, str],
    offer_id: int | None = None,
    max_price: float | None = None,
    disk_gb: int | None = None,
    keep_instance: bool = False,
    dry_run: bool = False,
    allow_dirty: bool = False,
    client: VastClient | None = None,
    repo_root: Path = ROOT,
    runs_dir: Path | None = None,
    remote_runner: Callable | None = None,
) -> int:
    """Validate plan locally, rent one 3090 on Vast.ai, run the suite, and destroy."""
    runs_dir = repo_root / "runs" if runs_dir is None else runs_dir
    plan = run_suite.load_plan(plan_path)
    suite_name = plan["suite"]
    problems = run_suite.dry_run(
        plan, runs_dir / suite_name, Path("data") / plan.get("data_dir", "smoke_ref")
    )
    if problems:
        for problem in problems:
            print("PROBLEM:", problem)
        return 1

    rel_plan = str(plan_path.resolve().relative_to(repo_root.resolve()))
    effective_disk_gb = (
        disk_gb
        if disk_gb is not None
        else max(int(settings["VAST_DISK_GB"]), int(plan.get("disk_gb", 0)))
    )
    query = offer_search_query(settings, max_price=max_price, disk_gb=effective_disk_gb)
    if dry_run:
        print("dry run: OK")
        print("vast search query:", json.dumps(query))
        print("vast settings:", json.dumps(public_vast_settings(settings)))
        return 0

    if client is None:
        client = VastClient(settings["VAST_API_KEY"])

    with tempfile.TemporaryDirectory() as tmpdir:
        tar_path = Path(tmpdir) / "src.tar.gz"
        commit, dirty = export_clean_archive(
            repo_root, tar_path, allow_dirty=allow_dirty
        )
        chosen_offer: dict | None = None
        if offer_id is None:
            offers = client.search_offers(query)
            if not offers:
                raise RuntimeError(f"No Vast.ai RTX 3090 offers match query: {query}")
            chosen_offer = offers[0]
            offer_id = int(chosen_offer["id"])
        disk = effective_disk_gb
        instance_id = client.create_instance(
            offer_id,
            image=settings["VAST_IMAGE"],
            disk_gb=disk,
            label=f"miniple-{suite_name}",
        )
        print(f"Created Vast.ai instance {instance_id} from offer {offer_id}")
        exit_code = 1
        try:
            if remote_runner is not None:
                exit_code = remote_runner(
                    client,
                    instance_id,
                    tar_path,
                    rel_plan,
                    commit,
                    dirty,
                    plan,
                    runs_dir,
                )
            else:
                ssh_host, ssh_port = wait_for_ssh(
                    client, instance_id, settings["VAST_SSH_KEY_PATH"]
                )
                ssh_key = settings["VAST_SSH_KEY_PATH"]
                _scp_to(tar_path, "~/miniple_src.tar.gz", ssh_host, ssh_port, ssh_key)
                script_text = build_remote_script(
                    rel_plan,
                    commit=commit,
                    dirty=dirty,
                    data_mode=plan.get("data_dir", "smoke_ref"),
                )
                remote_script = Path(tmpdir) / "remote_run.sh"
                remote_script.write_text(script_text)
                _scp_to(remote_script, "~/remote_run.sh", ssh_host, ssh_port, ssh_key)
                launch_cmd = (
                    "rm -f ~/miniple/suite.exit ~/miniple_suite.log ~/miniple_suite.pid && "
                    "nohup bash ~/remote_run.sh > ~/miniple_suite.log 2>&1 < /dev/null & "
                    "echo $! > ~/miniple_suite.pid"
                )
                subprocess.run(
                    [*_ssh_base(ssh_host, ssh_port, ssh_key), launch_cmd],
                    check=True,
                )
                timeout_s = (int(plan.get("timeout_minutes", 360)) + 45) * 60
                exit_code = poll_remote_suite(
                    ssh_host, ssh_port, ssh_key, timeout_s=timeout_s
                )
                for attempt in range(3):
                    try:
                        download_suite_outputs(
                            ssh_host, ssh_port, ssh_key, suite_name, runs_dir
                        )
                        break
                    except (subprocess.CalledProcessError, RuntimeError) as exc:
                        if attempt == 2:
                            print(
                                f"WARNING: failed to download outputs ({exc})",
                                flush=True,
                            )
                        else:
                            time.sleep(5)
                suite_out = runs_dir / suite_name
                suite_out.mkdir(parents=True, exist_ok=True)
                log_probe = subprocess.run(
                    [
                        *_ssh_base(ssh_host, ssh_port, ssh_key),
                        "cat ~/miniple_suite.log 2>/dev/null || true",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if log_probe.returncode == 0 and log_probe.stdout:
                    (suite_out / "remote_suite.log").write_text(log_probe.stdout)

            suite_out = runs_dir / suite_name
            suite_out.mkdir(parents=True, exist_ok=True)
            meta = {
                "suite": suite_name,
                "instance_id": instance_id,
                "offer_id": offer_id,
                "offer": chosen_offer,
                "settings": public_vast_settings(settings),
                "git": {"commit": commit, "dirty": dirty},
                "exit_code": exit_code,
            }
            (suite_out / "vast_suite.json").write_text(
                json.dumps(meta, indent=2) + "\n"
            )
            return exit_code
        finally:
            if not keep_instance:
                for attempt in range(3):
                    try:
                        client.destroy_instance(instance_id)
                        print(f"Destroyed Vast.ai instance {instance_id}", flush=True)
                        break
                    except (OSError, RuntimeError, urllib.error.URLError) as exc:
                        if attempt == 2:
                            print(
                                f"WARNING: failed to destroy Vast.ai instance {instance_id}: {exc}",
                                flush=True,
                            )
                        else:
                            time.sleep(5)


def run_3b_on_vast(
    run_name: str,
    *,
    arm: str = "candidate",
    settings: Mapping[str, str],
    offer_id: int | None = None,
    max_price: float | None = None,
    disk_gb: int | None = None,
    timeout_minutes: int | None = None,
    stop_on_target: bool = True,
    skip_checkpoint_download: bool = False,
    keep_instance: bool = False,
    dry_run: bool = False,
    allow_dirty: bool = False,
    client: VastClient | None = None,
    repo_root: Path = ROOT,
    runs_dir: Path | None = None,
    remote_runner: Callable | None = None,
) -> int:
    """Validate and run a full 3B Track C arm ('candidate' or 'reference') on Vast.ai."""
    if not run_suite.NAME.fullmatch(run_name):
        raise ValueError(f"Invalid run_name {run_name!r}")
    runs_dir = repo_root / "runs" if runs_dir is None else runs_dir
    run_out = runs_dir / run_name
    if run_out.exists():
        print(f"PROBLEM: {run_out} exists; use a fresh run_name")
        return 1

    env = arm_env(arm, stop_on_target=stop_on_target)
    validate_3b_arm_flags(env)
    effective_disk_gb = (
        disk_gb
        if disk_gb is not None
        else max(int(settings["VAST_DISK_GB"]), DEFAULT_3B_DISK_GB)
    )
    timeout_min = (
        timeout_minutes if timeout_minutes is not None else DEFAULT_3B_TIMEOUT_MIN[arm]
    )
    query = offer_search_query(settings, max_price=max_price, disk_gb=effective_disk_gb)
    if dry_run:
        print("dry run: OK")
        print("arm:", arm)
        print("arm env:", json.dumps(env, sort_keys=True))
        print("vast search query:", json.dumps(query))
        print("vast settings:", json.dumps(public_vast_settings(settings)))
        return 0

    if client is None:
        client = VastClient(settings["VAST_API_KEY"])

    with tempfile.TemporaryDirectory() as tmpdir:
        tar_path = Path(tmpdir) / "src.tar.gz"
        commit, dirty = export_clean_archive(
            repo_root, tar_path, allow_dirty=allow_dirty
        )
        chosen_offer: dict | None = None
        if offer_id is None:
            offers = client.search_offers(query)
            if not offers:
                raise RuntimeError(f"No Vast.ai RTX 3090 offers match query: {query}")
            chosen_offer = offers[0]
            offer_id = int(chosen_offer["id"])
        instance_id = client.create_instance(
            offer_id,
            image=settings["VAST_IMAGE"],
            disk_gb=effective_disk_gb,
            label=f"miniple-{run_name}",
        )
        print(f"Created Vast.ai instance {instance_id} from offer {offer_id}")
        exit_code = 1
        try:
            if remote_runner is not None:
                exit_code = remote_runner(
                    client,
                    instance_id,
                    tar_path,
                    run_name,
                    arm,
                    env,
                    commit,
                    dirty,
                    runs_dir,
                )
            else:
                ssh_host, ssh_port = wait_for_ssh(
                    client, instance_id, settings["VAST_SSH_KEY_PATH"]
                )
                ssh_key = settings["VAST_SSH_KEY_PATH"]
                _scp_to(tar_path, "~/miniple_src.tar.gz", ssh_host, ssh_port, ssh_key)
                script_text = build_remote_3b_script(
                    run_name, arm=arm, env=env, commit=commit, dirty=dirty
                )
                remote_script = Path(tmpdir) / "remote_run.sh"
                remote_script.write_text(script_text)
                _scp_to(remote_script, "~/remote_run.sh", ssh_host, ssh_port, ssh_key)
                launch_cmd = (
                    "rm -f ~/miniple/suite.exit ~/miniple_suite.log ~/miniple_suite.pid && "
                    "nohup bash ~/remote_run.sh > ~/miniple_suite.log 2>&1 < /dev/null & "
                    "echo $! > ~/miniple_suite.pid"
                )
                subprocess.run(
                    [*_ssh_base(ssh_host, ssh_port, ssh_key), launch_cmd],
                    check=True,
                )
                exit_code = poll_remote_suite(
                    ssh_host, ssh_port, ssh_key, timeout_s=(timeout_min + 60) * 60
                )
                for attempt in range(3):
                    try:
                        download_suite_outputs(
                            ssh_host,
                            ssh_port,
                            ssh_key,
                            run_name,
                            runs_dir,
                            include_target_ckpt=not skip_checkpoint_download,
                        )
                        break
                    except (subprocess.CalledProcessError, RuntimeError) as exc:
                        if attempt == 2:
                            print(
                                f"WARNING: failed to download outputs ({exc})",
                                flush=True,
                            )
                        else:
                            time.sleep(5)
                run_out.mkdir(parents=True, exist_ok=True)
                log_probe = subprocess.run(
                    [
                        *_ssh_base(ssh_host, ssh_port, ssh_key),
                        "cat ~/miniple_suite.log 2>/dev/null || true",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if log_probe.returncode == 0 and log_probe.stdout:
                    (run_out / "remote_3b.log").write_text(log_probe.stdout)

            run_out.mkdir(parents=True, exist_ok=True)
            meta = {
                "run_name": run_name,
                "arm": arm,
                "arm_env": env,
                "instance_id": instance_id,
                "offer_id": offer_id,
                "offer": chosen_offer,
                "settings": public_vast_settings(settings),
                "git": {"commit": commit, "dirty": dirty},
                "exit_code": exit_code,
            }
            (run_out / "vast_3b.json").write_text(json.dumps(meta, indent=2) + "\n")
            return exit_code
        finally:
            if not keep_instance:
                for attempt in range(3):
                    try:
                        client.destroy_instance(instance_id)
                        print(f"Destroyed Vast.ai instance {instance_id}", flush=True)
                        break
                    except (OSError, RuntimeError, urllib.error.URLError) as exc:
                        if attempt == 2:
                            print(
                                f"WARNING: failed to destroy Vast.ai instance {instance_id}: {exc}",
                                flush=True,
                            )
                        else:
                            time.sleep(5)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    search = sub.add_parser("search", help="List available verified RTX 3090 offers")
    search.add_argument("--max-price", type=float, default=None)
    search.add_argument("--disk-gb", type=int, default=None)
    search.add_argument("--min-cuda", type=float, default=None)

    run_p = sub.add_parser("run-suite", help="Run a suite plan on one Vast.ai RTX 3090")
    run_p.add_argument("plan", nargs="?", type=Path, default=DEFAULT_PLAN)
    run_p.add_argument("--offer-id", type=int, default=None)
    run_p.add_argument("--max-price", type=float, default=None)
    run_p.add_argument("--disk-gb", type=int, default=None)
    run_p.add_argument("--keep-instance", action="store_true")
    run_p.add_argument("--dry-run", action="store_true")
    run_p.add_argument("--allow-dirty", action="store_true")

    run_3b = sub.add_parser(
        "run-3b",
        help="Run a full 3B Track C arm ('candidate' or 'reference') on RTX 3090",
    )
    run_3b.add_argument("run_name")
    run_3b.add_argument("--arm", choices=sorted(TRACK_C_3B_ARMS), default="candidate")
    run_3b.add_argument("--offer-id", type=int, default=None)
    run_3b.add_argument("--max-price", type=float, default=None)
    run_3b.add_argument("--disk-gb", type=int, default=None)
    run_3b.add_argument("--timeout-minutes", type=int, default=None)
    run_3b.add_argument("--no-stop-on-target", action="store_true")
    run_3b.add_argument("--skip-checkpoint-download", action="store_true")
    run_3b.add_argument("--keep-instance", action="store_true")
    run_3b.add_argument("--dry-run", action="store_true")
    run_3b.add_argument("--allow-dirty", action="store_true")

    sub.add_parser("instances", help="List active Vast.ai instances")

    dl = sub.add_parser(
        "download", help="Download runs/<suite> from an existing instance"
    )
    dl.add_argument("--instance-id", type=int, required=True)
    dl.add_argument("--suite", required=True)
    dl.add_argument("--include-target-ckpt", action="store_true")

    dest = sub.add_parser("destroy", help="Destroy a Vast.ai instance")
    dest.add_argument("--instance-id", type=int, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_vast_settings(ROOT / ".env", os.environ)
    if args.command == "run-suite":
        return run_suite_on_vast(
            args.plan,
            settings=settings,
            offer_id=args.offer_id,
            max_price=args.max_price,
            disk_gb=args.disk_gb,
            keep_instance=args.keep_instance,
            dry_run=args.dry_run,
            allow_dirty=args.allow_dirty,
        )
    if args.command == "run-3b":
        return run_3b_on_vast(
            args.run_name,
            arm=args.arm,
            settings=settings,
            offer_id=args.offer_id,
            max_price=args.max_price,
            disk_gb=args.disk_gb,
            timeout_minutes=args.timeout_minutes,
            stop_on_target=not args.no_stop_on_target,
            skip_checkpoint_download=args.skip_checkpoint_download,
            keep_instance=args.keep_instance,
            dry_run=args.dry_run,
            allow_dirty=args.allow_dirty,
        )
    client = VastClient(settings["VAST_API_KEY"])
    if args.command == "search":
        query = offer_search_query(
            settings,
            max_price=args.max_price,
            disk_gb=args.disk_gb,
            min_cuda=args.min_cuda,
        )
        print(format_offers_table(client.search_offers(query)))
        return 0
    if args.command == "instances":
        for inst in client.list_instances():
            print(
                f"{inst.get('id')}  {inst.get('gpu_name')}  "
                f"{inst.get('actual_status')}  "
                f"{inst.get('ssh_host')}:{inst.get('ssh_port')}  "
                f"{inst.get('label', '')}"
            )
        return 0
    if args.command == "download":
        inst = client.get_instance(args.instance_id)
        if not inst:
            raise RuntimeError(f"Instance {args.instance_id} not found")
        download_suite_outputs(
            str(inst["ssh_host"]),
            int(inst["ssh_port"]),
            settings["VAST_SSH_KEY_PATH"],
            args.suite,
            ROOT / "runs",
            include_target_ckpt=args.include_target_ckpt,
        )
        return 0
    if args.command == "destroy":
        client.destroy_instance(args.instance_id)
        print(f"Destroyed instance {args.instance_id}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
