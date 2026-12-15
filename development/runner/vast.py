"""Run a development suite on one rented Vast.ai RTX 3090 (search, rent, run, download, destroy).

Adapted from the Fast16 development launcher. The instance receives a shallow git
clone of the committed HEAD, including ``.git``, because the Track C launchers of the
archived snapshots record the source revision with git. The suite runs with the
environment that ``01-Baseline-MiniPLE/src/scripts/install.sh`` builds. The three
snapshots pin identical requirements.

Settings come from ``.env`` at the repository root or the environment:
``VAST_API_KEY`` (required), ``VAST_MAX_PRICE_USD_HR``, ``VAST_DISK_GB``,
``VAST_MIN_CUDA``, ``VAST_IMAGE`` and ``VAST_SSH_KEY_PATH``. The public key of
``VAST_SSH_KEY_PATH`` must be registered with the Vast.ai account.

Usage:

  python3 development/runner/vast.py search --max-price 0.30 --disk-gb 150
  python3 development/runner/vast.py run-suite PLAN --dry-run
  python3 development/runner/vast.py run-suite PLAN [--offer-id ID] [--max-price X]
  python3 development/runner/vast.py instances
  python3 development/runner/vast.py download --instance-id ID --suite NAME
  python3 development/runner/vast.py destroy --instance-id ID
"""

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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_suite

VAST_BASE_URL = "https://console.vast.ai/api/v0"
REMOTE = "~/bumble"
INSTALLER = "01-Baseline-MiniPLE/src/scripts/install.sh"
PYTHON = "01-Baseline-MiniPLE/src/.venv/bin/python"
VAST_DEFAULTS = {
    "VAST_API_KEY": "",
    "VAST_MAX_PRICE_USD_HR": "0.45",
    "VAST_DISK_GB": "50",
    "VAST_MIN_CUDA": "12.8",
    "VAST_IMAGE": "nvidia/cuda:12.8.1-devel-ubuntu24.04",
    "VAST_SSH_KEY_PATH": "~/.ssh/id_ed25519",
}


def parse_env_text(text: str) -> dict[str, str]:
    """KEY=VALUE lines; blank lines and # comments are ignored, surrounding quotes removed."""
    values = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def load_vast_settings(env_file: Path, environ: Mapping[str, str]) -> dict[str, str]:
    """Precedence: process environment > .env > defaults."""
    settings = dict(VAST_DEFAULTS)
    if env_file.is_file():
        parsed = parse_env_text(env_file.read_text())
        settings.update({k: parsed[k] for k in VAST_DEFAULTS if k in parsed})
    settings.update({k: environ[k] for k in VAST_DEFAULTS if k in environ})
    return settings


def public_vast_settings(settings: Mapping[str, str]) -> dict[str, str]:
    """Settings without credentials, safe for logs and metadata."""
    return {k: v for k, v in settings.items() if k != "VAST_API_KEY"}


def offer_search_query(settings: Mapping[str, str], *, max_price: float | None = None,
                       disk_gb: int | None = None) -> dict:
    """Vast.ai /bundles/ search for one verified RTX 3090, cheapest first."""
    return {
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "type": "on-demand",
        "gpu_name": {"eq": "RTX 3090"},
        "num_gpus": {"eq": 1},
        "gpu_ram": {"gte": 23000},
        "cuda_max_good": {"gte": float(settings["VAST_MIN_CUDA"])},
        "dph_total": {"lte": float(settings["VAST_MAX_PRICE_USD_HR"] if max_price is None else max_price)},
        "disk_space": {"gte": int(settings["VAST_DISK_GB"] if disk_gb is None else disk_gb)},
        "reliability2": {"gte": 0.95},
        "order": [["dph_total", "asc"]],
    }


def format_offers_table(offers: list[dict]) -> str:
    if not offers:
        return "No matching offers found."
    lines = [f"{'ID':>10}  {'$/hr':>6}  {'disk GB':>7}  {'CPU':>4}  {'RAM':>6}  {'CUDA':>5}  {'Rel':>5}  Location"]
    for offer in offers:
        lines.append(
            f"{int(offer['id']):10d}  {float(offer.get('dph_total', 0.0)):6.3f}  "
            f"{float(offer.get('disk_space', 0.0)):7.0f}  {int(offer.get('cpu_cores_effective', 0)):4d}  "
            f"{float(offer.get('cpu_ram', 0)) / 1024:5.0f}G  {float(offer.get('cuda_max_good', 0.0)):5.1f}  "
            f"{float(offer.get('reliability2', 0.0)):5.3f}  {offer.get('geolocation', '?')}")
    return "\n".join(lines)


class VastClient:
    """Minimal stdlib REST client for Vast.ai."""

    def __init__(self, api_key: str, *, base_url: str = VAST_BASE_URL,
                 opener: Callable = urllib.request.urlopen) -> None:
        if not api_key:
            raise ValueError("VAST_API_KEY is required (set it in .env or the environment)")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.opener = opener

    def _request(self, method: str, path: str, payload: dict | None = None, *,
                 api_version: str | None = None) -> dict:
        base = self.base_url
        if api_version is not None and base.endswith("/api/v0"):
            base = f"{base[: -len('/api/v0')]}/api/{api_version}"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        data = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(f"{base}{path}", data=data, headers=headers, method=method)
        try:
            with self.opener(request, timeout=30) as response:
                raw = response.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Vast.ai {method} {path} HTTP {exc.code}: {body}") from exc

    def search_offers(self, query: dict) -> list[dict]:
        return list(self._request("POST", "/bundles/", query).get("offers", []))

    def create_instance(self, offer_id: int, *, image: str, disk_gb: int, label: str) -> int:
        response = self._request("PUT", f"/asks/{int(offer_id)}/", {
            "client_id": "me", "image": image, "disk": int(disk_gb), "runtype": "ssh", "label": label})
        instance_id = response.get("new_contract")
        if not instance_id:
            raise RuntimeError(f"Vast.ai create_instance returned no new_contract: {response}")
        return int(instance_id)

    def list_instances(self) -> list[dict]:
        return list(self._request("GET", "/instances/", api_version="v1").get("instances", []))

    def get_instance(self, instance_id: int) -> dict | None:
        return next((i for i in self.list_instances() if int(i.get("id", -1)) == int(instance_id)), None)

    def destroy_instance(self, instance_id: int) -> dict:
        return self._request("DELETE", f"/instances/{int(instance_id)}/")


def local_revision(repo_root: Path) -> tuple[str, bool]:
    """(HEAD commit, tracked changes present) for ``repo_root``."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True,
                            text=True, check=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                cwd=repo_root, capture_output=True, text=True, check=True).stdout.strip())
    return commit, dirty


def export_clone(repo_root: Path, dest_tar: Path, *, allow_dirty: bool = False) -> str:
    """Archive a shallow clone of the committed HEAD, with ``.git``, as a tar.gz."""
    commit, dirty = local_revision(repo_root)
    if dirty and not allow_dirty:
        raise RuntimeError("Tracked changes are not committed; commit them first or pass --allow-dirty")
    with tempfile.TemporaryDirectory() as tmp:
        clone = Path(tmp) / "repo"
        # A shallow clone takes the tip of the checked-out branch, which is HEAD.
        subprocess.run(["git", "clone", "--quiet", "--no-local", "--depth", "1",
                        repo_root.resolve().as_uri(), str(clone)], check=True)
        cloned = subprocess.run(["git", "rev-parse", "HEAD"], cwd=clone, capture_output=True,
                                text=True, check=True).stdout.strip()
        if cloned != commit:
            raise RuntimeError(f"Clone is at {cloned}, HEAD is {commit}; check out a branch tip")
        subprocess.run(["tar", "-czf", str(dest_tar), "-C", str(clone), "."], check=True)
    return commit


def gpu_check_command(plan: dict) -> str:
    """Shell lines run before installation, without Python: exit 3 unless the GPU matches the plan."""
    gpu = plan["gpu"]
    low, high = gpu["power_limit_min_w"] - 0.5, gpu["power_limit_max_w"] + 0.5
    return (
        "gpu_line=$(nvidia-smi -i 0 --query-gpu=name,power.limit --format=csv,noheader,nounits | head -n 1)\n"
        'gpu_name="${gpu_line%%,*}"\n'
        'gpu_power="$(echo "${gpu_line##*,}" | tr -d " ")"\n'
        'echo "GPU check: $gpu_name $gpu_power W"\n'
        f'if [[ "$gpu_name" != {shlex.quote(gpu["name"])} ]] || '
        f'! awk -v p="$gpu_power" \'BEGIN {{ exit !(p >= {low} && p <= {high}) }}\'; then\n'
        '  echo "GPU does not match the plan"; exit 3\n'
        "fi"
    )


def build_remote_script(plan_rel_path: str, plan: dict, *, commit: str) -> str:
    """The bash script executed on the instance."""
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"mkdir -p {REMOTE}\n"
        f"rm -f {REMOTE}/suite.exit\n"
        f"trap 'code=$?; printf \"%s\\n\" \"$code\" > {REMOTE}/suite.exit' EXIT\n"
        f"{gpu_check_command(plan)}\n"
        f"cd {REMOTE}\n"
        "tar --no-same-owner -xzf ~/bumble_src.tar.gz -C .\n"
        "if ! python3.12 -c 'import ensurepip, venv' >/dev/null 2>&1 "
        "|| [[ ! -f /usr/include/python3.12/Python.h ]] "
        "|| ! command -v g++ >/dev/null 2>&1 || ! command -v git >/dev/null 2>&1; then\n"
        "  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
        "python3.12 python3.12-venv python3.12-dev gcc g++ git\n"
        "fi\n"
        "git config --global --add safe.directory '*'\n"
        f"test \"$(git rev-parse HEAD)\" = {shlex.quote(commit)}\n"
        f"if ! {PYTHON} -c 'import torch, flash_attn, liger_kernel' >/dev/null 2>&1; then\n"
        f"  rm -rf {Path(PYTHON).parent.parent}\n"
        f"  bash {INSTALLER}\n"
        "fi\n"
        f"{PYTHON} -u development/runner/run_suite.py {shlex.quote(plan_rel_path)}\n"
    )


def _ssh_options() -> list[str]:
    return ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=20",
            "-o", "TCPKeepAlive=yes"]


def _ssh_base(host: str, port: int, key_path: str) -> list[str]:
    options = _ssh_options()
    key = str(Path(key_path).expanduser())
    if Path(key).is_file():
        options += ["-i", key]
    return ["ssh", *options, "-p", str(port), f"root@{host}"]


def _scp_to(local: Path, remote: str, host: str, port: int, key_path: str) -> None:
    options = [*_ssh_options(), "-P", str(port)]
    key = str(Path(key_path).expanduser())
    if Path(key).is_file():
        options += ["-i", key]
    subprocess.run(["scp", *options, str(local), f"root@{host}:{remote}"], check=True)


def wait_for_ssh(client: VastClient, instance_id: int, key_path: str, *, timeout_s: float = 900.0,
                 poll_s: float = 10.0, sleep: Callable[[float], None] = time.sleep) -> tuple[str, int]:
    """Poll Vast.ai until the instance runs and SSH answers."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        instance = client.get_instance(instance_id)
        if instance and instance.get("actual_status") == "running":
            host, port = instance.get("ssh_host"), instance.get("ssh_port")
            if host and port:
                probe = subprocess.run([*_ssh_base(str(host), int(port), key_path), "true"],
                                       capture_output=True, check=False)
                if probe.returncode == 0:
                    return str(host), int(port)
        sleep(poll_s)
    raise TimeoutError(f"Instance {instance_id} SSH did not become ready within {timeout_s}s")


def poll_remote_suite(host: str, port: int, key_path: str, *, timeout_s: float, poll_s: float = 60.0,
                      run_cmd: Callable = subprocess.run, sleep: Callable[[float], None] = time.sleep,
                      monotonic: Callable[[], float] = time.monotonic) -> int:
    """Stream the remote log until the suite exits, dies or times out. Survives SSH drops."""
    ssh = _ssh_base(host, port, key_path)
    deadline = monotonic() + timeout_s
    offset = 0
    while True:
        probe = (
            "size=0; [ -f ~/bumble_suite.log ] && size=$(wc -c < ~/bumble_suite.log); "
            'printf "SIZE:%s\\n" "$size"; '
            f"if [ -f {REMOTE}/suite.exit ]; then printf \"STATUS:EXIT:%s\\n\" \"$(cat {REMOTE}/suite.exit)\"; "
            'elif [ -f ~/bumble_suite.pid ] && kill -0 "$(cat ~/bumble_suite.pid)" 2>/dev/null; then '
            'printf "STATUS:RUNNING\\n"; else printf "STATUS:DEAD\\n"; fi; '
            f'if [ "$size" -gt {offset} ]; then tail -c +{offset + 1} ~/bumble_suite.log; fi'
        )
        try:
            proc = run_cmd([*ssh, probe], capture_output=True, text=True, timeout=60, check=False)
        except subprocess.TimeoutExpired:
            print("WARNING: SSH poll timed out; retrying...", flush=True)
            proc = None
        if proc is not None and proc.returncode == 0:
            lines = proc.stdout.splitlines(keepends=True)
            status = ""
            start = 0
            if len(lines) >= 2 and lines[0].startswith("SIZE:") and lines[1].startswith("STATUS:"):
                try:
                    offset = int(lines[0].split(":", 1)[1].strip())
                except ValueError:
                    pass
                status, start = lines[1].strip(), 2
            chunk = "".join(lines[start:])
            if chunk:
                print(chunk, end="", flush=True)
            if status.startswith("STATUS:EXIT:"):
                try:
                    return int(status.split(":", 2)[2].strip())
                except ValueError:
                    return 1
            if status == "STATUS:DEAD":
                print("WARNING: remote suite died without writing suite.exit", flush=True)
                return 1
        elif proc is not None:
            error = (proc.stderr or "").strip().splitlines()
            print(f"WARNING: SSH poll failed ({error[-1] if error else proc.returncode}); retrying...",
                  flush=True)
        remaining = deadline - monotonic()
        if remaining <= 0:
            print(f"WARNING: suite timed out after {timeout_s:.0f}s; downloading and destroying", flush=True)
            return 124
        sleep(min(poll_s, remaining))


def download_excludes(skip_checkpoints: bool) -> list[str]:
    """Rolling recovery states, compiler caches and staging files are never downloaded."""
    excludes = ["latest.pt", "compiler_cache", ".checkpoint-*", "*.tmp"]
    if skip_checkpoints:
        excludes.append("*.pt")
    return excludes


def download_suite_outputs(host: str, port: int, key_path: str, suite: str, runs_dir: Path, *,
                           skip_checkpoints: bool = False) -> Path:
    """Stream runs/<suite> back over SSH. Hard-linked checkpoint roles arrive once."""
    dest = runs_dir / suite
    ssh = _ssh_base(host, port, key_path)
    remote_dir = f"{REMOTE}/runs/{shlex.quote(suite)}"
    if subprocess.run([*ssh, f"test -d {remote_dir}"], check=False).returncode != 0:
        print(f"WARNING: remote {remote_dir} does not exist; nothing to download")
        return dest
    runs_dir.mkdir(parents=True, exist_ok=True)
    excludes = " ".join(f"--exclude={shlex.quote(e)}" for e in download_excludes(skip_checkpoints))
    remote_tar = f"tar -czf - {excludes} -C {REMOTE}/runs {shlex.quote(suite)}"
    proc = subprocess.Popen([*ssh, remote_tar], stdout=subprocess.PIPE)
    assert proc.stdout is not None
    subprocess.run(["tar", "-xzf", "-", "-C", str(runs_dir)], stdin=proc.stdout, check=True)
    proc.stdout.close()
    if proc.wait() != 0:
        raise RuntimeError("Remote tar stream failed")
    return dest


def run_suite_on_vast(plan_path: Path, *, settings: Mapping[str, str], offer_id: int | None = None,
                      max_price: float | None = None, disk_gb: int | None = None,
                      keep_instance: bool = False, dry_run: bool = False, allow_dirty: bool = False,
                      skip_checkpoints: bool = False, client: VastClient | None = None,
                      repo_root: Path = ROOT, runs_dir: Path | None = None,
                      remote_runner: Callable | None = None) -> int:
    """Validate the plan locally, rent one RTX 3090, run the suite, download, destroy."""
    runs_dir = repo_root / "runs" if runs_dir is None else runs_dir
    plan = run_suite.load_plan(plan_path)
    suite = plan["suite"]
    problems = run_suite.dry_run(plan, runs_dir / suite)
    if problems:
        for problem in problems:
            print("PROBLEM:", problem)
        return 1
    rel_plan = str(plan_path.resolve().relative_to(repo_root.resolve()))
    disk = disk_gb if disk_gb is not None else max(int(settings["VAST_DISK_GB"]), int(plan.get("disk_gb", 0)))
    query = offer_search_query(settings, max_price=max_price, disk_gb=disk)
    if dry_run:
        print("dry run: OK")
        print("vast search query:", json.dumps(query))
        print("vast settings:", json.dumps(public_vast_settings(settings)))
        return 0
    client = client or VastClient(settings["VAST_API_KEY"])
    with tempfile.TemporaryDirectory() as tmp:
        tar_path = Path(tmp) / "src.tar.gz"
        commit = export_clone(repo_root, tar_path, allow_dirty=allow_dirty)
        chosen = None
        if offer_id is None:
            offers = client.search_offers(query)
            if not offers:
                raise RuntimeError(f"No Vast.ai RTX 3090 offers match: {query}")
            chosen = offers[0]
            offer_id = int(chosen["id"])
        instance_id = client.create_instance(offer_id, image=settings["VAST_IMAGE"], disk_gb=disk,
                                             label=f"bumble-{suite}")
        print(f"Created Vast.ai instance {instance_id} from offer {offer_id}", flush=True)
        exit_code = 1
        try:
            if remote_runner is not None:
                exit_code = remote_runner(client, instance_id, tar_path, rel_plan, commit, plan, runs_dir)
            else:
                key = settings["VAST_SSH_KEY_PATH"]
                host, port = wait_for_ssh(client, instance_id, key)
                _scp_to(tar_path, "~/bumble_src.tar.gz", host, port, key)
                script = Path(tmp) / "remote_run.sh"
                script.write_text(build_remote_script(rel_plan, plan, commit=commit))
                _scp_to(script, "~/remote_run.sh", host, port, key)
                subprocess.run([*_ssh_base(host, port, key),
                                "rm -f ~/bumble_suite.log ~/bumble_suite.pid && nohup bash ~/remote_run.sh "
                                "> ~/bumble_suite.log 2>&1 < /dev/null & echo $! > ~/bumble_suite.pid"],
                               check=True)
                exit_code = poll_remote_suite(host, port, key,
                                              timeout_s=(int(plan.get("timeout_minutes", 360)) + 45) * 60)
                if exit_code != run_suite.WRONG_GPU_EXIT:
                    for attempt in range(3):
                        try:
                            download_suite_outputs(host, port, key, suite, runs_dir,
                                                   skip_checkpoints=skip_checkpoints)
                            break
                        except (subprocess.CalledProcessError, RuntimeError) as exc:
                            if attempt == 2:
                                print(f"WARNING: failed to download outputs ({exc})", flush=True)
                            else:
                                time.sleep(10)
                    log = subprocess.run([*_ssh_base(host, port, key), "cat ~/bumble_suite.log 2>/dev/null || true"],
                                         capture_output=True, text=True, check=False)
                    if log.returncode == 0 and log.stdout:
                        (runs_dir / suite).mkdir(parents=True, exist_ok=True)
                        (runs_dir / suite / "remote_suite.log").write_text(log.stdout)
            if exit_code == run_suite.WRONG_GPU_EXIT:
                print(f"wrong GPU on offer {offer_id}; nothing written to {runs_dir / suite}", flush=True)
                return exit_code
            out = runs_dir / suite
            out.mkdir(parents=True, exist_ok=True)
            (out / "vast_suite.json").write_text(json.dumps({
                "suite": suite, "instance_id": instance_id, "offer_id": offer_id, "offer": chosen,
                "settings": public_vast_settings(settings), "commit": commit, "exit_code": exit_code,
            }, indent=2) + "\n")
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
                            print(f"WARNING: could not destroy instance {instance_id}: {exc}. "
                                  "Destroy it from the Vast.ai console.", flush=True)
                        else:
                            time.sleep(5)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    search = sub.add_parser("search", help="List verified single RTX 3090 offers")
    search.add_argument("--max-price", type=float)
    search.add_argument("--disk-gb", type=int)
    run = sub.add_parser("run-suite", help="Run a suite plan on one rented RTX 3090")
    run.add_argument("plan", type=Path)
    run.add_argument("--offer-id", type=int)
    run.add_argument("--max-price", type=float)
    run.add_argument("--disk-gb", type=int)
    run.add_argument("--keep-instance", action="store_true")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--allow-dirty", action="store_true")
    run.add_argument("--skip-checkpoints", action="store_true",
                     help="Do not download checkpoints (they are lost when the instance is destroyed)")
    sub.add_parser("instances", help="List active instances")
    download = sub.add_parser("download", help="Download runs/<suite> from a kept instance")
    download.add_argument("--instance-id", type=int, required=True)
    download.add_argument("--suite", required=True)
    download.add_argument("--skip-checkpoints", action="store_true")
    destroy = sub.add_parser("destroy", help="Destroy an instance")
    destroy.add_argument("--instance-id", type=int, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_vast_settings(ROOT / ".env", os.environ)
    if args.command == "run-suite":
        return run_suite_on_vast(args.plan, settings=settings, offer_id=args.offer_id,
                                 max_price=args.max_price, disk_gb=args.disk_gb,
                                 keep_instance=args.keep_instance, dry_run=args.dry_run,
                                 allow_dirty=args.allow_dirty, skip_checkpoints=args.skip_checkpoints)
    client = VastClient(settings["VAST_API_KEY"])
    if args.command == "search":
        print(format_offers_table(client.search_offers(
            offer_search_query(settings, max_price=args.max_price, disk_gb=args.disk_gb))))
        return 0
    if args.command == "instances":
        for inst in client.list_instances():
            print(f"{inst.get('id')}  {inst.get('gpu_name')}  {inst.get('actual_status')}  "
                  f"{inst.get('ssh_host')}:{inst.get('ssh_port')}  {inst.get('label', '')}")
        return 0
    if args.command == "download":
        inst = client.get_instance(args.instance_id)
        if not inst:
            raise RuntimeError(f"Instance {args.instance_id} not found")
        download_suite_outputs(str(inst["ssh_host"]), int(inst["ssh_port"]), settings["VAST_SSH_KEY_PATH"],
                               args.suite, ROOT / "runs", skip_checkpoints=args.skip_checkpoints)
        return 0
    if args.command == "destroy":
        client.destroy_instance(args.instance_id)
        print(f"Destroyed instance {args.instance_id}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
