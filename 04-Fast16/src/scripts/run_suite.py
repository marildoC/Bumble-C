"""Run a prepared experiment suite sequentially on one GPU.

A suite is a JSON plan of steps: ``scripts/profile.sh`` runs, ``scripts/microbench.py``
runs and ``unittest`` runs (whose output is stored). A step may ``require``
earlier steps; it is skipped unless all of them succeeded. Running every arm of a comparison in one
process on one GPU removes the GPU-to-GPU spread seen between separate Modal
containers (ledger notes, 2026-12-04).

Protocol:

1. Check the GPU model and power limit against the plan. On a mismatch, stop
   before running anything (exit code 3); the user restarts the suite.
2. Let the idle GPU settle for ``baseline_wait_s`` and record its temperature as
   the baseline for this GPU.
3. Before each step: check that the GPU UUID has not changed, then wait (polling,
   capped) until the temperature is back within ``tolerance_c`` of the baseline.
   Temperatures are only read, never controlled: no clock or power changes.
4. Run the step in a fresh output directory with a cold compiler cache, and
   record times, temperatures and the exit code in ``suite.json``.

Usage:

  python scripts/run_suite.py experiments/suites/<plan>.json --data-dir DATA --dry-run
  python scripts/run_suite.py experiments/suites/<plan>.json --data-dir DATA
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

WRONG_GPU_EXIT = 3
GPU_CHANGED_EXIT = 4
STEP_FAILED_EXIT = 5

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
KINDS = ("profile", "microbench", "unittest", "script")
# scripts/profile.sh variables a profile step may set.
PROFILE_ENV_KEYS = (
    "PROFILE_MODE",
    "MAX_STEPS",
    "FORCE_CANDIDATES",
    "EVAL_INTERVAL",
    "SAVE_INTERVAL",
    "PROFILE_SKIP_STEPS",
    "TRACE_START",
    "TRACE_STEPS",
    "EXTRA_ARGS",
    "TORCH_LOGS",
    "TORCH_COMPILE_DEBUG",
    "SPLIT_COMPILE",
    "LIGER_CHUNK_MEM_CONST",
    "SAMPLED_FP32_WEIGHT",
    "MLP_BACKEND",
    "ROPE_IMPL",
    "ATTN_SINK_ROWSUM",
    "QKV_BACKEND",
    "NORM_BACKEND",
    "MUON_BUCKETS",
    "TORCHINDUCTOR_COMPILE_THREADS",
    "TARGET_VAL_LOSS",
    "STOP_ON_TARGET",
    "COMPILED_EVAL",
    "DTYPE",
    "FP16_ACCUM",
    "FP16_ACCUM_MODE",
    "GRAD_SCALER_INIT_SCALE",
    "LIGER_FP16_MODE",
    "EVAL_DTYPE",
    "MUON_LR",
    "ADAMW_LR",
    "LR_DECAY_START_STEP",
    "LR_DECAY_END_STEP",
    "N_LAYERS",
    "D_FF",
    "PLE_DIM",
    "ATTENTION_PATTERN",
)
# Track C launcher variables and the train.py flags they add (scripts/profile.sh).
SWITCH_FLAGS = {
    "SPLIT_COMPILE": "--split-compile",
    "SAMPLED_FP32_WEIGHT": "--sampled-fp32-weight",
    "STOP_ON_TARGET": "--stop-on-target",
    "COMPILED_EVAL": "--compiled-eval",
    "FP16_ACCUM": "--fp16-accum",
}
VALUE_FLAGS = {
    "LIGER_CHUNK_MEM_CONST": "--liger-chunk-mem-const",
    "MLP_BACKEND": "--mlp-backend",
    "ROPE_IMPL": "--rope-impl",
    "ATTN_SINK_ROWSUM": "--attn-sink-rowsum",
    "QKV_BACKEND": "--qkv-backend",
    "NORM_BACKEND": "--norm-backend",
    "MUON_BUCKETS": "--muon-buckets",
    "TARGET_VAL_LOSS": "--target-val-loss",
    "DTYPE": "--dtype",
    "FP16_ACCUM_MODE": "--fp16-accum-mode",
    "GRAD_SCALER_INIT_SCALE": "--grad-scaler-init-scale",
    "LIGER_FP16_MODE": "--liger-fp16-mode",
    "EVAL_DTYPE": "--eval-dtype",
    "MUON_LR": "--muon-lr",
    "ADAMW_LR": "--lr",
    "LR_DECAY_START_STEP": "--lr-decay-start-step",
    "LR_DECAY_END_STEP": "--lr-decay-end-step",
    "N_LAYERS": "--n-layers",
    "D_FF": "--d-ff",
    "PLE_DIM": "--ple-dim",
    "ATTENTION_PATTERN": "--attention-pattern",
}
GPU_QUERY = "name,uuid,power.limit,temperature.gpu"


class PlanError(ValueError):
    """The suite plan is invalid."""


def load_plan(path: Path) -> dict:
    plan = json.loads(Path(path).read_text())
    validate_plan(plan)
    return plan


def validate_plan(plan: dict) -> None:
    """Raise PlanError unless the plan is complete and unambiguous."""
    for key in ("suite", "gpu", "baseline_wait_s", "cooldown", "steps"):
        if key not in plan:
            raise PlanError(f"plan is missing {key!r}")
    if not NAME.fullmatch(plan["suite"]):
        raise PlanError(f"invalid suite name {plan['suite']!r}")
    gpu = plan["gpu"]
    if not isinstance(gpu.get("name"), str) or not gpu["name"]:
        raise PlanError("gpu.name must be the exact nvidia-smi product name")
    has_exact = "power_limit_w" in gpu
    has_min = "power_limit_min_w" in gpu
    if not has_exact and not has_min:
        raise PlanError("gpu must specify power_limit_w or power_limit_min_w")
    if has_exact and not isinstance(gpu.get("power_limit_w"), (int, float)):
        raise PlanError("gpu.power_limit_w must be a number")
    if has_min:
        if not isinstance(gpu.get("power_limit_min_w"), (int, float)):
            raise PlanError("gpu.power_limit_min_w must be a number")
        if "power_limit_max_w" in gpu:
            if not isinstance(gpu["power_limit_max_w"], (int, float)):
                raise PlanError("gpu.power_limit_max_w must be a number")
            if gpu["power_limit_max_w"] < gpu["power_limit_min_w"]:
                raise PlanError("gpu.power_limit_max_w must be >= power_limit_min_w")
    modal = plan.get("modal", {})
    if set(modal) - {"gpu", "cloud"} or not all(
        isinstance(value, str) for value in modal.values()
    ):
        raise PlanError("modal may only set string gpu and cloud options")
    if plan["baseline_wait_s"] < 0:
        raise PlanError("baseline_wait_s must be non-negative")
    cooldown = plan["cooldown"]
    for key in ("tolerance_c", "max_wait_s", "poll_s"):
        if not isinstance(cooldown.get(key), (int, float)) or cooldown[key] < 0:
            raise PlanError(f"cooldown.{key} must be a non-negative number")
    if cooldown["poll_s"] <= 0:
        raise PlanError("cooldown.poll_s must be positive")
    has_pw = "plateau_window_s" in cooldown
    has_pd = "plateau_delta_c" in cooldown
    if has_pw != has_pd:
        raise PlanError(
            "cooldown.plateau_window_s and cooldown.plateau_delta_c must be set together"
        )
    if has_pw:
        pw = cooldown["plateau_window_s"]
        pd = cooldown["plateau_delta_c"]
        if not isinstance(pw, (int, float)) or isinstance(pw, bool) or pw <= 0:
            raise PlanError("cooldown.plateau_window_s must be a positive number")
        if not isinstance(pd, (int, float)) or isinstance(pd, bool) or pd < 0:
            raise PlanError("cooldown.plateau_delta_c must be a non-negative number")
    if "keep_compiler_cache" in plan and not isinstance(
        plan["keep_compiler_cache"], bool
    ):
        raise PlanError("keep_compiler_cache must be a boolean")
    if "disk_gb" in plan:
        disk = plan["disk_gb"]
        if not isinstance(disk, int) or isinstance(disk, bool) or disk <= 0:
            raise PlanError("disk_gb must be a positive integer")
    steps = plan["steps"]
    if not steps:
        raise PlanError("plan has no steps")
    names = [step.get("name", "") for step in steps]
    if len(set(names)) != len(names):
        raise PlanError("step names must be unique")
    for index, step in enumerate(steps):
        validate_step(step)
        for required in step.get("requires", []):
            if required not in names[:index]:
                raise PlanError(
                    f"{step['name']}: requires {required!r}, not an earlier step"
                )


def validate_step(step: dict) -> None:
    name = step.get("name", "")
    if not NAME.fullmatch(name):
        raise PlanError(f"invalid step name {name!r}")
    kind = step.get("kind")
    if kind not in KINDS:
        raise PlanError(f"{name}: kind must be one of {KINDS}")
    if "skip_cooldown" in step and not isinstance(step["skip_cooldown"], bool):
        raise PlanError(f"{name}: skip_cooldown must be a boolean")
    if kind == "profile":
        if "data_dir" in step:
            dd = step["data_dir"]
            if not isinstance(dd, str) or not dd.strip():
                raise PlanError(f"{name}: data_dir must be a non-empty string")
        env = step.get("env", {})
        unknown = set(env) - set(PROFILE_ENV_KEYS)
        if unknown:
            raise PlanError(f"{name}: unknown profile.sh variables {sorted(unknown)}")
        if not all(isinstance(value, str) for value in env.values()):
            raise PlanError(f"{name}: env values must be strings")
    elif kind == "script":
        script_rel = step.get("script")
        if not isinstance(script_rel, str) or not script_rel:
            raise PlanError(f"{name}: script step requires a non-empty 'script' path")
        rel_path = Path(script_rel)
        if (
            rel_path.is_absolute()
            or ".." in rel_path.parts
            or not script_rel.startswith("scripts/")
            or not script_rel.endswith(".py")
        ):
            raise PlanError(
                f"{name}: script must be a relative scripts/*.py path, got {script_rel!r}"
            )
        if not (ROOT / rel_path).is_file():
            raise PlanError(f"{name}: script not found: {script_rel}")
        args = step.get("args", [])
        if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            raise PlanError(f"{name}: args must be a list of strings")
    else:
        args = step.get("args", [])
        if not all(isinstance(arg, str) for arg in args):
            raise PlanError(f"{name}: args must be strings")
        if "--out" in args:
            raise PlanError(f"{name}: --out is set by the suite runner")
        if kind == "unittest" and not args:
            raise PlanError(f"{name}: unittest steps need arguments")


def parse_gpu_query(line: str) -> dict:
    """Parse one ``nvidia-smi --query-gpu=GPU_QUERY --format=csv,noheader,nounits`` line."""
    fields = [field.strip() for field in line.strip().split(",")]
    if len(fields) != 4:
        raise ValueError(f"unexpected nvidia-smi output: {line!r}")
    name, uuid, power, temperature = fields
    return {
        "name": name,
        "uuid": uuid,
        "power_limit_w": float(power),
        "temperature_c": float(temperature),
    }


def query_gpu(index: int = 0) -> dict:
    output = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            str(index),
            f"--query-gpu={GPU_QUERY}",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return parse_gpu_query(output.splitlines()[0])


def gpu_mismatch(expected: dict, actual: dict) -> str | None:
    """Reason why ``actual`` is not the GPU the plan expects, or None."""
    if actual["name"] != expected["name"]:
        return f"GPU model {actual['name']!r}, plan expects {expected['name']!r}"
    if "power_limit_w" in expected:
        if abs(actual["power_limit_w"] - expected["power_limit_w"]) > 0.5:
            return (
                f"power limit {actual['power_limit_w']} W, "
                f"plan expects {expected['power_limit_w']} W"
            )
        return None
    min_w = expected["power_limit_min_w"]
    max_w = expected.get("power_limit_max_w")
    if actual["power_limit_w"] < min_w - 0.5 or (
        max_w is not None and actual["power_limit_w"] > max_w + 0.5
    ):
        bound = f"{min_w}–{max_w} W" if max_w is not None else f">= {min_w} W"
        return f"power limit {actual['power_limit_w']} W, plan expects {bound}"
    return None


def wait_for_baseline(
    baseline_c: float,
    cooldown: dict,
    read_temperature: Callable[[], float],
    sleep: Callable[[float], None],
) -> dict:
    """Poll until temperature reaches baseline+tolerance, optionally stopping on plateau."""
    waited = 0.0
    temperature = read_temperature()
    limit = baseline_c + cooldown["tolerance_c"]
    plateau_window = cooldown.get("plateau_window_s")
    if plateau_window is None:
        while temperature > limit and waited < cooldown["max_wait_s"]:
            step = min(cooldown["poll_s"], cooldown["max_wait_s"] - waited)
            sleep(step)
            waited += step
            temperature = read_temperature()
        return {
            "start_temperature_c": temperature,
            "cooldown_waited_s": waited,
            "cooldown_reached": temperature <= limit,
        }

    plateau_delta = cooldown["plateau_delta_c"]
    samples: list[tuple[float, float]] = [(0.0, temperature)]
    if temperature <= limit:
        return {
            "start_temperature_c": temperature,
            "cooldown_waited_s": 0.0,
            "cooldown_reached": True,
            "cooldown_stabilized": True,
            "cooldown_reason": "baseline",
        }
    while waited < cooldown["max_wait_s"]:
        step = min(cooldown["poll_s"], cooldown["max_wait_s"] - waited)
        sleep(step)
        waited += step
        temperature = read_temperature()
        samples.append((waited, temperature))
        if temperature <= limit:
            return {
                "start_temperature_c": temperature,
                "cooldown_waited_s": waited,
                "cooldown_reached": True,
                "cooldown_stabilized": True,
                "cooldown_reason": "baseline",
            }
        if waited >= plateau_window:
            cutoff = waited - plateau_window
            older = [temp for t, temp in samples if t <= cutoff]
            if older and (older[-1] - temperature) <= plateau_delta:
                return {
                    "start_temperature_c": temperature,
                    "cooldown_waited_s": waited,
                    "cooldown_reached": False,
                    "cooldown_stabilized": True,
                    "cooldown_reason": "plateau",
                }
    return {
        "start_temperature_c": temperature,
        "cooldown_waited_s": waited,
        "cooldown_reached": False,
        "cooldown_stabilized": False,
        "cooldown_reason": "timeout",
    }


def smoke_extra_args(data_dir: Path) -> str:
    """Geometry/budget flags of synthetic smoke data (empty for a real corpus)."""
    path = Path(data_dir) / "smoke_args.txt"
    return path.read_text().strip() if path.is_file() else ""


def profile_environment(step: dict, data_dir: Path, out_dir: Path) -> dict:
    """Variables for scripts/profile.sh: step settings, paths and a cold cache."""
    env = dict(step.get("env", {}))
    smoke = smoke_extra_args(data_dir)
    env["EXTRA_ARGS"] = f"{smoke} {env.get('EXTRA_ARGS', '')}".strip()
    env.update(
        OUT_DIR=str(out_dir),
        DATA_DIR=str(data_dir),
        PYTHON=sys.executable,
        COMPILE_CACHE="cold",
    )
    return env


def microbench_command(step: dict, out_dir: Path) -> list[str]:
    return [
        sys.executable,
        "scripts/microbench.py",
        *step.get("args", []),
        "--out",
        str(out_dir / "microbench.json"),
    ]


def unittest_command(step: dict) -> list[str]:
    # faulthandler: a crash in native code (exit -11) still logs the Python stack.
    return [sys.executable, "-X", "faulthandler", "-m", "unittest", *step["args"]]


def script_command(step: dict, suite_dir: Path, out_dir: Path) -> list[str]:
    args = [
        arg.replace("{suite_dir}", str(suite_dir)).replace("{step_dir}", str(out_dir))
        for arg in step.get("args", [])
    ]
    return [sys.executable, "-u", step["script"], *args]


def train_argv_for_step(step: dict, data_dir: str = "unused") -> list[str]:
    """train.py flags a profile step produces (for dry-run validation)."""
    env = step.get("env", {})
    argv = ["--data-dir", data_dir]
    argv += ["--profile", env.get("PROFILE_MODE", "sync")]
    argv += ["--max-steps", env.get("MAX_STEPS", "60")]
    argv += ["--force-candidates", env.get("FORCE_CANDIDATES", "-1")]
    for variable, flag in SWITCH_FLAGS.items():
        if env.get(variable) == "1":
            argv.append(flag)
    for variable, flag in VALUE_FLAGS.items():
        if env.get(variable):
            argv += [flag, env[variable]]
    argv += shlex.split(env.get("EXTRA_ARGS", ""))
    return argv


def run_step_process(step: dict, data_dir: Path, out_dir: Path) -> int:
    """Run one step in a subprocess (stdout/stderr pass through)."""
    if step["kind"] == "profile":
        step_data_dir = Path(step["data_dir"]) if "data_dir" in step else data_dir
        env = {**os.environ, **profile_environment(step, step_data_dir, out_dir)}
        command = ["bash", "scripts/profile.sh"]
    elif step["kind"] == "microbench":
        out_dir.mkdir(parents=True)
        env = dict(os.environ)
        command = microbench_command(step, out_dir)
    elif step["kind"] == "script":
        out_dir.mkdir(parents=True)
        command = script_command(step, out_dir.parent, out_dir)
        print("+", " ".join(command), flush=True)
        with (out_dir / "script.log").open("w") as log:
            proc = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
            proc.stdout.close()
            return proc.wait()
    else:
        out_dir.mkdir(parents=True)
        command = unittest_command(step)
        print("+", " ".join(command), flush=True)
        with (out_dir / "unittest.log").open("w") as log:
            result = subprocess.run(
                command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False
            )
        print((out_dir / "unittest.log").read_text()[-3000:], flush=True)
        return result.returncode
    print("+", " ".join(command), flush=True)
    return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode


def cleanup_step_cache(step_dir: Path) -> bool:
    """Remove per-step Inductor/Triton cold cache after completion to bound disk use."""
    cache_dir = step_dir / "compiler_cache"
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
        return True
    return False


def write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)


def run_suite(
    plan: dict,
    suite_dir: Path,
    data_dir: Path,
    *,
    read_gpu: Callable[[], dict] = query_gpu,
    run_step: Callable[[dict, Path, Path], int] = run_step_process,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.time,
    on_step_done: Callable[[Path], None] | None = None,
) -> tuple[int, dict]:
    """Run every step of ``plan``; return (exit code, suite record).

    On a wrong GPU nothing is written to ``suite_dir`` so that the same suite
    can be restarted unchanged.
    """
    record = {
        "suite": plan["suite"],
        "plan": plan,
        "started_unix": now(),
        "status": "running",
        "steps": [],
    }
    gpu = read_gpu()
    record["gpu"] = gpu
    reason = gpu_mismatch(plan["gpu"], gpu)
    if reason is not None:
        record.update(status="wrong_gpu", reason=reason, ended_unix=now())
        return WRONG_GPU_EXIT, record

    suite_dir.mkdir(parents=True, exist_ok=False)
    write_json(suite_dir / "suite.json", record)
    sleep(plan["baseline_wait_s"])
    record["baseline_temperature_c"] = read_gpu()["temperature_c"]
    record["baseline_wait_s"] = plan["baseline_wait_s"]
    write_json(suite_dir / "suite.json", record)

    exit_code = 0
    succeeded = set()
    for step in plan["steps"]:
        missing = [name for name in step.get("requires", []) if name not in succeeded]
        if missing:
            record["steps"].append(
                {
                    "name": step["name"],
                    "kind": step["kind"],
                    "status": "skipped",
                    "reason": f"required steps did not succeed: {missing}",
                }
            )
            write_json(suite_dir / "suite.json", record)
            exit_code = STEP_FAILED_EXIT
            continue
        current = read_gpu()
        if current["uuid"] != gpu["uuid"]:
            record.update(
                status="gpu_changed",
                reason=f"GPU UUID changed to {current['uuid']}",
                ended_unix=now(),
            )
            write_json(suite_dir / "suite.json", record)
            return GPU_CHANGED_EXIT, record
        entry = {"name": step["name"], "kind": step["kind"]}
        if step.get("skip_cooldown", False):
            entry.update(
                start_temperature_c=current["temperature_c"],
                cooldown_waited_s=0.0,
                cooldown_reached=True,
                cooldown_reason="skipped",
            )
        else:
            entry.update(
                wait_for_baseline(
                    record["baseline_temperature_c"],
                    plan["cooldown"],
                    lambda: read_gpu()["temperature_c"],
                    sleep,
                )
            )
        entry["started_unix"] = now()
        step_data_dir = Path(step["data_dir"]) if "data_dir" in step else data_dir
        code = run_step(step, step_data_dir, suite_dir / step["name"])
        if step["kind"] == "profile" and not plan.get("keep_compiler_cache", False):
            cleanup_step_cache(suite_dir / step["name"])
        end = read_gpu()
        entry.update(
            status="succeeded" if code == 0 else "failed",
            ended_unix=now(),
            exit_code=code,
            end_temperature_c=end["temperature_c"],
            uuid=end["uuid"],
        )
        if code == 0:
            succeeded.add(step["name"])
        record["steps"].append(entry)
        write_json(suite_dir / "suite.json", record)
        if on_step_done is not None:
            on_step_done(suite_dir / step["name"])
        if code != 0:
            exit_code = STEP_FAILED_EXIT
    record.update(
        status="completed" if exit_code == 0 else "completed_with_failures",
        ended_unix=now(),
    )
    write_json(suite_dir / "suite.json", record)
    return exit_code, record


def dry_run(plan: dict, suite_dir: Path, data_dir: Path) -> list[str]:
    """Problems found without a GPU: existing outputs and invalid train.py flags."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from check_starter import parser_defaults

    problems = []
    if suite_dir.exists():
        problems.append(f"{suite_dir} exists; use a fresh suite name")
    for step in plan["steps"]:
        if step["kind"] == "unittest":
            print(f"[{step['name']}] {' '.join(unittest_command(step))}")
            continue
        if step["kind"] == "script":
            step_dir = suite_dir / step["name"]
            if not (ROOT / step["script"]).is_file():
                problems.append(f"{step['name']}: script not found: {step['script']}")
            print(
                f"[{step['name']}] {' '.join(script_command(step, suite_dir, step_dir))}"
            )
            continue
        if step["kind"] == "microbench":
            command = microbench_command(step, suite_dir / step["name"])
            print(f"[{step['name']}] {' '.join(command)}")
            sys.path.insert(0, str(ROOT / "scripts"))
            from microbench import parse_args as microbench_args

            try:
                microbench_args([*step.get("args", []), "--out", "unused.json"])
            except SystemExit:
                problems.append(f"{step['name']}: microbench rejects {step['args']}")
            continue
        step_data_dir = Path(step["data_dir"]) if "data_dir" in step else data_dir
        env = profile_environment(step, step_data_dir, suite_dir / step["name"])
        print(f"[{step['name']}] {json.dumps(env, sort_keys=True)}")
        argv = train_argv_for_step({**step, "env": env}, str(step_data_dir))
        try:
            parser_defaults("train.py", argv)
        except SystemExit:
            problems.append(f"{step['name']}: train.py rejects {argv}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("plan", type=Path)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan = load_plan(args.plan)
    suite_dir = args.runs_dir / plan["suite"]
    if args.dry_run:
        problems = dry_run(plan, suite_dir, args.data_dir)
        for problem in problems:
            print("PROBLEM:", problem)
        print("dry run:", "OK" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0
    code, record = run_suite(plan, suite_dir, args.data_dir)
    print(f"suite {plan['suite']}: {record['status']} (exit {code})")
    if code == WRONG_GPU_EXIT:
        print(f"wrong GPU: {record['reason']}. Nothing was run; restart the suite.")
    return code


if __name__ == "__main__":
    sys.exit(main())
