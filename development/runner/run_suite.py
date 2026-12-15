"""Run a prepared development suite sequentially on one GPU.

A suite is a JSON plan of steps run from the repository root: ``unittest`` steps
and ``script`` steps (a Python file under ``development/``). Each step gets a fresh
output directory and its own log. A step may ``require`` earlier steps; it is
skipped unless all of them succeeded. Adapted from the Fast16 development runner.

Protocol:

1. Check the GPU model and power limit against the plan. On a mismatch, stop
   before running anything (exit code 3).
2. Before each step, check that the GPU UUID has not changed (exit code 4).
3. Run the step and record times, temperatures and the exit code in ``suite.json``.

Script arguments may use ``{suite_dir}`` and ``{step_dir}``.

Usage:

  python development/runner/run_suite.py development/<suite>/suites/<plan>.json --dry-run
  python development/runner/run_suite.py development/<suite>/suites/<plan>.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

WRONG_GPU_EXIT = 3
GPU_CHANGED_EXIT = 4
STEP_FAILED_EXIT = 5

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
KINDS = ("unittest", "script")
GPU_QUERY = "name,uuid,power.limit,temperature.gpu"


class PlanError(ValueError):
    """The suite plan is invalid."""


def load_plan(path: Path) -> dict:
    plan = json.loads(Path(path).read_text())
    validate_plan(plan)
    return plan


def validate_plan(plan: dict) -> None:
    """Raise PlanError unless the plan is complete and unambiguous."""
    for key in ("suite", "gpu", "steps"):
        if key not in plan:
            raise PlanError(f"plan is missing {key!r}")
    if not NAME.fullmatch(plan["suite"]):
        raise PlanError(f"invalid suite name {plan['suite']!r}")
    gpu = plan["gpu"]
    if not isinstance(gpu.get("name"), str) or not gpu["name"]:
        raise PlanError("gpu.name must be the exact nvidia-smi product name")
    low, high = gpu.get("power_limit_min_w"), gpu.get("power_limit_max_w")
    if not isinstance(low, (int, float)) or not isinstance(high, (int, float)) or high < low:
        raise PlanError("gpu needs numeric power_limit_min_w <= power_limit_max_w")
    for key in ("disk_gb", "timeout_minutes"):
        value = plan.get(key)
        if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value <= 0):
            raise PlanError(f"{key} must be a positive integer")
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
                raise PlanError(f"{step['name']}: requires {required!r}, not an earlier step")


def validate_step(step: dict) -> None:
    name = step.get("name", "")
    if not NAME.fullmatch(name):
        raise PlanError(f"invalid step name {name!r}")
    kind = step.get("kind")
    if kind not in KINDS:
        raise PlanError(f"{name}: kind must be one of {KINDS}")
    args = step.get("args", [])
    if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
        raise PlanError(f"{name}: args must be a list of strings")
    if kind == "unittest" and not args:
        raise PlanError(f"{name}: unittest steps need arguments")
    if kind == "script":
        script = step.get("script")
        if not isinstance(script, str) or not script:
            raise PlanError(f"{name}: script step requires a non-empty 'script' path")
        rel = Path(script)
        if (rel.is_absolute() or ".." in rel.parts or rel.parts[0] != "development"
                or rel.suffix != ".py"):
            raise PlanError(f"{name}: script must be a relative development/**/*.py path")
        if not (ROOT / rel).is_file():
            raise PlanError(f"{name}: script not found: {script}")


def parse_gpu_query(line: str) -> dict:
    """Parse one ``nvidia-smi --query-gpu=GPU_QUERY --format=csv,noheader,nounits`` line."""
    fields = [field.strip() for field in line.strip().split(",")]
    if len(fields) != 4:
        raise ValueError(f"unexpected nvidia-smi output: {line!r}")
    name, uuid, power, temperature = fields
    return {"name": name, "uuid": uuid, "power_limit_w": float(power),
            "temperature_c": float(temperature)}


def query_gpu(index: int = 0) -> dict:
    output = subprocess.run(
        ["nvidia-smi", "-i", str(index), f"--query-gpu={GPU_QUERY}",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    ).stdout
    return parse_gpu_query(output.splitlines()[0])


def gpu_mismatch(expected: dict, gpu: dict) -> str | None:
    if gpu["name"] != expected["name"]:
        return f"GPU {gpu['name']!r}, plan expects {expected['name']!r}"
    low, high = expected["power_limit_min_w"], expected["power_limit_max_w"]
    if not low - 0.5 <= gpu["power_limit_w"] <= high + 0.5:
        return f"power limit {gpu['power_limit_w']} W outside the planned {low}-{high} W"
    return None


def step_command(step: dict, suite_dir: Path, out_dir: Path) -> list[str]:
    if step["kind"] == "unittest":
        # faulthandler: a crash in native code still logs the Python stack.
        return [sys.executable, "-X", "faulthandler", "-m", "unittest", *step["args"]]
    args = [arg.replace("{suite_dir}", str(suite_dir)).replace("{step_dir}", str(out_dir))
            for arg in step.get("args", [])]
    return [sys.executable, "-u", step["script"], *args]


def run_step_process(step: dict, suite_dir: Path, out_dir: Path) -> int:
    """Run one step in a subprocess, streaming its output to the console and step.log."""
    out_dir.mkdir(parents=True)
    command = step_command(step, suite_dir, out_dir)
    print("+", " ".join(command), flush=True)
    with (out_dir / "step.log").open("w") as log:
        proc = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
        proc.stdout.close()
        return proc.wait()


def write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)


def run_suite(
    plan: dict,
    suite_dir: Path,
    *,
    read_gpu: Callable[[], dict] = query_gpu,
    run_step: Callable[[dict, Path, Path], int] = run_step_process,
    now: Callable[[], float] = time.time,
) -> tuple[int, dict]:
    """Run every step of ``plan``; return (exit code, suite record).

    On a wrong GPU nothing is written to ``suite_dir`` so that the same suite
    can be restarted unchanged.
    """
    record = {"suite": plan["suite"], "plan": plan, "started_unix": now(),
              "status": "running", "steps": []}
    gpu = read_gpu()
    record["gpu"] = gpu
    reason = gpu_mismatch(plan["gpu"], gpu)
    if reason is not None:
        record.update(status="wrong_gpu", reason=reason, ended_unix=now())
        return WRONG_GPU_EXIT, record

    suite_dir.mkdir(parents=True, exist_ok=False)
    write_json(suite_dir / "suite.json", record)
    exit_code = 0
    succeeded = set()
    for step in plan["steps"]:
        missing = [name for name in step.get("requires", []) if name not in succeeded]
        if missing:
            record["steps"].append({"name": step["name"], "kind": step["kind"], "status": "skipped",
                                    "reason": f"required steps did not succeed: {missing}"})
            write_json(suite_dir / "suite.json", record)
            exit_code = STEP_FAILED_EXIT
            continue
        current = read_gpu()
        if current["uuid"] != gpu["uuid"]:
            record.update(status="gpu_changed", reason=f"GPU UUID changed to {current['uuid']}",
                          ended_unix=now())
            write_json(suite_dir / "suite.json", record)
            return GPU_CHANGED_EXIT, record
        entry = {"name": step["name"], "kind": step["kind"], "started_unix": now(),
                 "start_temperature_c": current["temperature_c"]}
        code = run_step(step, suite_dir, suite_dir / step["name"])
        end = read_gpu()
        entry.update(status="succeeded" if code == 0 else "failed", ended_unix=now(),
                     exit_code=code, end_temperature_c=end["temperature_c"], uuid=end["uuid"])
        if code == 0:
            succeeded.add(step["name"])
        else:
            exit_code = STEP_FAILED_EXIT
        record["steps"].append(entry)
        write_json(suite_dir / "suite.json", record)
    record.update(status="completed" if exit_code == 0 else "completed_with_failures",
                  ended_unix=now())
    write_json(suite_dir / "suite.json", record)
    return exit_code, record


def dry_run(plan: dict, suite_dir: Path) -> list[str]:
    """Problems found without a GPU: an existing output directory or a missing script."""
    problems = []
    if suite_dir.exists():
        problems.append(f"{suite_dir} exists; use a fresh suite name")
    for step in plan["steps"]:
        if step["kind"] == "script" and not (ROOT / step["script"]).is_file():
            problems.append(f"{step['name']}: script not found: {step['script']}")
        print(f"[{step['name']}] {' '.join(step_command(step, suite_dir, suite_dir / step['name']))}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("plan", type=Path)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan = load_plan(args.plan)
    suite_dir = args.runs_dir / plan["suite"]
    if args.dry_run:
        problems = dry_run(plan, suite_dir)
        for problem in problems:
            print("PROBLEM:", problem)
        print("dry run:", "OK" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0
    code, record = run_suite(plan, suite_dir)
    print(f"suite {plan['suite']}: {record['status']} (exit {code})")
    if code == WRONG_GPU_EXIT:
        print(f"wrong GPU: {record['reason']}. Nothing was run; restart the suite.")
    return code


if __name__ == "__main__":
    sys.exit(main())
