"""Track C profiling: synchronized region timers and torch.profiler traces.

Modes (selected with ``train.py --profile``):

off
    Every call is a no-op. This is the default, so the reference run is unchanged.
sync
    ``torch.cuda.synchronize()`` at every region boundary, then a monotonic timer.
    Regions become additive and directly comparable ("which part takes the most
    time"), but CPU/GPU overlap is removed. The totals are therefore NOT the
    real end-to-end time of an unprofiled run.
trace
    No extra synchronization. Regions become ``record_function`` ranges, and a
    short window of updates is captured with ``torch.profiler`` (Chrome trace
    plus a kernel table). Use it for the per-kernel split and GPU idle gaps.

Outputs in ``out_dir``: ``profile.jsonl`` (one setup record, then one record per
optimizer update), ``profile_summary.json``, and in trace mode
``trace_steps_<a>-<b>.json`` and ``trace_summary.txt``.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import json
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

MODES = ("off", "sync", "trace")
ENV_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "OMP_NUM_THREADS",
    "TORCHINDUCTOR_COMPILE_THREADS",
    "TORCHINDUCTOR_CACHE_DIR",
    "TRITON_CACHE_DIR",
    "TORCH_LOGS",
    "TORCH_COMPILE_DEBUG",
    "TORCH_COMPILE_DEBUG_DIR",
)
PACKAGES = ("torch", "numpy", "triton", "flash_attn", "liger_kernel")


def process_age_seconds() -> float | None:
    """Seconds since this process was launched (Linux), else None.

    Uses the kernel start time, so interpreter start-up and imports that ran
    before this module was imported are still counted.
    """
    try:
        with open("/proc/self/stat") as stream:
            fields = stream.read().rsplit(")", 1)[1].split()
        start_ticks = int(fields[19])  # field 22 (starttime); fields[0] is field 3
        boottime = time.clock_gettime(time.CLOCK_BOOTTIME)
        return max(0.0, boottime - start_ticks / os.sysconf("SC_CLK_TCK"))
    except (OSError, ValueError, IndexError, AttributeError):
        return None


def launch_monotonic() -> float:
    """time.monotonic() value at process launch (best available estimate)."""
    age = process_age_seconds()
    return time.monotonic() - (age if age is not None else 0.0)


# Set by scripts/modal_profile.py: the container's copy of the source has no .git.
SOURCE_COMMIT_ENV = "MINIPLE_SOURCE_COMMIT"
SOURCE_DIRTY_ENV = "MINIPLE_SOURCE_DIRTY"


def recorded_revision() -> dict:
    """Revision passed in by the launcher (no git checkout), or an empty dict."""
    commit = os.environ.get(SOURCE_COMMIT_ENV)
    if not commit:
        return {}
    dirty = os.environ.get(SOURCE_DIRTY_ENV, "") == "1"
    return {"commit": commit, "dirty": dirty, "source": "launcher"}


def git_revision(root: Path) -> dict:
    """Commit hash and dirty flag of the source tree.

    Without a usable git checkout, the revision recorded by the launcher, else
    an empty dict.
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return recorded_revision()
    return {"commit": commit, "dirty": bool(dirty)}


def package_versions() -> dict:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name.replace("_", "-"))
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def environment_info() -> dict:
    """Hardware/software facts required by the Track C timing rules."""
    info = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "argv": sys.argv,
        "cpu_count": os.cpu_count(),
        "packages": package_versions(),
        "torch_cuda": torch.version.cuda,
        "env": {key: os.environ.get(key) for key in ENV_KEYS},
        "git": git_revision(Path(__file__).resolve().parent),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        info["gpu"] = {
            "name": props.name,
            "uuid": str(getattr(props, "uuid", "")),
            "capability": f"{props.major}.{props.minor}",
            "total_memory_gib": props.total_memory / 2**30,
            "multiprocessors": props.multi_processor_count,
        }
    return info


def summarize(records: list[dict], skip_steps: int) -> dict:
    """Aggregate per-update records.

    ``records`` are step records: ``{"step", "wall_s", "regions": {name: s}}``.
    The first ``skip_steps`` records (compilation, warm-up) are excluded from the
    steady-state statistics and reported separately. ``steady_share`` is the
    region's steady total divided by the steady total wall time. Nested regions
    (for example P1/forward inside P1/update) are each a share of the same total,
    so shares of nested regions must not be added together.
    """
    if skip_steps < 0:
        raise ValueError("skip_steps must be non-negative")
    head, steady = records[:skip_steps], records[skip_steps:]
    steady_wall = sum(r["wall_s"] for r in steady)
    names = sorted({name for r in records for name in r["regions"]})
    regions = {}
    for name in names:
        values = [r["regions"][name] for r in steady if name in r["regions"]]
        regions[name] = {
            "count_all": sum(name in r["regions"] for r in records),
            "total_all_s": sum(r["regions"].get(name, 0.0) for r in records),
            "steady_count": len(values),
            "steady_total_s": sum(values),
            "steady_mean_s": statistics.fmean(values) if values else None,
            "steady_median_s": statistics.median(values) if values else None,
            "steady_max_s": max(values) if values else None,
            "steady_share": sum(values) / steady_wall if steady_wall else None,
        }
    return {
        "steps": len(records),
        "skipped_steps": [r["step"] for r in head],
        "skipped_wall_s": sum(r["wall_s"] for r in head),
        "steady_steps": len(steady),
        "steady_wall_s": steady_wall,
        "steady_mean_step_s": steady_wall / len(steady) if steady else None,
        "regions": regions,
    }


def format_summary(summary: dict) -> str:
    """Human-readable table, regions sorted by steady-state total time."""
    lines = [
        (
            f"updates: {summary['steps']} | skipped (compile/warm-up): "
            f"{summary['skipped_steps']} = {summary['skipped_wall_s']:.2f} s"
        ),
    ]
    if summary["steady_mean_step_s"] is not None:
        lines.append(
            f"steady: {summary['steady_steps']} updates, "
            f"mean {summary['steady_mean_step_s'] * 1e3:.1f} ms/update"
        )
    # "steps": steady updates in which the region ran; "ms/step": mean time per
    # such update (a region can run several times per update, e.g. per microbatch).
    lines.append(f"{'region':28s} {'steps':>6s} {'ms/step':>10s} {'share':>8s}")
    ordered = sorted(
        summary["regions"].items(),
        key=lambda item: item[1]["steady_total_s"],
        reverse=True,
    )
    for name, stats in ordered:
        mean = stats["steady_mean_s"]
        share = stats["steady_share"]
        mean_text = "-" if mean is None else f"{mean * 1e3:.2f}"
        share_text = "-" if share is None else f"{share:.1%}"
        lines.append(
            f"{name:28s} {stats['steady_count']:6d} {mean_text:>10s} {share_text:>8s}"
        )
    return "\n".join(lines)


class Profiler:
    """Named regions with start/stop calls (no re-indentation of legacy code)."""

    def __init__(
        self,
        mode: str = "off",
        out_dir: Path | None = None,
        device: torch.device | str | None = None,
        skip_steps: int = 3,
        trace_start: int = 20,
        trace_steps: int = 5,
    ):
        if mode not in MODES:
            raise ValueError(f"profile mode must be one of {MODES}")
        if mode != "off" and out_dir is None:
            raise ValueError("out_dir is required when profiling is enabled")
        if skip_steps < 0 or trace_start < 1 or trace_steps < 1:
            raise ValueError("invalid profiling step window")
        self.mode = mode
        self.enabled = mode != "off"
        self.out_dir = None if out_dir is None else Path(out_dir)
        self.cuda = device is not None and torch.device(device).type == "cuda"
        self.skip_steps = skip_steps
        self.trace_start = trace_start
        self.trace_steps = trace_steps
        self.records: list[dict] = []
        self._open: dict = {}
        self._pending: dict[str, float] = {}
        self._memory: dict[str, float] = {}
        self._launch = launch_monotonic()
        self._last_mark = time.monotonic()
        self._trace = None
        self._trace_first = None
        self._trace_done = False

    def _sync(self) -> None:
        # Before CUDA is initialized there is nothing to wait for. Syncing anyway
        # would create the CUDA context outside every region (P0/model_build
        # must include it, as in an unprofiled run).
        if self.cuda and torch.cuda.is_initialized():
            torch.cuda.synchronize()

    def _write(self, record: dict) -> None:
        with (self.out_dir / "profile.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")

    def start(self, name: str) -> None:
        if not self.enabled:
            return
        if name in self._open:
            raise RuntimeError(f"profiling region already open: {name}")
        if self.mode == "sync":
            self._sync()
            self._open[name] = time.perf_counter()
        else:
            marker = torch.profiler.record_function(name)
            marker.__enter__()
            self._open[name] = marker

    def stop(self, name: str) -> None:
        if not self.enabled:
            return
        if name not in self._open:
            raise RuntimeError(f"profiling region was not started: {name}")
        opened = self._open.pop(name)
        if self.mode == "sync":
            self._sync()
            elapsed = time.perf_counter() - opened
            self._pending[name] = self._pending.get(name, 0.0) + elapsed
        else:
            opened.__exit__(None, None, None)

    def record(self, name: str, seconds: float) -> None:
        """Add an externally measured host-only duration (no sync needed)."""
        if self.enabled:
            self._pending[name] = self._pending.get(name, 0.0) + seconds

    @contextlib.contextmanager
    def region(self, name: str):
        self.start(name)
        try:
            yield
        finally:
            self.stop(name)

    def note_memory(self) -> None:
        """Record peak CUDA memory; call before anything resets the peak stats.

        train.py resets the peak only every --log-interval updates, so the value
        is the peak since the last reset. It can include validation and
        checkpoints of earlier updates in the same interval.
        """
        if self.enabled and self.cuda:
            self._memory = {
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            }

    def setup_end(self, **info) -> None:
        """Close the setup phase (P0): everything before the first update."""
        if not self.enabled:
            return
        self._check_closed("setup end")
        now = time.monotonic()
        self._write(
            {
                "event": "setup",
                "mode": self.mode,
                "since_launch_s": now - self._launch,
                "regions": self._pending,
                "environment": environment_info(),
                **info,
            }
        )
        self._pending = {}
        self._last_mark = now

    def end_step(self, step: int) -> None:
        """Close one optimizer update; ``step`` is the completed update count."""
        if not self.enabled:
            return
        self._check_closed(f"end of step {step}")
        if self.mode == "sync":
            self._sync()
        now = time.monotonic()
        record = {
            "event": "step",
            "step": step,
            "wall_s": now - self._last_mark,
            "since_launch_s": now - self._launch,
            "regions": self._pending,
            **self._memory,
        }
        self.records.append(record)
        self._write(record)
        self._pending = {}
        self._memory = {}
        self._last_mark = now
        if self.mode == "trace":
            self._advance_trace(step)

    def close(self, **info) -> dict | None:
        """Finish any trace, write profile_summary.json and print the table."""
        if not self.enabled:
            return None
        self._check_closed("close")
        if self._trace is not None:
            self._finish_trace(self.records[-1]["step"] if self.records else 0)
        if self.mode == "sync":
            self._sync()
        since_launch = time.monotonic() - self._launch
        # Regions after the last update (P5/final_ckpt) are not part of a step.
        final_regions = self._pending
        self._write(
            {"event": "final", "since_launch_s": since_launch, "regions": final_regions}
        )
        self._pending = {}
        summary = summarize(self.records, min(self.skip_steps, len(self.records)))
        summary.update(
            mode=self.mode,
            since_launch_s=since_launch,
            final_regions=final_regions,
            **info,
        )
        (self.out_dir / "profile_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        print(format_summary(summary))
        return summary

    def _check_closed(self, where: str) -> None:
        if self._open:
            raise RuntimeError(
                f"profiling regions still open at {where}: {list(self._open)}"
            )

    def _advance_trace(self, step: int) -> None:
        if self._trace is None and not self._trace_done and step == self.trace_start:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if self.cuda:
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            self._trace = torch.profiler.profile(activities=activities)
            self._trace.__enter__()
            self._trace_first = step + 1
        elif (
            self._trace is not None and step >= self._trace_first + self.trace_steps - 1
        ):
            self._finish_trace(step)

    def _finish_trace(self, last_step: int) -> None:
        self._sync()
        self._trace.__exit__(None, None, None)
        name = f"trace_steps_{self._trace_first}-{last_step}"
        self._trace.export_chrome_trace(str(self.out_dir / f"{name}.json"))
        sort_by = "self_device_time_total" if self.cuda else "self_cpu_time_total"
        table = self._trace.key_averages().table(sort_by=sort_by, row_limit=80)
        (self.out_dir / "trace_summary.txt").write_text(f"{name}\n{table}\n")
        self._trace = None
        self._trace_done = True


NULL_PROFILER = Profiler("off")


def main(argv: list[str] | None = None) -> None:
    """Re-summarize a run directory, e.g. after a crash: python profiling.py RUN."""
    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--skip-steps", type=int, default=3)
    args = parser.parse_args(argv)
    lines = (args.run_dir / "profile.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines]
    steps = [r for r in records if r["event"] == "step"]
    print(format_summary(summarize(steps, min(args.skip_steps, len(steps)))))


if __name__ == "__main__":
    main()
