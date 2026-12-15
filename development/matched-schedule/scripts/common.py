"""Shared helpers for the matched-schedule suite: arm definitions, hashing and run summaries."""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SUITE = Path(__file__).resolve().parents[1]
ARMS_FILE = SUITE / "arms.json"


def load_arms() -> dict:
    return json.loads(ARMS_FILE.read_text())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def arm_source(suite_dir: Path, arm: str) -> Path:
    """Materialized, patched source tree of one arm."""
    return Path(suite_dir) / "sources" / arm / "src"


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def read_events(run_dir: Path) -> list[dict]:
    """metrics.jsonl events; a torn final line from a killed process is ignored."""
    path = Path(run_dir) / "metrics.jsonl"
    if not path.exists():
        return []
    rows = []
    lines = path.read_text().splitlines(keepends=True)
    for index, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1 or line.endswith("\n"):
                raise
    return rows


def segment_offsets(run_dir: Path) -> dict[str, float]:
    """Seconds charged by earlier process segments, so a resumed run keeps one clock."""
    attempts = Path(run_dir) / "attempts.jsonl"
    offsets, total = {}, 0.0
    if not attempts.exists():
        return offsets
    for line in attempts.read_text().splitlines():
        segment = json.loads(line)["segment"]
        offsets[segment] = total
        exit_file = Path(run_dir) / "segments" / segment / "exit.json"
        if exit_file.exists():
            total += json.loads(exit_file.read_text())["seconds"]
    return offsets


def surviving_events(rows: list[dict]) -> list[dict]:
    """Prune discarded post-checkpoint tails from crashed segments, matching track_c.surviving."""
    if not any(row.get("segment") for row in rows):
        return rows
    chunks = []
    end = len(rows)
    while end:
        start = next((i for i in range(end - 1, -1, -1) if rows[i]["event"] == "start"), None)
        if start is None:
            return rows
        chunks.append(rows[start:end])
        parent = rows[start].get("parent")
        if not parent or parent.get("run_id") != rows[start].get("run_id"):
            break
        anchor_event = parent.get("anchor_event", "checkpoint")
        index = next((i for i in range(start - 1, -1, -1) if rows[i]["event"] == anchor_event
                      and rows[i].get("segment") == parent.get("segment")
                      and rows[i].get("step") == parent.get("step")), None)
        if index is None:
            return rows
        end = index + 1
    return [row for chunk in reversed(chunks) for row in chunk]


def summarize_run(run_dir: Path, target_ce: float) -> dict:
    """Track C facts of one run from its raw events. Nothing is interpolated."""
    run_dir = Path(run_dir)
    events = surviving_events(read_events(run_dir))
    if not events:
        return {"status": "missing", "run_dir": str(run_dir)}
    offsets = segment_offsets(run_dir)

    def clock(event):
        return offsets.get(event.get("segment"), 0.0) + event["seconds"]

    start = next(e for e in events if e["event"] == "start")
    training_start = next((e for e in events if e["event"] == "training_start"), None)
    validations = [e for e in events if e["event"] == "validation"]
    scheduled = [e for e in validations if e.get("eligible")]
    qualifying = next((e for e in scheduled if e["loss"] <= target_ce), None)
    preceding = None
    if qualifying is not None:
        earlier = [e for e in scheduled if e["step"] < qualifying["step"]]
        preceding = earlier[-1] if earlier else None
    saves = [e for e in events if e["event"] == "checkpoint"]
    target_save = next((e for e in saves if "target.pt" in e.get("roles", [])), None)
    finish = next((e for e in reversed(events) if e["event"] in ("complete", "partial")), None)
    reason = next((e.get("reason") for e in reversed(events)
                   if e["event"] in ("future_supervision_finish", "short_dense_finish")), None)
    if reason is None and any(e["event"] == "target_stop" for e in events):
        reason = "target"
    if finish is None:
        status = "incomplete"
    elif qualifying is not None:
        status = "reached"
    elif finish["event"] == "complete":
        status = "not reached"
    else:
        status = f"stopped ({reason or 'partial'})"

    def point(event):
        return None if event is None else {
            "step": event["step"], "tokens": event["tokens"], "consumed_tokens": event.get("consumed_tokens"),
            "ce": event["loss"], "seconds": clock(event)}

    peaks = {key: max((e.get(key) or 0 for e in events), default=0)
             for key in ("peak_allocated_bytes", "peak_reserved_bytes")}
    throughput = {}
    for width in sorted({e.get("requested_width") for e in events if e["event"] == "train"} - {None}):
        values = [e["tokens_per_second"] for e in events if e["event"] == "train"
                  and e.get("requested_width") == width and e.get("steady_window")]
        if values:
            throughput[str(width)] = statistics.median(values)
    primary = clock(target_save) if target_save else None
    secondary = (primary - clock(training_start)) if target_save and training_start else None
    checkpoints = sorted(p.name for p in run_dir.glob("*.pt"))
    return {
        "status": status,
        "finish_reason": reason,
        "target_ce": target_ce,
        "qualifying": point(qualifying),
        "preceding": point(preceding),
        "target_checkpoint_seconds": primary,
        "primary_seconds_to_target": primary,
        "secondary_seconds_to_target": secondary,
        "best_scheduled": point(min(scheduled, key=lambda e: e["loss"]) if scheduled else None),
        "last_scheduled": point(scheduled[-1] if scheduled else None),
        "final_event": None if finish is None else {"event": finish["event"], "step": finish["step"],
                                                    "tokens": finish["tokens"], "seconds": clock(finish)},
        "parameters": start.get("parameters"),
        "trainable": start.get("trainable"),
        "peak_allocated_gib": peaks["peak_allocated_bytes"] / 2**30,
        "peak_reserved_gib": peaks["peak_reserved_bytes"] / 2**30,
        "median_steady_tokens_per_second": throughput,
        "scheduled_validations": len(scheduled),
        "checkpoints": checkpoints,
        "run_id": start.get("run_id"),
    }


def format_seconds(seconds: float | None) -> str:
    if seconds is None:
        return "–"
    s = round(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"
