"""Small shared contracts for Track C training and offline analysis (stdlib only)."""
import json
import math
import os
from pathlib import Path
import tempfile

TARGET = 3.0081611946225166
GRID = 40_960_000
CAP = 2_999_910_400
EVAL_BATCH = 20
EVAL_ROWS = 128
CONTEXT = 2048
STREAMS = ("stage1_l2.bin", "decay_l2.bin", "decay_l3_qa.bin", "decay_l3_style.bin")
MANIFEST = "track_c_manifest.json"


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        try:
            json.dump(value, out, indent=2, allow_nan=False)
            out.write("\n")
            out.close()
            os.replace(out.name, path)
        finally:
            Path(out.name).unlink(missing_ok=True)


def scheduled_position(before, after):
    """First completed update at/after a grid point, plus the exact cap."""
    if after == CAP:
        return CAP
    due = (before // GRID + 1) * GRID
    if before < due <= after <= CAP:
        return due
    return None


def qualifies(loss, grid_position):
    return grid_position is not None and math.isfinite(loss) and loss <= TARGET


def events(directory):
    """Only tolerate a torn final append. Interior corruption invalidates evidence."""
    path = directory / "metrics.jsonl"
    if not path.exists():
        return []
    rows = []
    with path.open() as stream:
        for line in stream:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if line.endswith("\n"):
                    raise
    return rows


def finish_interrupted_append(path, archive):
    """Preserve torn bytes before appending a recovery segment under the output lock."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb+") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b"\n":
            return
        end = f.tell()
        offset = end
        while offset:
            left = max(0, offset - 4096)
            f.seek(left)
            split = f.read(offset-left).rfind(b"\n")
            offset = left
            if split >= 0:
                offset += split+1
                break
        f.seek(offset)
        tail = f.read()
        try:
            json.loads(tail)
        except (json.JSONDecodeError, UnicodeDecodeError):
            archive.write_bytes(tail)
            f.truncate(offset)
        else:
            f.seek(0, os.SEEK_END)
            f.write(b"\n")


def restore_anchor(rows, segment, step):
    """Prefer a completed save. A measured update can corroborate an interrupted publish."""
    for event in ("checkpoint", "validation", "train"):
        for i in range(len(rows)-1, -1, -1):
            row = rows[i]
            if row["event"] == event and row.get("segment") == segment and row["step"] == step:
                return i
    return None


def surviving(rows):
    """Follow checkpoint restores, preserving the original segments in the raw log."""
    if any(row.get("segment") for row in rows):
        chunks = []
        end = len(rows)
        while end:
            start = next((i for i in range(end-1, -1, -1) if rows[i]["event"] == "start"), None)
            if start is None:
                raise ValueError("Missing segment start")
            chunks.append(rows[start:end])
            parent = rows[start].get("parent")
            if not parent or parent["run_id"] != rows[start].get("run_id"):
                break
            index = next((i for i in range(start-1, -1, -1) if rows[i]["event"] == parent.get("anchor_event", "checkpoint")
                          and rows[i]["segment"] == parent["segment"] and rows[i]["step"] == parent["step"]), None)
            if index is None:
                raise ValueError("Restore checkpoint has no matching save in this history")
            end = index+1
        return [r for chunk in reversed(chunks) for r in chunk]
    history = []
    for row in rows:
        if row["event"] == "start":
            history = [old for old in history if old.get("step", 0) <= row["step"]]
        history.append(row)
    return history


def publish_checkpoint(out_dir, roles, save, segment):
    """Serialize once. Immutable evidence uses no-clobber links; recovery is replaceable."""
    import uuid
    staging = out_dir / (".checkpoint-" + uuid.uuid4().hex)
    try:
        save(staging)
        with staging.open("rb") as file:
            os.fsync(file.fileno())
        archive = out_dir / "segments" / segment
        for role in roles:
            if role != "latest.pt":
                os.link(staging, archive / role)
            tmp = staging.with_suffix(".link")
            os.link(staging, tmp)
            os.replace(tmp, out_dir / role)
        for folder in (archive, out_dir):
            fd = os.open(folder, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        staging.unlink(missing_ok=True)
        staging.with_suffix(".link").unlink(missing_ok=True)
        staging.with_suffix(".tmp").unlink(missing_ok=True)


EXCHANGE_TRAIN_SECONDS = 16_200
EXCHANGE_PARENT_SHA256 = "014e06920da28629076184a6bf7a93eb1241e4b4a962a054e140c5615054a7a1"
EXCHANGE_PARENT = dict(run_id="cc798b3e45ba434cbdf15152fc6f963c",
                       segment="24be1685d3d443679140a1a6f4816226", completed_updates=9155,
                       tokens=1499955200, replay_bound=163840, exposure_exact=True, first=None)
WIDTH_TRAIN_SECONDS = 30_600
WIDTH_SAVE_RESERVE = 120


def prior_training_seconds(out):
    attempts = out / "attempts.jsonl"
    seconds = 0.0
    if attempts.exists():
        for line in attempts.read_text().splitlines():
            segment = json.loads(line)["segment"]
            receipt = out / "segments" / segment / "exit.json"
            duration = json.loads(receipt.read_text())["seconds"]
            if not math.isfinite(duration) or duration < 0:
                raise ValueError("Invalid training duration in prior segment")
            seconds += duration
    return seconds


class WidthSpending:
    """Track only complete same-segment wall intervals between scheduled validations."""
    def __init__(self, meter, limit=WIDTH_TRAIN_SECONDS):
        self.limit = limit
        self.meter = meter
        self.prior = meter.environment.get("prior_training_seconds", 0.)
        self.anchor = None
        self.full_since_anchor = True
        self.full_intervals = []
        self.step_seconds = 0.

    def observe_window(self, full, seconds, updates):
        self.full_since_anchor &= full
        self.step_seconds = seconds / updates

    def decide(self, done, stop_step, validated, log_interval):
        spent = self.prior + self.meter.now()
        if done == 1000 and self.limit == WIDTH_TRAIN_SECONDS:
            rows = surviving(events(self.meter.out))
            rates = []
            for start in (250, 500, 750):
                windows = [r for r in rows if r["event"] == "train" and
                           start <= r["step"] - r["averaged_steps"] < r["step"] <= start + 250]
                if sum(r["averaged_steps"] for r in windows) != 250:
                    raise ValueError("Incomplete width feasibility timing evidence")
                rates.append(sum(r["training_seconds"] for r in windows) / 250)
            projected = spent + 14000 * min(rates) + WIDTH_SAVE_RESERVE
            self.meter.emit("spending", step=done, check="early", seconds_spent=spent,
                            seconds_per_update=rates, projected_seconds=projected,
                            limit_seconds=self.limit, passed=projected <= self.limit)
            if projected > self.limit:
                return "early_spending_stop"
        if validated:
            if self.anchor and done - self.anchor[0] == 250 and self.full_since_anchor:
                self.full_intervals = (self.full_intervals + [spent - self.anchor[1]])[-2:]
            else:
                self.full_intervals.clear()
            self.anchor = (done, spent)
            self.full_since_anchor = True
            if self.full_intervals and done >= 13000 and done < stop_step:
                next_updates = min(250, stop_step - done)
                projected = spent + max(self.full_intervals) * next_updates / 250 + WIDTH_SAVE_RESERVE
                self.meter.emit("spending", step=done, check="full_head", seconds_spent=spent,
                                full_interval_seconds=self.full_intervals, next_updates=next_updates,
                                projected_seconds=projected, limit_seconds=self.limit,
                                passed=projected <= self.limit)
                if projected > self.limit:
                    return "full_head_budget_stop"
        if spent + self.step_seconds * min(log_interval, stop_step - done) + WIDTH_SAVE_RESERVE >= self.limit:
            return "training_budget_stop"
        return None


class RunMeter:
    def __init__(self, args):
        import time
        if not {"MINIPLE_LAUNCH_NS", "MINIPLE_SEGMENT"} <= os.environ.keys():
            raise ValueError("Launch instrumented training with scripts/train.sh --track-c")
        self.clock = time.monotonic_ns
        self.launch = int(os.environ["MINIPLE_LAUNCH_NS"])
        self.segment = os.environ["MINIPLE_SEGMENT"]
        self.out = args.out_dir
        self.environment = json.loads((self.out / "segments" / self.segment / "environment.json").read_text())
        self.run_id = self.environment["run_id"]
        self.corpus = self.environment["corpus"]
        core = {"model.py", "train.py", "muon.py", "sampled_softmax.py", "attention_sinks.py",
                "track_c.py", "data_progress.py", "validation_reference.py"}
        self.sources = {name: h for name, h in self.environment.get("source_sha256", {}).items() if name in core}
        self.exchange_parent = None
        self.parent = None
        self.previous = None
        self.first = None
        self.tokens = 0
        self.replay_bound = 0
        self.exposure_exact = True

    def now(self):
        return (self.clock() - self.launch) / 1e9

    def emit(self, event, **fields):
        import time
        record = dict(event=event, time_unix=time.time(), segment=self.segment,
                      seconds=self.now(), charged_tokens=self.tokens+self.replay_bound,
                      consumed_tokens=self.tokens+self.replay_bound if self.exposure_exact else None, **fields)
        with (self.out / "metrics.jsonl").open("a") as out:
            out.write(json.dumps(record, allow_nan=False) + "\n")

    def state(self, step):
        return dict(version=1, run_id=self.run_id, segment=self.segment, completed_updates=step,
                    sources=self.sources, tokens=self.tokens, exposure_exact=self.exposure_exact,
                    replay_bound=self.replay_bound, corpus=self.corpus, previous=self.previous,
                    first=self.first, **({"exchange_parent": self.exchange_parent} if self.exchange_parent else {}))

    def restore(self, ckpt, args, path):
        from validation_reference import sha256_file
        state = ckpt.get("track_c", {})
        step = int(ckpt["step"]) + 1
        if (state.get("version") != 1 or state.get("corpus") != self.corpus
                or state.get("completed_updates") != step
                or state.get("tokens") != step * ckpt["schedule"]["tokens_per_step"]):
            raise ValueError("Invalid Track C checkpoint accounting or corpus identity")
        digest = sha256_file(path)
        exchange = getattr(args, "context_exchange", None)
        migration = bool(exchange and args.branch_from)
        if migration:
            if (digest != EXCHANGE_PARENT_SHA256
                    or any(state.get(k) != v for k, v in EXCHANGE_PARENT.items())
                    or ckpt["model_config"]["architecture_version"] != 3):
                raise ValueError("Exchange requires the verified width-384 mixture checkpoint")
            parent_sources = state["sources"]
            modified = {"model.py", "muon.py", "train.py", "track_c.py"}
            if parent_sources.keys() != self.sources.keys() or any(
                parent_sources[k] != h for k, h in self.sources.items() if k not in modified
            ):
                raise ValueError("Unrelated source change in exchange branch")
            self.exchange_parent = digest
        elif state.get("sources") != self.sources:
            raise ValueError("Continuation source mismatch; future interventions need an explicit compatible branch contract")
        if exchange and not migration:
            if state.get("exchange_parent") != EXCHANGE_PARENT_SHA256:
                raise ValueError("Missing exchange parent lineage on recovery")
            self.exchange_parent = state["exchange_parent"]
        for key in ("model", "optimizer", "scaler", "schedule", "loader_states",
                    "torch_rng", "numpy_rng", "python_rng"):
            if key not in ckpt:
                raise ValueError(f"Missing resumable state: {key}")
        required_loaders = {"stage1", "decay_l3", "decay_l2", "val"}
        if args.sampled_softmax == "pr360":
            required_loaders.add("sampled_softmax")
        if not required_loaders <= ckpt["loader_states"].keys():
            raise ValueError("Incomplete loader/sampler state")
        loaders = ckpt["loader_states"]
        mix = loaders["decay_l3"]
        if (not {"loaders", "index", "pattern"} <= mix.keys()
                or set(mix["loaders"]) != {"l2", "qa", "style"}
                or any(not {"pos", "rng"} <= loader.keys() for loader in
                       [loaders["stage1"], loaders["val"], loaders["decay_l2"], *mix["loaders"].values()])
                or ("sampled_softmax" in required_loaders and "sweep_offset" not in loaders["sampled_softmax"])):
            raise ValueError("Incomplete checkpoint continuation state")
        for key, value in vars(args).items():
            if key == "context_exchange" and migration:
                continue
            if key not in {"resume", "branch_from", "out_dir", "data_dir", "stop_after_update", "retry_first_muon_step"}:
                if ckpt["args"].get(key) != value:
                    raise ValueError(f"Checkpoint execution configuration mismatch: {key}")
        same_run = state["run_id"] == self.run_id
        if same_run != bool(args.resume):
            raise ValueError("Recovery requires the same run; branching requires a fresh run")
        self.parent = dict(run_id=state["run_id"], segment=state["segment"],
                           step=step, tokens=state["tokens"], replay_bound=state["replay_bound"],
                           exposure_exact=state["exposure_exact"], sha256=digest,
                           checkpoint=path.name)
        self.replay_bound = state["replay_bound"]
        self.exposure_exact = state["exposure_exact"]
        if same_run:
            rows = events(self.out)
            index = restore_anchor(rows, state["segment"], step)
            if index is None:
                raise ValueError("Missing recovery evidence for the checkpoint update")
            self.parent["anchor_event"] = rows[index]["event"]
            # Charge work discarded since this save. If a process died between flushes,
            # reserve the entire unobserved log window rather than overrun the cap.
            after = rows[index+1:]
            segments = dict.fromkeys([state["segment"], *(r["segment"] for r in after)])
            for sid in segments:
                tail = [r for r in after if r["segment"] == sid]
                first = next((r["tokens"] for r in tail if r["event"] == "start"), state["tokens"])
                last = max([first, *(r["tokens"] for r in tail if "tokens" in r)])
                self.replay_bound += last - first
                if not tail or tail[-1]["event"] not in ("complete", "partial"):
                    self.exposure_exact = False
                    self.replay_bound += args.log_interval * ckpt["schedule"]["tokens_per_step"]
        self.tokens = state["tokens"]
        self.first = state["first"]
        self.previous = state["previous"]
