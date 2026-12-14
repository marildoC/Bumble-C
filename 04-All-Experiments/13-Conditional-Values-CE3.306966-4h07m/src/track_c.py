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


# Identity and both process-exit receipts of the parked, scratch-trained NorMuon parent.
SHORT_PARENT_SHA = "4b2c49cec47df6394f811da34a7d83ed4c771a8cc40d01cd2d42740405089f6b"
SHORT_PARENT_RUN = "44d909c1124d4a77890b25624bfedc78"
SHORT_START, SHORT_END = 6000, 8750
SHORT_PREFIX_SECONDS = 6749.991073772 + 6709.865249926
SHORT_LIMIT_SECONDS = 20677.0
FUTURE_LIMIT_SECONDS = 21900.0


def short_prior_seconds(meter, inherited=SHORT_PREFIX_SECONDS):
    prior = inherited
    for line in (meter.out / "attempts.jsonl").read_text().splitlines():
        sid = json.loads(line)["segment"]
        if sid != meter.segment:
            elapsed = json.loads((meter.out / "segments" / sid / "exit.json").read_text())["seconds"]
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("Invalid previous continuation time")
            prior += elapsed
    return prior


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
        if getattr(args, "future_supervision", None):
            core.update(("future_supervision.py", "future_run.py"))
        if getattr(args, "future_supervision", None) == "values":
            core.update(("conditional_values.py", "conditional_run.py"))
        self.sources = {name: h for name, h in self.environment.get("source_sha256", {}).items() if name in core}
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
                    first=self.first)

    def restore(self, ckpt, args, path):
        from validation_reference import sha256_file
        state = ckpt.get("track_c", {})
        step = int(ckpt["step"]) + 1
        if (state.get("version") != 1 or state.get("corpus") != self.corpus
                or state.get("completed_updates") != step
                or state.get("tokens") != step * ckpt["schedule"]["tokens_per_step"]):
            raise ValueError("Invalid Track C checkpoint accounting or corpus identity")
        digest = sha256_file(path)
        short_branch = bool(getattr(args, "short_dense", False) and args.branch_from)
        control_branch = getattr(args, "future_supervision", None) == "control" and args.branch_from
        value_branch = getattr(args, "future_supervision", None) == "values" and args.branch_from
        if value_branch:
            from conditional_values import PARENT_SHA, PARENT_RUN
            from conditional_run import EARLY_EVENTS
            pulse = state.get("future_supervision", {})
            if (digest != PARENT_SHA or state["run_id"] != PARENT_RUN or step != 3000
                    or not state["exposure_exact"] or state["replay_bound"] or not args.normuon
                    or args.dense_endpoint != 9250 or (pulse.get("second"),pulse.get("third")) != EARLY_EVENTS
                    or ckpt["loader_states"]["stage1"]["pos"] != 491520000
                    or ckpt["loader_states"]["sampled_softmax"]["sweep_offset"] != 16991):
                raise ValueError("Conditional values require the verified multi-token update-3000 state")
            permitted = {"model.py","train.py","track_c.py"}
            old = state["sources"]
            if (set(self.sources) != set(old) | {"conditional_values.py","conditional_run.py"}
                    or any(self.sources[k] != h for k,h in old.items() if k not in permitted)):
                raise ValueError("Unrelated source change in the conditional-value branch")
        elif short_branch or control_branch:
            if (digest != SHORT_PARENT_SHA or state["run_id"] != SHORT_PARENT_RUN
                    or step != SHORT_START or not state["exposure_exact"] or state["replay_bound"]
                    or not args.normuon):
                raise ValueError("Short dense training requires the preserved NorMuon update-6000 checkpoint")
            old = state["sources"]
            current = {k:v for k,v in self.sources.items()
                       if not (control_branch and k in {"future_supervision.py","future_run.py"})}
            if old.keys() != current.keys() or any(
                old[k] != h for k, h in current.items() if k not in {"train.py", "track_c.py"}
            ):
                raise ValueError("Unrelated source change in short dense branch")
        elif state.get("sources") != self.sources:
            raise ValueError("Continuation source mismatch; future interventions need an explicit compatible branch contract")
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
            if value_branch and key == "future_supervision":
                continue
            if control_branch and key in {"future_supervision", "dense_endpoint"}:
                continue
            if key == "short_dense" and (short_branch or not value and not ckpt["args"].get(key)):
                continue
            if key not in {"resume", "branch_from", "out_dir", "data_dir", "stop_after_update"}:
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
            if getattr(args, "future_supervision", None):
                from future_run import prior_exposures
                lost, exact = prior_exposures(self.out, state["segment"], step, self.segment,
                                              args.micro_batch * args.seq_len)
                self.replay_bound += lost
                self.exposure_exact &= exact
                segments = ()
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
