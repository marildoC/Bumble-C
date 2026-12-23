"""Small shared contracts for Track C training and offline analysis (stdlib only)."""
import json
import math
import os
from pathlib import Path
import tempfile

# Course target (upstream v1.1.0 assignment baseline, frozen batch-20 BF16 evaluation).
TARGET = 3.0082439556717873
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


# The healthy scratch MTP prefix, including its synchronous update-3000 save.
MTP_PREFIX_SHA = "ebe36a40b41d52b911d8d5c440ac9c1954486d54bce5342c1b9c0d6e60d0276f"
MTP_PREFIX_RUN = "025457b2dfb44d74b27e458a81670648"
MTP_PREFIX_SECONDS = 6701.791367989
RANGE_SOURCES = {"range_execution.py", "range_mlp.py", "fused_norm.py"}
RANGE_PROFILE = "bf16-range-scaled-mlp-v1"
MTP_GATE_SHA = "03c866dade0b9913cef9b75bc733320a85a03f63cbcfc88133ce3db6f67a9c82"
MTP_RUNTIME = 20808.320088586  # Through the synchronous 9250 checkpoint.
SINGLE_DECODER = ("continuous", "fp16")
ACCEL_PROFILES = ("phased", *SINGLE_DECODER)
# Freeze the complete recipe paired with the fixed-weight measurements.
DENSE_RECIPE = dict(lr=.0006, muon_lr=.0008, muon_momentum=.95, muon_ns_steps=5,
                    beta1=.9, beta2=.95, weight_decay=.1, warmup_tokens=10_000_000,
                    grad_clip=1., seed=1337, micro_batch=20, grad_accum=4, seq_len=2048,
                    stage1_tokens=2_100_000_000, decay_tokens=900_000_000,
                    mix_start_tokens=1_500_000_000, eval_interval=250, eval_sequences=128,
                    log_interval=10, save_interval=1000)


def execution_profile(args):
    arm = getattr(args, "accelerator", None)
    if arm in SINGLE_DECODER:
        return f"single-decoder-v3/{arm}"
    return f"bf16-range-scaled-v2/{arm}" if arm else RANGE_PROFILE


def training_sources(future, range_scaled):
    names = {"model.py", "train.py", "muon.py", "sampled_softmax.py", "attention_sinks.py",
             "track_c.py", "data_progress.py", "validation_reference.py"}
    if future:
        names.update(("future_supervision.py", "future_run.py"))
    if range_scaled:
        names.update(RANGE_SOURCES)
    return names


def future_prefix_seconds(out, mode, range_scaled):
    if mode == "control":
        return SHORT_PREFIX_SECONDS
    if range_scaled:
        # The first command is durable across same-run resumes. A scratch arm
        # and a branch from the healthy checkpoint have different clocks.
        first = json.loads((out / "attempts.jsonl").read_text().splitlines()[0])["segment"]
        command = json.loads((out / "segments" / first / "environment.json").read_text())["command"]
        if "--joint-study" in command:
            from joint_study import PREFIX_SECONDS
            return PREFIX_SECONDS[command[command.index("--joint-study")+1]]
        if any(arg.split("=", 1)[0] == "--branch-from" for arg in command):
            return MTP_PREFIX_SECONDS
    return 0.0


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
        core = training_sources(getattr(args, "future_supervision", None), getattr(args, "range_scaled_mlp", False))
        if getattr(args, "joint_study", None):
            core.add("joint_study.py")
            if args.joint_study == "cool72":
                core.add("cooldown.py")
        if getattr(args, "range_scaled_mlp", False) and not core <= self.environment["source_sha256"].keys():
            raise ValueError("Incomplete range-scaled training source snapshot")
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

    def load_checkpoint(self, args, path):
        import hashlib
        import torch
        with path.open("rb") as stream:
            check = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                check.update(block)
            digest = check.hexdigest()
            expected = MTP_PREFIX_SHA
            if getattr(args, "joint_study", None):
                from joint_study import PARENT_HASHES
                expected = PARENT_HASHES.get(args.joint_study)
            if getattr(args, "range_scaled_mlp", False) and args.branch_from and digest != expected:
                raise ValueError("Wrong healthy MTP parent checkpoint")
            stream.seek(0)
            ckpt = torch.load(stream, map_location="cpu", weights_only=False)
        self._restore_state(ckpt, args, path, digest)
        return ckpt

    def _restore_state(self, ckpt, args, path, digest):
        state = ckpt.get("track_c", {})
        step = int(ckpt["step"]) + 1
        if (state.get("version") != 1 or state.get("corpus") != self.corpus
                or state.get("completed_updates") != step
                or state.get("tokens") != step * ckpt["schedule"]["tokens_per_step"]):
            raise ValueError("Invalid Track C checkpoint accounting or corpus identity")
        short_branch = bool(getattr(args, "short_dense", False) and args.branch_from)
        control_branch = getattr(args, "future_supervision", None) == "control" and args.branch_from
        range_scaled = getattr(args, "range_scaled_mlp", False)
        range_branch = range_scaled and args.branch_from
        joint_branch = range_branch and getattr(args, "joint_study", None) in ("control", "extend", "cool72")
        if joint_branch and args.joint_study == "cool72":
            from cooldown import check_parent
            check_parent(ckpt, digest, self.sources)
        elif joint_branch and args.joint_study == "extend":
            from joint_study import check_extension_parent
            check_extension_parent(ckpt, digest, self.sources)
        elif joint_branch:
            from joint_study import check_parent
            check_parent(ckpt, digest, self.sources)
        elif range_branch:
            if (digest != MTP_PREFIX_SHA or state["run_id"] != MTP_PREFIX_RUN or step != 3000
                    or not state["exposure_exact"] or state["replay_bound"]
                    or ckpt["args"].get("future_supervision") != "candidate" or not args.normuon):
                raise ValueError("Range-scaled branching requires the verified healthy MTP update-3000 prefix")
            old = state["sources"]
            changed = {"model.py", "attention_sinks.py", "train.py", "track_c.py", "future_run.py"}
            if (old.keys() != self.sources.keys() - RANGE_SOURCES
                    or any(self.sources[k] != old[k] for k in old.keys() - changed)):
                raise ValueError("Unrelated source change in range-scaled branch")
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
        if range_scaled and args.resume and ckpt["args"].get("stop_after_update") != args.stop_after_update:
            raise ValueError("Restore the same range-scaled experiment stop bound")
        for key, value in vars(args).items():
            if joint_branch and key in {"dense_endpoint", "joint_study"}:
                continue
            if key == "range_scaled_mlp" and (range_branch or not value and not ckpt["args"].get(key)):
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
