"""Locked post-6000 schedule. Pure Python, no model construction or optimizer steps."""
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import track_c as tc

ARM = "cool72"
REV = "9178e1e4b7c8e8216f35be9675d9053e77560eb5"
RUN = "bd94b54334e243cba73ad1631f51460d"
SHA = "40bc102de0820c20f98fdd2ce3e8fdc8d221aba5b7eefb94cd40d6c9760188e8"
LOCK = "ba89fd44cb0eb7745a5e78e9e5b2d4fdfe0e59ad4165f0d6e1dd831a6787131c"
LOG = "5c6ffd8c33a2fec093c986bb0adedc76dca7aa56c7bb562704821144343318ff"
PAID = 9875.510715652
CE = 3.3135680556297302
START, SWITCH, TAIL, EXTRA = 6000, 9250, 2750, 250
FACTOR = .72
SAMPLED, FULL = 1.5974111874802692, 1.848790349299025
GRID_SECONDS, RESERVE = 5., 20.


def contract():
    return dict(multiplier=FACTOR, after=START, cooldown_after=SWITCH, endpoint=SWITCH+TAIL,
                optional_updates=EXTRA, decision_after_save=SWITCH, parent=SHA, baseline_lock=LOCK,
                inherited_seconds=PAID, limit_seconds=tc.MTP_RUNTIME, sampled_floor=SAMPLED,
                full_floor=FULL, check_floor=GRID_SECONDS, reserve_seconds=RESERVE)


def check_sources(old, sources):
    changed = {"train.py", "future_run.py", "track_c.py", "joint_study.py"}
    if (set(sources) != set(old) | {"cooldown.py"} or "cooldown.py" in old or
            any(sources[k] != old[k] for k in old.keys()-changed)):
        raise ValueError("Unexpected source change from the verified 6000 fork")


def check_parent(ckpt, digest, sources):
    from joint_study import AUX, FORK_SECONDS
    if digest != SHA:
        raise ValueError("Incorrect update-6000 digest")
    s = ckpt["track_c"]
    check_sources(s["sources"], sources)
    f = s["future_supervision"]
    a, sched, loaders = ckpt["args"], ckpt["schedule"], ckpt["loader_states"]
    if (s["run_id"] != RUN or ckpt["step"]+1 != START or s["tokens"] != START*163840
            or not s["exposure_exact"] or s["replay_bound"] or s["first"] is not None
            or s["previous"]["loss"] != CE or s["previous"]["step"] != START
            or f["gate_stop"] or f["gate_warnings"] or f["peak_clips"] or f["consecutive_clips"]
            or f["preflight_sha256"] != LOCK or (f["second"], f["third"]) != AUX
            or f["frozen5750"] != 3.3243462294340134
            or a["joint_study"] != "extend" or a["stop_after_update"] != START
            or sched["inherited_process_seconds"] != FORK_SECONDS
            or (sched["cooldown_start"], sched["optimization_steps"]) != (SWITCH, SWITCH+TAIL)
            or loaders["stage1"]["pos"] != START*163840 or loaders["sampled_softmax"]["sweep_offset"] != 28170
            or "cuda_rng" not in ckpt or ckpt["scaler"]["scale"] != 65536.
            or [(g["initial_lr"],g["lr"]) for g in ckpt["optimizer"]["param_groups"]] !=
               [(.0016,.0016),(.0012,.0012)]):
        raise ValueError("Invalid 6000 training state")


def choose(elapsed, sampled, check, healthy):
    """Use only the completed save clock and previously observed costs. Never select by CE."""
    if not all(math.isfinite(x) and x > 0 for x in (elapsed, sampled, check)):
        raise ValueError("Invalid clock at the cooldown decision")
    sampled = max(sampled, SAMPLED)
    check = max(check, GRID_SECONDS)
    deadline = tc.MTP_RUNTIME - EXTRA*sampled - TAIL*FULL - 12*check - RESERVE
    k = SWITCH + (EXTRA if healthy and elapsed <= deadline else 0)
    return dict(elapsed=elapsed, sampled_seconds=sampled, check_seconds=check, healthy=healthy,
                deadline=deadline, cooldown_after=k, endpoint=k+TAIL)


def lock_choice(out, run_id, step, saved=None):
    """Step 9250 is saved before deciding. Later checkpoints must carry that same decision."""
    path = out/"cooldown.json"
    if step < SWITCH:
        if path.exists() or saved is not None:
            raise ValueError("Cannot rewind across a committed cooldown decision")
        return None
    rows = tc.events(out)
    anchors = [r for r in rows if r["event"] == "checkpoint" and r["step"] == SWITCH]
    if len(anchors) != 1:
        raise ValueError("A unique completed 9250 save is required")
    anchor, = anchors
    evidence = anchor["cooldown_clock"]
    if evidence["run_id"] != run_id or "milestone_9250.pt" not in anchor["roles"]:
        raise ValueError("Foreign or incomplete decision anchor")
    decision = choose(evidence["prior"] + anchor["seconds"], evidence["sampled"],
                      evidence["validation"] + anchor["checkpoint_seconds"], evidence["healthy"])
    decision.update(segment=anchor["segment"], run_id=run_id)
    if step > SWITCH and (saved != decision or not path.is_file()):
        raise ValueError("Checkpoint does not match the recorded cooldown decision")
    if not path.exists():
        # No-clobber publication also covers a process interruption immediately after the save.
        with tempfile.TemporaryDirectory(dir=out) as d:
            temp = Path(d)/"decision"
            with temp.open("x") as f:
                json.dump(decision, f, allow_nan=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.link(temp, path)
        fd = os.open(out, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    if json.loads(path.read_text()) != decision:
        raise ValueError("Cooldown clock changed after publication")
    return decision


def configure(schedule, choice):
    from sampled_softmax import schedule_transitions
    k = choice["cooldown_after"] if choice else SWITCH
    schedule.update(lr_multiplier=FACTOR, cooldown_choice=choice, cooldown_start=k,
                    full_head_start=k, optimization_steps=k+TAIL,
                    vocabulary_transitions=schedule_transitions(18310, 32768, full_start_step=k))
    return k+TAIL, k


def validate_resume(schedule, step, choice):
    # The anchor checkpoint itself still describes the common prefix.
    committed = choice if step > SWITCH else None
    k = committed["cooldown_after"] if committed else SWITCH
    if (schedule.get("joint_study") != ARM or schedule.get("lr_multiplier") != FACTOR
            or schedule.get("cooldown_choice") != committed or schedule.get("inherited_process_seconds") != PAID
            or schedule.get("cooldown_shape") != "1-sqrt(progress)"
            or schedule.get("optimization_steps") != k+TAIL or schedule.get("cooldown_start") != k
            or schedule.get("full_head_start") != k or schedule.get("clock_limit_seconds") != tc.MTP_RUNTIME):
        raise ValueError("Recovery changed the rate, clock or cooldown boundaries")


def check_capacity(out):
    # The original archive and small journals stay on disk. Reserve enough distinct
    # files for milestones, target, one reviewed pause, endpoint and atomic rotation.
    weights = out/"weights"
    if not weights.is_dir() or weights.stat().st_dev == out.stat().st_dev:
        raise OSError("Missing separate checkpoint storage")
    if shutil.disk_usage(out).free < 220_000_000:
        raise OSError("Insufficient working space for executable compiler caches and logs")
    if shutil.disk_usage(weights).free < 8*1_410_000_000 + 2**30:
        raise OSError("Insufficient scratch capacity for continuation and recovery")


def publish(out, roles, save, segment):
    """Keep the original atomic checkpoint protocol entirely on one filesystem."""
    weights = out/"weights"
    (weights/"segments"/segment).mkdir(parents=True, exist_ok=True)
    for name in roles:
        alias = out/name
        if alias.is_symlink():
            if alias.readlink() != Path("weights")/name:
                raise ValueError("Unexpected checkpoint alias")
        elif alias.exists():
            raise FileExistsError(alias)
        else:
            alias.symlink_to(Path("weights")/name)
    tc.publish_checkpoint(weights, roles, save, segment)
