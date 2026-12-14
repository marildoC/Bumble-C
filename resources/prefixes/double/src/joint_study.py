"""Frozen comparison of two joint optimizer rates with a common full-softmax finish."""
import math
import shutil
import track_c as tc

PARENT_REV = "b99174e67feed6393c68e65cb759cb95ef03b3eb"
PARENT_RUN = "5d01808d23bd4523afebfcd7015d5675"
PARENT_SHA = "c60f4c0b50b5b374ffae2ffb6ed9f2076d1afe9fbf4ae3bb80065ff26157f6ab"
PARENT_LOCK = "c5460883a19d204b85b902c3db8ad428b7e4c148bb6ca37480a5552b68864266"
PARENT_SECONDS = 7022.998581888
CORPUS = "84c04b007c58caad8626253ddc00f8c24b20119b619c74931d212a50a5db47fa"
START, END = 4250, 5500
REFERENCE = {4000: 3.3938201889395714, START: 3.3871728852391243}
AUX = (489707143, 244361269)
ARMS = ("double", "control")
# Arm clocks include the inherited prefix in the control, even on recovery.
LIMIT = {"double": 10200., "control": PARENT_SECONDS + 3100.}
CHECKPOINT_BYTES = 1_410_000_000


def recipe(arm):
    if arm not in ARMS:
        raise ValueError("Unknown joint-rate arm")
    factor = 2 if arm == "double" else 1
    return dict(tc.DENSE_RECIPE, lr=factor*.0006, muon_lr=factor*.0008)


def validate(args):
    arm = args.joint_study
    if (args.dense_endpoint != END or args.accelerator != "fp16" or
            not args.range_scaled_mlp or args.future_supervision != "candidate" or
            args.stop_after_update is not None or not args.normuon or not args.track_c or
            bool(args.branch_from) != (arm == "control" and not args.resume) or
            any(getattr(args, k) != v for k,v in recipe(arm).items())):
        raise ValueError("Joint-rate study requires its exact arm, origin, rates and 5500 endpoint")


def contract(arm):
    return dict(arm=arm, cooldown_after=START, endpoint=END, parent=PARENT_SHA if arm == "control" else None,
                baseline_lock=PARENT_LOCK, reference={str(k):v for k,v in REFERENCE.items()},
                limit_seconds=LIMIT[arm], recipe=recipe(arm))


def check_parent(ckpt, digest, sources):
    s = ckpt["track_c"]
    old = s["sources"]
    prior = s["future_supervision"]
    if (digest != PARENT_SHA or s["run_id"] != PARENT_RUN or ckpt["step"]+1 != START
            or not s["exposure_exact"] or s["replay_bound"] or s["first"] is not None
            or s["previous"]["loss"] != REFERENCE[START] or prior["gate_stop"]
            or prior["preflight_sha256"] != PARENT_LOCK or prior["window_ce4000"] != REFERENCE[4000]
            or (prior["second"],prior["third"]) != AUX
            or ckpt["args"]["dense_endpoint"] != 12000
            or ckpt["loader_states"]["stage1"]["pos"] != START * 163840
            or ckpt["loader_states"]["sampled_softmax"]["sweep_offset"] != 229
            or old.keys() != sources.keys()-{"joint_study.py"}
            or any(old[k] != sources[k] for k in old.keys()-{"train.py","track_c.py","future_run.py"})):
        raise ValueError("Expected the verified b99174e update-4250 state, with unchanged math and data")


def check_capacity(out, arm):
    # The candidate retains its 4250 fork plus an atomic rolling replacement.
    # Only the control's intermediate rolling recovery is on the scratch mount.
    if arm == "control":
        scratch = out / "rolling"
        if not scratch.is_dir() or scratch.stat().st_dev == out.stat().st_dev:
            raise OSError("Control needs a separate scratch filesystem for rolling recovery")
        if shutil.disk_usage(scratch).free < 2*CHECKPOINT_BYTES + 2**29:
            raise OSError("Control scratch cannot hold an atomic replacement")
    slots = 1 if arm == "control" else 3
    occupied = len({p.stat().st_ino for p in out.glob("*.pt")})
    if shutil.disk_usage(out).free < max(1,slots-occupied)*CHECKPOINT_BYTES + 2**29:
        raise OSError("Insufficient space for joint-rate study checkpoints")


def decision(gain, panel_gain, lower):
    """Screen only. An improvement never starts or authorizes another run."""
    if not all(map(math.isfinite,(gain,panel_gain,lower))):
        raise ValueError("Nonfinite evidence")
    if gain <= 0 or panel_gain <= 0:
        return "reject"
    if gain < .005 or lower <= 0:
        return "inconclusive"
    if gain < .015:
        return "investigate_retention"
    return "strong_candidate" if gain < .030 else "priority_candidate"
