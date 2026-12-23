"""Frozen comparison of two joint optimizer rates with a common full-softmax finish."""
import math
import shutil
import track_c as tc
import cooldown as cd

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
# The extension is never included in the paired study's automatic loop.
EXTEND = "extend"
STOP, HORIZON = 6000, 12000
FORK_REV = "bccff6d7b15369ac4acac4ce8593668ec43f8d0c"
FORK_RUN = "56a71b6ba3bc473084d52238cab63b83"
FORK_SHA = "348b7d0377b314a8003e707239455d9d7cf12d0df5ff69e731649217ebdd0e0a"
FORK_LOCK = "b88c001fc76906d71bc87a8ec6e1346f7015d91ea7979e627e1e897ed026385f"
FORK_LOG = "30bca85fb56f359f8d532e7d1373414a9fa34ef8eae6cc7588132c103be0ba52"
FORK_SECONDS = 6891.212736223
FORK_CE = {4000: 3.378692887723446, START: 3.3743262365460396}
PRODUCTION = {5750: 3.3232519403100014, 6000: 3.3180264085531235}
GEOMETRY = 3.3317217752337456
PARENT_HASHES = {"control": PARENT_SHA, EXTEND: FORK_SHA, cd.ARM: cd.SHA}
PREFIX_SECONDS = {"control": PARENT_SECONDS, "double": 0., EXTEND: FORK_SECONDS, cd.ARM: cd.PAID}
# Arm clocks include the inherited prefix in the control, even on recovery.
LIMIT = {"double": 10200., "control": PARENT_SECONDS + 3100., EXTEND: FORK_SECONDS + 3600.,
         cd.ARM: tc.MTP_RUNTIME}
CHECKPOINT_BYTES = 1_410_000_000


def recipe(arm):
    if arm not in LIMIT:
        raise ValueError("Unknown joint-rate arm")
    factor = 1 if arm == "control" else 2
    return dict(tc.DENSE_RECIPE, lr=factor*.0006, muon_lr=factor*.0008)


def validate(args):
    arm = args.joint_study
    extension = arm == EXTEND
    if (args.dense_endpoint != (HORIZON if arm in (EXTEND, cd.ARM) else END) or args.accelerator != "fp16" or
            not args.range_scaled_mlp or args.future_supervision != "candidate" or
            args.stop_after_update != (STOP if extension else None) or not args.normuon or not args.track_c or
            bool(args.branch_from) != (arm in PARENT_HASHES and not args.resume) or
            any(getattr(args, k) != v for k,v in recipe(arm).items())):
        raise ValueError("Joint-rate study requires its exact arm, origin, rates, schedule and stop bound")


def contract(arm):
    if arm == cd.ARM:
        return dict(arm=arm, recipe=recipe(arm), **cd.contract())
    if arm == EXTEND:
        return dict(arm=arm, cooldown_after=HORIZON-2750, endpoint=HORIZON, stop_after=STOP,
                    parent=FORK_SHA, baseline_lock=FORK_LOCK, recipe=recipe(arm),
                    reference={str(k):v for k,v in PRODUCTION.items()}, geometry=GEOMETRY,
                    limit_seconds=LIMIT[arm])
    return dict(arm=arm, cooldown_after=START, endpoint=END, parent=PARENT_SHA if arm == "control" else None,
                baseline_lock=PARENT_LOCK, reference={str(k):v for k,v in REFERENCE.items()},
                limit_seconds=LIMIT[arm], recipe=recipe(arm))


def check_extension_parent(ckpt, digest, sources):
    s = ckpt["track_c"]
    old = s["sources"]
    prior = s["future_supervision"]
    changed = {"train.py", "track_c.py", "future_run.py", "joint_study.py"}
    if (digest != FORK_SHA or s["run_id"] != FORK_RUN or ckpt["step"]+1 != START
            or not s["exposure_exact"] or s["replay_bound"] or s["first"] is not None
            or s["previous"]["loss"] != FORK_CE[START] or prior["gate_stop"]
            or prior["preflight_sha256"] != FORK_LOCK or prior["window_ce4000"] != FORK_CE[4000]
            or (prior["second"], prior["third"]) != AUX or prior["frozen5750"] is not None
            or ckpt["args"]["joint_study"] != "double" or ckpt["args"]["dense_endpoint"] != END
            or ckpt["schedule"]["cooldown_start"] != START or "cuda_rng" not in ckpt
            or ckpt["loader_states"]["stage1"]["pos"] != START * 163840
            or ckpt["loader_states"]["sampled_softmax"]["sweep_offset"] != 229
            or old.keys() != sources.keys() or any(old[k] != sources[k] for k in old.keys()-changed)):
        raise ValueError("Expected the intact doubled-rate bccff6d state at update 4250")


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
    if arm == cd.ARM:
        return cd.check_capacity(out)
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
