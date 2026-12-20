"""Dense-study accounting, frozen comparison points and stopping decisions."""
from contextlib import contextmanager
import json
import math

import future_supervision as fs
import track_c as tc
from validation_reference import sha256_file


# Frozen, full-vocabulary results from the healthy MTP trajectory.
WINDOW_REFERENCE = {4000: 3.396095499396324, 4250: 3.3872042819857597}
WINDOW_MARGIN = 0.005


def window_result(first, last):
    if not all(math.isfinite(x) for x in (first, last)):
        raise ValueError("Missing or nonfinite matched window validation")
    deficits = {k: v - WINDOW_REFERENCE[k] for k, v in ((4000, first), (4250, last))}
    return dict(first_ce=first, last_ce=last, parent_ce=WINDOW_REFERENCE, deficits=deficits,
                margin=WINDOW_MARGIN, passes_ce_gate=last < first and max(deficits.values()) <= WINDOW_MARGIN)


def prior_exposures(out, anchor, completed, current, micro_size):
    """Charge all discarded microbatches; an interrupted update remains explicitly uncertain."""
    segments = [json.loads(s)["segment"] for s in (out/"attempts.jsonl").read_text().splitlines()]
    names = segments[segments.index(anchor):segments.index(current)]
    count, exact = 0, True
    for name in names:
        journal = out/"segments"/name/"training-exposures.tsv"
        if not journal.exists():
            if any(r["segment"] == name and r["event"] == "training_start" for r in tc.events(out)):
                raise ValueError("Missing exposure journal for a training segment")
            continue
        pending = []
        with journal.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    # The partial line may have been another issued microbatch.
                    count += micro_size
                    exact = False
                    break
                kind, u, *fields = line.split()
                step = int(u)
                if name == anchor and step <= completed:
                    continue
                if kind == "issue":
                    tokens, second, third = map(int, fields)
                    if tokens != micro_size or not 0 <= third <= second <= tokens:
                        raise ValueError("Invalid training exposure journal entry")
                    count += tokens
                    pending.append(step)
                elif kind == "done":
                    if pending != [step] * 4:
                        raise ValueError("Incomplete logical update in exposure journal")
                    pending.clear()
                else:
                    raise ValueError("Unknown exposure journal entry")
        exact &= not pending
    return count, exact


class FutureRun:
    def __init__(self, args, meter, data, meta):
        self.candidate = args.future_supervision == "candidate"
        self.matched = bool(getattr(args, "matched_schedule", False))
        if self.matched:
            # Reference schedule: train.py keeps its own horizon and cooldown. No preflight
            # receipt, paired window, learning gate or clock budget applies. The accelerator
            # keeps its clipping and numerical-health stops, part of the method itself.
            self.horizon = self.cooldown = None
            self.joint = self.fork_lock = None
            self.meter, self.data = meter, data
            self.reference_sha = self.reference = None
            self.window = False
            self.accelerated = bool(getattr(args, "accelerator", None))
            self.paired = False
            self.consecutive_clips = self.peak_clips = self.gate_warnings = 0
            self.health = {}
            self.health_stop = False
            self.preflight_sha = None
            self.rates = {}
            self.journal = (meter.out/"segments"/meter.segment/"training-exposures.tsv").open("x", buffering=1)
            self.update = 0
            self.second = self.third = 0
            self.gate_stop = False
            self.prior5750 = None
            self.window_first = None
            return
        self.horizon = args.dense_endpoint
        self.joint = getattr(args, "joint_study", None)
        self.fork_lock = None
        self.cooldown = self.horizon - 2750
        if self.joint:
            import joint_study as joint
            joint.validate(args)
            self.cooldown = joint.contract(self.joint)["cooldown_after"]
            if args.branch_from:
                self.fork_lock = joint.contract(self.joint)["baseline_lock"]
        self.meter = meter
        self.data = data
        out = meter.out
        receipt = json.loads((out/"preflight.json").read_text())
        ref_path = out/"gate-reference.json"
        self.reference_sha = sha256_file(ref_path)
        self.reference = json.loads(ref_path.read_text())
        self.window = bool(getattr(args, "range_scaled_mlp", False) and args.stop_after_update == 4250)
        self.accelerated = bool(getattr(args, "accelerator", None))
        self.paired = self.window or self.accelerated
        self.consecutive_clips = self.peak_clips = self.gate_warnings = 0
        self.health = {}
        self.health_stop = False
        if receipt.get("joint_study") != (joint.contract(self.joint) if self.joint else None):
            raise ValueError("Mismatched joint-rate study lock")
        if self.accelerated or "acceleration" in receipt:
            expected = dict(execution=tc.execution_profile(args), sources=meter.sources,
                            reference_ce={str(k): v for k, v in WINDOW_REFERENCE.items()}, margin=WINDOW_MARGIN)
            if self.accelerated and args.accelerator in tc.SINGLE_DECODER:
                expected["recipe"] = joint.recipe(self.joint) if self.joint else tc.DENSE_RECIPE
                if any(getattr(args, k) != v for k,v in expected["recipe"].items()):
                    raise ValueError("Changed the measured optimizer, data or batch schedule")
                if (not receipt.get("precision_sha256") or
                        not 0 < receipt["forecast_seconds"] <= tc.MTP_RUNTIME):
                    raise ValueError("Missing numerical verification or invalid time forecast")
            if (not self.accelerated or self.reference_sha != tc.MTP_GATE_SHA
                    or receipt.get("acceleration") != expected):
                raise ValueError("Accelerator configuration differs from measured profile")
        if self.window or "range_window" in receipt:
            expected = dict(execution=tc.RANGE_PROFILE, stop_update=4250, parent_sha256=tc.MTP_PREFIX_SHA,
                            reference_ce={str(k): v for k, v in WINDOW_REFERENCE.items()},
                            margin=WINDOW_MARGIN, sources=meter.sources)
            if (not self.window or not self.candidate or self.horizon != 9250
                    or not (args.branch_from or args.resume) or self.reference_sha != tc.MTP_GATE_SHA
                    or receipt.get("range_window") != expected):
                raise ValueError("Bounded window differs from the locked healthy MTP experiment")
        if (receipt["horizon"] != self.horizon or receipt["gate_reference_sha256"] != self.reference_sha
                or self.reference["parent_sha256"] != tc.SHORT_PARENT_SHA
                or self.reference["panel_sha256"] != fs.PANEL_SHA
                or self.reference["split"] != fs.GATE_SPLIT or meta["bos_token_id"] != fs.BOS
                or self.reference["corpus_manifest_sha256"] != sha256_file(data/tc.MANIFEST)
                or self.reference["grid_ce"] != {str(k):v for k,v in fs.REFERENCE_GRID.items()}
                or not math.isfinite(self.reference["panel_ce"])):
            raise ValueError("Horizon, corpus or reference differs from the preflight lock")
        self.preflight_sha = sha256_file(out / "preflight.json")
        self.rates = receipt["steady_seconds"]
        self.journal = (out/"segments"/meter.segment/"training-exposures.tsv").open("x", buffering=1)
        self.update = 0
        self.second = self.third = 0
        self.gate_stop = False
        self.prior5750 = None
        self.window_first = None

    def begin(self, n, counts):
        a,b = counts
        self.journal.write(f"issue\t{self.update}\t{n}\t{a}\t{b}\n")
        self.second += a
        self.third += b

    def complete(self):
        self.journal.write(f"done\t{self.update}\n")

    def state(self):
        state = dict(second=self.second, third=self.third, frozen5750=self.prior5750,
                     gate_reference_sha256=self.reference_sha, gate_stop=self.gate_stop)
        if self.accelerated:
            state.update(consecutive_clips=self.consecutive_clips, peak_clips=self.peak_clips,
                         gate_warnings=self.gate_warnings, preflight_sha256=self.preflight_sha)
        if self.paired:
            state["window_ce4000"] = self.window_first
        return state

    def restore(self, state):
        if state["gate_reference_sha256"] != self.reference_sha:
            raise ValueError("Changed evidence gate on resume")
        if state["gate_stop"]:
            raise ValueError("This checkpoint stopped at the autonomous learning decision")
        self.second, self.third = state["second"], state["third"]
        self.prior5750 = state["frozen5750"]
        self.window_first = state.get("window_ce4000")
        if self.accelerated:
            expected_lock = getattr(self, "fork_lock", None) or self.preflight_sha
            if state.get("preflight_sha256") != expected_lock:
                raise ValueError("Accelerator preflight changed across resume")
            self.consecutive_clips = state["consecutive_clips"]
            self.peak_clips = state["peak_clips"]
            self.gate_warnings = state["gate_warnings"]

    def record_clip(self, step, norm):
        begin = 63 if getattr(self, "joint", None) else 3000
        self.consecutive_clips = self.consecutive_clips + 1 if step >= begin and norm > 1. else 0
        self.peak_clips = max(self.peak_clips, self.consecutive_clips)

    @contextmanager
    def health_probe(self, model):
        """Observe the first ordinary validation batch, without another forward."""
        import torch
        values = {}
        def projection(module, args, output):
            if "projection_rms" not in values:
                values["projection_rms"] = output.float().square().mean(-1).sqrt().median()
        def features(module, args):
            if "feature_share" not in values:
                power = args[0].float().square().sum((0, 1))
                values["feature_share"] = power.max() / power.sum().clamp_min(1.e-30)
        last = model.blocks[-1]
        hooks = [last.ple.out_proj.register_forward_hook(projection),
                 last.mlp.fc2.register_forward_pre_hook(features)]
        try:
            yield
        finally:
            for hook in hooks:
                hook.remove()
        with torch.no_grad():
            gates = torch.stack([b.ple.gate.weight.norm() for b in model.blocks])
            ratios = gates[-3:] / gates.quantile(.5).clamp_min(1.e-30)
            rows = last.mlp.fc1.weight.norm(dim=1)
            values["max_row_ratio"] = rows.max() / rows.square().mean().sqrt().clamp_min(1.e-30)
            self.health = {k: float(v) for k,v in values.items()}
            self.health["late_gate_ratios"] = ratios.tolist()

    def unhealthy(self, done):
        ratios = self.health["late_gate_ratios"]
        # Healthy late projection medians were 14–27, the damaged update
        # 3000 exceeded 490. Require persistence across evaluations.
        warning = done >= 3000 and (max(ratios) > 1.5 or (not self.matched and self.health.get("projection_rms", 0.) > 128.))
        self.gate_warnings = self.gate_warnings + 1 if warning else 0
        stop = (self.gate_warnings >= 2 or self.peak_clips >= 10 or
                (done >= 3000 and self.health["feature_share"] > .5))
        self.meter.emit("accelerator_health", step=done, longest_clipping_run=self.peak_clips,
                        repeated_gate_warnings=self.gate_warnings, stop=stop, **self.health)
        self.peak_clips = self.consecutive_clips
        return stop

    def gate(self, done, val_loss, model, device, dtype):
        if not self.candidate:
            return False
        if self.accelerated and self.unhealthy(done):
            self.health_stop = True
            self.gate_stop = True
            return True
        if self.matched:
            return False
        if self.paired and done == 4000:
            self.window_first = val_loss
        if self.paired and done == 4250:
            if self.window_first is None:
                raise ValueError("Missing frozen update-4000 validation for the paired window")
            if self.joint:
                # The rates themselves are under test. Score the difference again
                # after both arms have completed the identical full-head schedule.
                from joint_study import REFERENCE, AUX
                if (self.second, self.third) != AUX or not all(map(math.isfinite,(self.window_first,val_loss))):
                    raise ValueError("Invalid joint-rate fork")
                self.meter.emit("joint_rate_fork", step=done, frozen4000=self.window_first,
                                frozen4250=val_loss, reference=REFERENCE)
                return False
            decision = window_result(self.window_first, val_loss)
            self.meter.emit("range_window_decision", step=done, **decision)
            self.gate_stop = not decision["passes_ce_gate"]
            return self.gate_stop
        if done == 5750:
            self.prior5750 = val_loss
        if done != 6000:
            return False
        if self.prior5750 is None:
            raise ValueError("Missing scheduled update-5750 comparator")
        import time
        start = time.perf_counter()
        ce = fs.panel_ce(model, self.data, self.reference["offsets"], device, dtype)
        ref = self.reference["panel_ce"]
        stop = fs.learning_futile(self.prior5750,val_loss,ce,ref)
        self.gate_stop = stop
        if getattr(self, "joint", None) == "extend":
            from joint_study import PRODUCTION, GEOMETRY
            gains = [PRODUCTION[5750] - self.prior5750, PRODUCTION[6000] - val_loss]
            self.meter.emit("production_comparison", step=done, paired_gains=gains,
                            mean_gain=sum(gains)/2, geometry_gain=GEOMETRY-ce,
                            projection_review=bool(self.gate_warnings))
        self.meter.emit("learning_decision",step=done, frozen5750=self.prior5750, frozen6000=val_loss,
                        reference_frozen=fs.REFERENCE_GRID,panel_ce=ce,reference_panel_ce=ref,
                        comparison_seconds=time.perf_counter()-start, panel_rows=256,stop=stop,
                        reference_sha256=self.reference_sha)
        return stop
