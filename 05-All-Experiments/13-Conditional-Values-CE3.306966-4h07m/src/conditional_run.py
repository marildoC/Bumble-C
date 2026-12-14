"""Locked continuation and post-withdrawal decision for conditional value supervision."""
import json
import math
from pathlib import Path
import statistics

import conditional_values as cv
from future_supervision import BOS
import track_c as tc
from validation_reference import sha256_file

EARLY_EVENTS = (489707143, 244361269)
REFERENCE_FROZEN = {6250:3.3033306896686554, 6500:3.3040519431233406}
REFERENCE_ORDERED = 3.0945184745788574


class FirstValueBackward:
    """Observe the historical outputs consumed by the first real auxiliary loss."""
    def __init__(self, forward):
        self.forward = forward
        self.measurements = {}

    def __call__(self, *args, **kwargs):
        loss, history = self.forward(*args, **kwargs)
        auxiliary_history = []
        for layer, (key, value) in enumerate(history, start=15):
            if key.requires_grad or not value.requires_grad:
                raise ValueError("Invalid live historical reader gradient contract")
            def observe(grad, block=layer):
                direct = grad.detach().float().flatten(2)
                self.measurements[block] = (direct.norm(), direct.abs().amax(-1).count_nonzero())
            # Only the sparse reader consumes this identity view, so the recorded
            # adjoint excludes ordinary attention even if a compiler exposes an alias.
            side = value.view_as(value)
            side.register_hook(observe)
            auxiliary_history.append((key, side))
        return loss, tuple(auxiliary_history)

    def receipt(self, sites):
        if set(self.measurements) != {15,16,17,18}:
            raise ValueError("Missing compiled historical value derivative")
        rows = {str(layer):dict(norm=float(norm), active_positions=int(n))
                for layer,(norm,n) in sorted(self.measurements.items())}
        if any(not (0 < row["norm"] < math.inf and 0 < row["active_positions"] <= 2*sites)
               for row in rows.values()):
            raise ValueError(f"Invalid historical value derivative support: {rows}")
        return rows


def ordinary_windows(rows):
    """Keep replayed measurements in the ledger but compare one surviving ordered trajectory."""
    means, counts = [0.] * 5, [0] * 5
    cursor = 6000
    for row in tc.surviving(rows):
        if row["event"] != "train" or not 6000 < row["step"] <= 6500:
            continue
        n = row["averaged_steps"]
        start, end = row["step"]-n, row["step"]
        group = (end-6001)//100
        if start != cursor or start < 6000+100*group or row["candidate_min"] != 10240 or row["candidate_max"] != 10240:
            raise ValueError("Nonmatching ordered ordinary-CE window")
        means[group] += n * row["ordinary_training_ce"]
        counts[group] += n
        cursor = end
    if counts != [100]*5:
        raise ValueError("Incomplete post-withdrawal evidence")
    return [v/100 for v in means]


def learning_decision(frozen, ordered):
    # Positive differences favor the candidate. The five 100-update blocks measure
    # run-local stability, not an independent-seed confidence interval.
    gain, grid = statistics.mean(ordered), statistics.mean(frozen)
    se = statistics.stdev(ordered)/math.sqrt(len(ordered))
    if not all(map(math.isfinite, [*ordered,*frozen])):
        raise ValueError("Nonfinite gate evidence")
    stable_order = gain >= max(.002,2*se) and sum(x>0 for x in ordered)>=4
    stable_grid = grid >= .002 and min(frozen)>=-.001
    go = (stable_order and grid>=-.0005 and max(frozen)>0) or (stable_grid and gain>=-.0005)
    return dict(continue_training=go, mean_ordered_gain=gain,mean_frozen_gain=grid,
                block_standard_error=se,ordered_gains=ordered,frozen_gains=frozen,
                strong_ordered=stable_order,strong_frozen=stable_grid)


class ValueRun:
    candidate = False
    horizon, cooldown = 9250, 6500
    second, third = EARLY_EVENTS

    def __init__(self,args,meter,data,meta):
        out=meter.out
        plan=json.loads((out/"experiment.json").read_text())
        cost=out/"shared-cost/preflight.json"
        receipt=json.loads(cost.read_text())
        self.denominator=receipt["selected_denominator"]
        if (self.denominator not in (8,16) or args.dense_endpoint != self.horizon or meta["bos_token_id"] != BOS
                or receipt["parent_sha256"] != cv.PARENT_SHA or receipt["parameters"] != 146496016
                or not receipt["shared_decoder_graph"] or receipt["cue_reuse"] != "update"
                or sha256_file(cost) != plan["preflight_sha256"]
                or receipt["source_sha256"] != sha256_file(Path(cv.__file__))
                or receipt["model_sha256"] != sha256_file(Path(__file__).with_name("model.py"))):
            raise ValueError("The continuation differs from its measured model or approved horizon")
        self.rates={"ordinary":receipt["projections"][str(self.denominator)]["steady_ordinary"]}
        self.reference_sha=sha256_file(out/"gate-reference.json")
        self.reference=json.loads((out/"gate-reference.json").read_text())
        if (self.reference_sha != plan["gate_reference_sha256"]
                or self.reference["frozen"] != {str(k):v for k,v in REFERENCE_FROZEN.items()}
                or abs(statistics.mean(self.reference["ordered"])-REFERENCE_ORDERED)>1e-10
                or plan["data_manifest_sha256"] != sha256_file(data/tc.MANIFEST)):
            raise ValueError("Gate reference or corpus changed")
        self.meter=meter
        self.journal=(out/"segments"/meter.segment/"training-exposures.tsv").open("x",buffering=1)
        self.update=0
        self.conditional=self.cue_forwards=0
        self.frozen6250=None
        self.gate_stop=False

    def begin(self,n,counts):
        events, cues=counts
        self.journal.write(f"issue\t{self.update}\t{n}\t{events}\t{cues}\n")
        self.conditional+=events
        self.cue_forwards+=cues

    def complete(self):
        self.journal.write(f"done\t{self.update}\n")

    def state(self):
        return dict(second=self.second,third=self.third,conditional=self.conditional,cue_forwards=self.cue_forwards,
                    frozen6250=self.frozen6250,gate_stop=self.gate_stop,gate_reference_sha256=self.reference_sha,
                    denominator=self.denominator)

    def restore(self,state):
        if (state["gate_stop"] or state["gate_reference_sha256"] != self.reference_sha or
                state["denominator"] != self.denominator or (state["second"], state["third"]) != EARLY_EVENTS):
            raise ValueError("Cannot resume a stopped or incompatible conditional study")
        self.conditional,self.cue_forwards=state["conditional"],state["cue_forwards"]
        self.frozen6250=state["frozen6250"]

    def gate(self,done,val_loss,model,device,dtype):
        if done == 6250:
            self.frozen6250=val_loss
        if done != 6500:
            return False
        if self.frozen6250 is None:
            raise ValueError("Missing post-withdrawal validation at 6250")
        windows=ordinary_windows(tc.events(self.meter.out))
        frozen=[REFERENCE_FROZEN[6250]-self.frozen6250,REFERENCE_FROZEN[6500]-val_loss]
        decision=learning_decision(frozen,[a-b for a,b in zip(self.reference["ordered"],windows)])
        self.gate_stop=not decision["continue_training"]
        self.meter.emit("learning_decision",step=done, frozen6250=self.frozen6250,frozen6500=val_loss,
                        ordered_candidate=windows,reference_sha256=self.reference_sha,stop=self.gate_stop,**decision)
        return self.gate_stop

