"""Accounting and the predeclared six-thousand-update decision for the dense study."""
import json
import math

import future_supervision as fs
import track_c as tc
from validation_reference import sha256_file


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
        self.complementary = args.future_supervision == "complementary"
        self.candidate = args.future_supervision != "control"
        self.limit_seconds = 21600.0 if self.complementary else fs.LIMIT_SECONDS
        self.horizon = args.dense_endpoint
        self.cooldown = self.horizon - 2750
        self.meter = meter
        self.data = data
        out = meter.out
        receipt = json.loads((out/"preflight.json").read_text())
        ref_path = out/"gate-reference.json"
        self.reference_sha = sha256_file(ref_path)
        self.reference = json.loads(ref_path.read_text())
        grid = fs.MTP_GRID if self.complementary else fs.REFERENCE_GRID
        checkpoint_sha = fs.MTP_6000_SHA if self.complementary else tc.SHORT_PARENT_SHA
        if (receipt["horizon"] != self.horizon or receipt["gate_reference_sha256"] != self.reference_sha
                or self.reference["parent_sha256"] != checkpoint_sha
                or self.reference["panel_sha256"] != fs.PANEL_SHA
                or self.reference["split"] != fs.GATE_SPLIT or meta["bos_token_id"] != fs.BOS
                or self.reference["corpus_manifest_sha256"] != sha256_file(data/tc.MANIFEST)
                or self.reference["grid_ce"] != {str(k):v for k,v in grid.items()}
                or (self.complementary and (self.reference["panel_ce"] != fs.MTP_PANEL_CE
                    or receipt.get("mode") != "complementary" or self.horizon != 9250))
                or not math.isfinite(self.reference["panel_ce"])):
            raise ValueError("Horizon, corpus or reference differs from the preflight lock")
        if self.complementary:
            panel = out.parent / "track_c_passage_readout" / "geometry-panels.json"
            if self.reference["offsets"] != fs.panel_offsets(panel, data):
                raise ValueError("Comparison panel offsets differ from the frozen selection")
        self.rates = receipt["steady_seconds"]
        self.journal = (out/"segments"/meter.segment/"training-exposures.tsv").open("x", buffering=1)
        self.update = 0
        self.second = self.third = 0
        self.gate_stop = False
        self.prior5750 = None

    def begin(self, n, counts):
        a,b = counts
        self.journal.write(f"issue\t{self.update}\t{n}\t{a}\t{b}\n")
        self.second += a
        self.third += b

    def complete(self):
        self.journal.write(f"done\t{self.update}\n")

    def state(self):
        return dict(second=self.second, third=self.third, frozen5750=self.prior5750,
                    gate_reference_sha256=self.reference_sha, gate_stop=self.gate_stop)

    def restore(self, state):
        if state["gate_reference_sha256"] != self.reference_sha:
            raise ValueError("Changed evidence gate on resume")
        if state["gate_stop"]:
            raise ValueError("This checkpoint stopped at the autonomous learning decision")
        self.second, self.third = state["second"], state["third"]
        self.prior5750 = state["frozen5750"]

    def gate(self, done, val_loss, model, device, dtype):
        if not self.candidate:
            return False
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
        if not all(map(math.isfinite, (self.prior5750, val_loss, ce))):
            raise ValueError("Nonfinite post-withdrawal evidence")
        # The complementary proposal follows a matched trajectory to its endpoint.
        stop = not self.complementary and fs.learning_futile(self.prior5750,val_loss,ce,ref)
        self.gate_stop = stop
        self.meter.emit("learning_decision",step=done, frozen5750=self.prior5750, frozen6000=val_loss,
                        reference_frozen=self.reference["grid_ce"],panel_ce=ce,reference_panel_ce=ref,
                        comparison_seconds=time.perf_counter()-start, panel_rows=256,stop=stop,
                        reference_sha256=self.reference_sha)
        return stop
