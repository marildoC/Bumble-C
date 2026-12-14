"""Approved allocation, measured timing gate, and the scored trajectory's spending rule."""
import hashlib
import os
import json
import math
from pathlib import Path
from statistics import median

import track_c as tc

TOTAL = 26_100.
TRAIN = 23_400.
PREFLIGHT = 1_500.
ENDPOINT = 1_200.
RESERVE = 120.
BATCH = 163_840
GPU = os.environ.get("MINIPLE_GPU_UUID", "")


def grid_through(step):
    return [*range(250, step+1, 250), *([18310] if step >= 18310 else [])]


def projection(steady, cold_extra, evaluation, checkpoint, horizon=16000):
    saves = set(range(1000,horizon+1,1000)) | {horizon}
    saves.update(x for x in (9155,12817) if x <= horizon)
    return cold_extra + steady*horizon + len(grid_through(horizon))*evaluation + len(saves)*checkpoint


def receipt_seconds(out):
    total = 0.
    for start in out.glob("preflight-*.start"):
        end = start.with_suffix(".seconds")
        if not end.is_file():
            raise ValueError(f"Incomplete preflight receipt: {start.name}")
        elapsed = float(end.read_text())
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("Invalid preflight receipt")
        total += elapsed
    return total


def envelope(curves, step, last, recent_gain):
    archive = max(points[step]-min(v for k,v in points.items() if step <= k <= last)
                  for points in curves.values())
    return max(archive, recent_gain*(last-step)/1000.)


def same_measurement(measured, launched):
    """Reuse a measured clean tree after a reporting/provenance-only revision."""
    import ast
    import subprocess
    root = Path(__file__).resolve().parent
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=root,text=True)
    if git("status","--porcelain","--untracked-files=no").strip():
        return False
    if measured == launched:
        return True
    changes = git("diff","--name-only",measured,launched).splitlines()
    if any(p not in ("experiment_report.py","multirate_budget.py") and not p.startswith("tests/")
           for p in changes):
        return False
    # The estimator, spending decisions, thresholds, receipts and imports must match.
    # Only the post-measurement admission check is revised.
    def terms(rev):
        tree = ast.parse(git("show",rev+":multirate_budget.py"))
        return [ast.dump(n) for n in tree.body if getattr(n,"name",None)
                not in ("allowance","same_measurement")]
    return terms(measured) == terms(launched)


def allowance(out, facts):
    gate = json.loads((out/"feasibility.json").read_text())
    spent = receipt_seconds(out)
    if (spent <= 0 or spent > PREFLIGHT or not gate["passed"] or not same_measurement(gate["revision"], facts["revision"])
            or gate["gpu_uuid"] != facts["gpu"]["uuid"] or gate["gpu_uuid"] != GPU
            or gate["corpus"] != facts["corpus"] or gate["projected_16000_s"] > TRAIN
            or gate["curves_sha256"] != hashlib.sha256((out/"funding-curves.json").read_bytes()).hexdigest()):
        raise ValueError("Missing or incompatible multirate feasibility evidence")
    prior = 0.
    attempts = out/"attempts.jsonl"
    if attempts.exists():
        for line in attempts.read_text().splitlines():
            segment = json.loads(line)["segment"]
            cost = json.loads((out/"segments"/segment/"exit.json").read_text())["seconds"]
            if not math.isfinite(cost) or cost < 0:
                raise ValueError("Unreconciled training expense")
            prior += cost
    limit = min(TRAIN,TOTAL-spent-ENDPOINT)
    if limit-prior <= RESERVE:
        raise ValueError("Insufficient remaining principal allocation")
    return limit,prior


class Spending:
    def __init__(self, meter):
        self.meter = meter
        env = meter.environment
        self.limit = env["training_allowance"]
        self.prior = env["prior_training_seconds"]
        self.gate = json.loads((meter.out/"feasibility.json").read_text())
        self.curves = {name:{int(k):v for k,v in pts.items()} for name,pts in
                       json.loads((meter.out/"funding-curves.json").read_text()).items()}
        self.rates = []
        self.losses = {}
        self.last = None
        self.bad = False
        self.loaded = False

    def decide(self, done, tokens, stop_step, target, grid, ce):
        if target:
            return "qualifying_checkpoint"
        if (self.meter.out/"interrupt.request").exists():
            return "planned_interruption"
        if not self.loaded:
            self.loaded = True
            rows = tc.surviving(tc.events(self.meter.out))
            self.losses = {r["step"]:r["loss"] for r in rows if r["event"]=="validation"}
            history = [r for r in rows if r["event"]=="funding_review"]
            self.bad = bool(history and history[-1]["miss"])
        now = self.meter.now()
        left = self.limit-self.prior-now
        if grid is not None:
            self.losses[done] = ce
            if self.last and done-self.last[0]==250:
                self.rates = (self.rates+[(now-self.last[1])/250])[-2:]
            self.last = done,now
        fallback = self.gate["steady_s"] + self.gate["validation_s"]/250 + self.gate["checkpoint_s"]/1000
        rates = self.rates or [fallback]
        next_grid = min(stop_step, done + max(1,math.ceil((tc.GRID-(tokens%tc.GRID))/BATCH)))
        if left <= RESERVE or ((grid is not None or not self.rates) and
                left < (next_grid-done)*max(rates)+RESERVE):
            return "principal_time_allowance"
        if grid is None or done<4000 or done%1000 or done-1000 not in self.losses:
            return None
        last = min(stop_step,done + int(max(0,left-RESERVE)/min(rates)))
        last = max([done, *grid_through(last)])
        gain = envelope(self.curves,done,last,self.losses[done-1000]-ce)
        miss = ce-gain > tc.TARGET+.02
        self.meter.emit("funding_review",step=done,tokens=self.meter.tokens,affordable=last,
                        remaining_gain=gain,miss=miss,previous_miss=self.bad)
        stop = miss and self.bad
        self.bad = miss
        return "learning_futility" if stop else None
