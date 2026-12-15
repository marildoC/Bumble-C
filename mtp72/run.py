"""Segmented training log, conservative replay accounting and validation checkpoints."""
import json
import os
import time
import uuid

import torch

from .engine import Health
from .recipe import CAP, GRID, TARGET, TOKENS
from .state import publish


class Log:
    def __init__(self, path, start):
        self.path = path
        self.start = start

    def emit(self, event, **fields):
        record = dict(event=event, elapsed_seconds=time.monotonic() - self.start, **fields)
        line = json.dumps(record, allow_nan=False)
        with self.path.open("a", encoding="utf-8") as log:
            log.write(line + "\n")
        print(line, flush=True)


def checkpoint_roles(index, plan, done, ce, exact):
    roles = []
    if done == plan.switch:
        roles.append("before_cooldown")
    if done == plan.updates:
        roles.append("final")
    if ce is not None:
        if "best" not in index or ce < index["best"]["ce"]:
            roles.append("best")
        if exact and "target" not in index and ce <= TARGET:
            roles.append("target")
    return roles


def replay_bound(out, parent_update, restored):
    # Reserve one whole update before issuing any of its four microbatches.
    # An interruption may have consumed less. Never silently omit repeated work.
    issued = sum(p.stat().st_size for p in (out / "segments").glob("*/issued.bin"))
    extra = parent_update + issued - restored
    if extra < 0:
        raise ValueError("Incomplete exposure journal. Restore the entire original run directory.")
    return extra * TOKENS


def run(engine, plan, config, index, out, start, previous):
    parent = config["parent"]
    inherited = parent["update"] if parent else 0
    replay = replay_bound(out, inherited, engine.done)
    if plan.updates * TOKENS + replay > CAP * TOKENS:
        raise ValueError("Resume would exceed the training-token cap after counting replay")
    segment = out / "segments" / uuid.uuid4().hex
    segment.mkdir(parents=True)
    log = Log(segment / "metrics.jsonl", start)
    monitor = Health(log, previous)
    log.emit("start", update=engine.done, replay_bound=replay, parent=parent,
             process_start_unix=time.time() - (time.monotonic() - start),
             gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
             cuda=torch.version.cuda, **plan.describe())
    engine.compile()
    window = time.monotonic()
    losses = []
    with (segment / "issued.bin").open("xb", buffering=0) as issued:
        while engine.done < plan.updates:
            issued.write(b"x")
            metrics = engine.update(plan)
            done = engine.done
            monitor.record_clip(done, metrics["grad_norm"])
            if monitor.peak_clips >= 10:
                raise FloatingPointError(f"Ten consecutive clipped updates through {done}")
            validate = done % GRID == 0 or done == plan.updates
            save = validate or done == plan.switch
            losses.append(metrics.pop("loss"))
            if done % engine.args.log_interval == 0 or save or done == 1:
                duration = time.monotonic() - window
                log.emit("training", update=done, tokens=done * TOKENS,
                         training_loss=sum(losses) / len(losses),
                         tokens_per_second=len(losses) * TOKENS / duration,
                         peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                         peak_reserved_bytes=torch.cuda.max_memory_reserved(), **metrics)
                losses.clear()
                window = time.monotonic()
            if not save:
                continue

            ce = None
            if validate:
                ce = engine.validate(monitor)
                log.emit("validation", update=done, tokens=done * TOKENS, ce=ce,
                         replay_bound=replay, target_ce=TARGET)
                if monitor.unhealthy(done):
                    raise FloatingPointError(f"Numerical health stop at {done}")
            roles = checkpoint_roles(index, plan, done, ce, replay == 0)
            counters = dict(run_id=config["run_id"], segment=segment.name,
                            tokens=done * TOKENS, replay_bound=replay, exposure_exact=replay == 0,
                            future_supervision=monitor.state())
            os.fsync(issued.fileno())
            index = publish(out, index, roles, done, ce,
                            lambda path: engine.save(path, plan, counters))
            log.emit("checkpoint", roles=["latest", *roles], **index["latest"])
            window = time.monotonic()
    log.emit("finished", update=engine.done, best=index["best"], target=index.get("target"))
