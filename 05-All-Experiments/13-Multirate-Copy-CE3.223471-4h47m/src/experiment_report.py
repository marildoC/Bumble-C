"""Reconcile raw run evidence. No model loading, plotting, or GPU dependencies."""
import json
import math
from pathlib import Path

import track_c as tc
from validation_reference import sha256_file

ROOT = Path(__file__).resolve().parent
HEADLINES = {"hellaswag": "acc_norm", "piqa": "acc", "arc_easy": "acc", "arc_challenge": "acc_norm"}


def optional(path):
    return json.loads(path.read_text()) if path.exists() else {}


def parent_history(directory, parent, branch, ancestors, visiting, notes):
    prefix = []
    offset = 0.0
    if branch:
        offset = None
        match = next((Path(p) for p in ancestors if (Path(p)/"run_id").exists()
                      and (Path(p)/"run_id").read_text().strip() == parent["run_id"]), None)
        if match:
            source = analyze(match, ancestors, (*visiting, directory))
            # The parent can subsequently roll back. Use its recorded history as of the save.
            index = tc.restore_anchor(source["raw"], parent["segment"], parent["step"])
            if index is None:
                raise ValueError("Parent checkpoint update missing")
            saved = source["raw"][index]
            roles = saved.get("roles", [Path(parent["checkpoint"]).name])
            copies = [match/"segments"/parent["segment"]/role for role in roles]
            copies += [match/role for role in roles]
            if not any(path.is_file() and sha256_file(path) == parent["sha256"] for path in copies):
                raise ValueError("Parent checkpoint SHA256 could not be verified")
            prefix = source["prefix"] + tc.surviving(source["raw"][:index+1])
            if saved["event"] == "checkpoint":
                offset = saved["trajectory_seconds"]
            else:
                notes.append("Verified parent weights but missing save-completion time. Branch clock only.")
        else:
            notes.append("Parent prefix unavailable. Times shown for branch process only.")
    return prefix, offset


def process_history(directory, raw, run_id, offset):
    receipts = []
    segments = {}
    cumulative = offset
    order = directory/"attempts.jsonl"
    attempts = [json.loads(l)["segment"] for l in order.read_text().splitlines()] if order.exists() else []
    if len(set(attempts)) != len(attempts):
        raise ValueError("Duplicate process segment in launch history")
    by_segment = {}
    for row in raw:
        by_segment.setdefault(row.get("segment"), []).append(row)
    if run_id and not set(by_segment).issubset(attempts):
        raise ValueError("Missing launch history for instrumented segment")
    for sid in attempts:
        folder = directory/"segments"/sid
        env = optional(folder/"environment.json")
        end = optional(folder/"exit.json")
        rows = by_segment.get(sid, [])
        consumed = max((r.get("tokens", 0) for r in rows), default=0) - (rows[0].get("tokens", 0) if rows else 0)
        clean = bool(rows and rows[-1]["event"] in ("partial", "complete") and end.get("returncode") == 0)
        receipts.append(dict(segment=sid, **end, observed_tokens=consumed, complete_record=clean,
                             environment=f"segments/{sid}/environment.json"))
        if receipts[:-1] and "start_unix" in end and "end_unix" in receipts[-2]:
            receipts[-1]["downtime_since_previous_s"] = end["start_unix"] - receipts[-2]["end_unix"]
        segments[sid] = env
        for row in rows:
            row["trajectory_seconds"] = cumulative + row["seconds"] if cumulative is not None else None
        if cumulative is not None and "seconds" in end:
            cumulative += end["seconds"]
        else:
            cumulative = None
    return receipts, segments


def target_observation(rows, legacy=False):
    vals = [r for r in rows if r["event"] == "validation" and r.get("full_vocabulary")
            and (r.get("eligible") or (legacy and (r["tokens"] % tc.GRID == 0 or r["tokens"] == tc.CAP)))]
    for i, hit in enumerate(vals):
        if tc.qualifies(hit["loss"], hit.get("grid_tokens", hit["tokens"])):
            saved = next((r for r in rows if r["event"] == "checkpoint" and
                          r["step"] == hit["step"] and r["segment"] == hit.get("segment")
                          and "target.pt" in r["roles"]), None)
            return vals, hit, vals[i-1] if i else None, saved
    return vals, None, None, None


def time_categories(records, elapsed):
    parts = dict(setup=0., training=0., validation=0., checkpointing=0.)
    for row in records:
        if row["event"] == "training_start":
            parts["setup"] += row["seconds"]
        parts["training"] += row.get("training_seconds", 0)
        parts["validation"] += row.get("validation_seconds", 0)
        parts["checkpointing"] += row.get("checkpoint_seconds", 0)
    parts["other"] = elapsed-sum(parts.values()) if elapsed is not None else None
    return parts


def phase_rates(rows, steady=False):
    phase = {}
    for row in rows:
        if "training_seconds" not in row or (steady and not row["steady_window"]):
            continue
        key = ",".join(map(str, row["actual_widths"]))
        entry = phase.setdefault(key, dict(seconds=0., tokens=0))
        entry["tokens"] += row["window_tokens"]
        entry["seconds"] += row["training_seconds"]
    for entry in phase.values():
        entry["tokens_per_second"] = entry["tokens"]/entry["seconds"]
    return phase


def scoring_backend(start):
    args = start.get("args", {})
    if args.get("recipe") == "multirate-copy":
        if (start.get("model_config", {}).get("architecture_version") == 3
                and start.get("schedule", {}).get("vocabulary_objective") == "exact_conditional_copy"
                and args.get("sampled_softmax") == "off" and args.get("loss_backend") == "auto"):
            return "exact_conditional_copy"
        return None
    return "liger" if args.get("loss_backend") == "liger" else None


def attach_evaluations(directory, result, gpu_seconds):
    evaluation = result["evaluation"]
    notes = result["limitations"]
    evaluation["benchmarks"] = {}
    for filename in ("evaluation.json", "validation.json"):
        audit = optional(directory/filename)
        if not audit:
            continue
        if audit.get("device", "").startswith("cuda") and gpu_seconds is not None:
            duration = audit.get("evaluation_seconds")
            gpu_seconds = gpu_seconds + duration if duration is not None else None
        # Historical benchmark identity and harness settings were written to a sidecar.
        if filename == "evaluation.json" and not result["run_id"] and directory.parent == ROOT/"baselines":
            sidecar = optional(directory/"evaluation_metadata.json")
            audit = {**audit, "checkpoint_sha256": sidecar.get("checkpoint_sha256"),
                     "tokenizer_sha256": sidecar.get("tokenizer_sha256"),
                     "harness_install": {"commit_id": sidecar.get("harness_commit")}}
        if not evaluation.get("checkpoint_sha256") or audit.get("checkpoint_sha256") != evaluation["checkpoint_sha256"]:
            notes.append(f"{filename} lacks a verified match to the selected checkpoint.")
            continue
        if filename == "evaluation.json":
            evaluation["benchmark_outputs"].append(filename)
            pinned = optional(ROOT/"baselines/3b/evaluation_metadata.json")
            counts = {task: audit.get("n_samples", {}).get(task, {}).get("effective",
                            scores.get("sample_len")) for task,scores in audit["results"].items()}
            complete = (audit.get("limit") is None and audit.get("zero_shot")
                        and counts == pinned["examples"] and audit.get("tokenizer_sha256") == pinned["tokenizer_sha256"]
                        and (audit.get("harness_install") or {}).get("commit_id") == pinned["harness_commit"]
                        and audit.get("dataset_revisions") == optional(ROOT/"baselines/3b/evaluation.json")["dataset_revisions"])
            if complete:
                for task, metric in HEADLINES.items():
                    scores = audit["results"][task]
                    evaluation["benchmarks"][task] = dict(metric=metric, score=scores[f"{metric},none"],
                        stderr=scores.get(f"{metric}_stderr,none"), raw_acc=scores.get("acc,none"),
                        normalized_acc=scores.get("acc_norm,none"), samples=counts[task])
            else:
                notes.append("Downstream suite is partial or its pinned settings could not be verified.")
        else:
            evaluation["loss_audit"] = audit
            if (audit.get("sequences"), audit.get("sequence_length"), audit.get("batch_size"),
                audit.get("dtype"), audit.get("attention_backend"), audit.get("loss_backend"),
                audit.get("validation_sha256"), audit.get("tokenizer_sha256")) != (
                    128, 2048, 20, "torch.bfloat16", "flash", result["evaluation"].get("scoring_backend", "liger"),
                    result["data"]["validation_sha256"], result["data"]["tokenizer_sha256"]):
                notes.append("Checkpoint CE audit used different settings from the official 3090 evaluator.")
            elif (hit := evaluation.get("qualifying_evaluation")):
                evaluation["audit_minus_online_ce"] = audit["loss"] - hit["loss"]
                evaluation["audit_confirms_crossing"] = audit["loss"] <= tc.TARGET
                if audit["loss"] > tc.TARGET:
                    notes.append("The loss audit missed the online target. Resolve numerical parity before a claim.")
    return gpu_seconds


def analyze(directory, ancestors=(), visiting=()):
    directory = Path(directory).resolve()
    if directory in visiting:
        raise ValueError("Cycle in checkpoint lineage")
    raw = tc.events(directory)
    starts = [r for r in raw if r["event"] == "start"]
    first = starts[0] if starts else {}
    run_id = (directory / "run_id").read_text().strip() if (directory / "run_id").exists() else None
    parent = first.get("parent")
    branch = bool(parent and parent["run_id"] != run_id)
    notes = []
    prefix, offset = parent_history(directory, parent, branch, ancestors, visiting, notes)
    receipts, segments = process_history(directory, raw, run_id, offset)
    attempts = list(segments)
    if not run_id and starts:
        # Legacy timestamps cover training-start to observation within each segment only.
        origin = None
        for row in raw:
            if row["event"] == "start":
                origin = row["time_unix"]
            row["trajectory_seconds"] = row["time_unix"]-origin if len(starts) == 1 else None
        notes.append("Historical wall clock starts after setup. Historical throughput windows include mixed overhead.")
    rows = prefix + tc.surviving(raw)
    vals, hit, prev, save = target_observation(rows, legacy=not run_id)
    evidence = vals
    # A later rollback cannot undo a qualifying save that already completed in the original process.
    if len(attempts) > 1 and not branch:
        original = [r for r in raw if r["segment"] == attempts[0]]
        initial_vals, initial_hit, initial_prev, initial_save = target_observation(original)
        if initial_save:
            evidence, hit, prev, save = initial_vals, initial_hit, initial_prev, initial_save
    if hit and not prev and branch and not prefix:
        prev = first.get("preceding")
    statusfile = directory/"status"
    status = statusfile.read_text().strip() if statusfile.exists() else "unknown"
    if status.startswith("failed"):
        outcome = "failed"
    elif rows and rows[-1]["event"] in ("partial", "complete"):
        outcome = rows[-1]["event"]
    else:
        outcome = "incomplete"
    latest = starts[-1] if starts else {}
    env = segments.get(latest.get("segment"), {})
    target_env = segments.get(save["segment"], {}) if save else {}
    target_gpu = target_env.get("gpu", {})
    correct_gpu = target_gpu.get("name", "").removeprefix("NVIDIA GeForce ") == "RTX 3090"
    direct = bool(save and not branch and attempts and save["segment"] == attempts[0]
                  and first.get("step") == 0 and correct_gpu and first.get("device") == "cuda"
                  and save["seconds"] >= hit["seconds"] and first.get("validation_batch") == tc.EVAL_BATCH
                  and first["args"].get("attn") == "flash" and scoring_backend(first) is not None
                  and first["schedule"].get("dtype") == "torch.bfloat16"
                  and first["schedule"]["seq_len"] == tc.CONTEXT and hit.get("sequences") == tc.EVAL_ROWS
                  and hit["tokens"] <= tc.CAP and 131846415 <= first.get("parameters", 0) <= 161145617)
    if direct:
        grid = list(range(tc.GRID, hit["tokens"]+1, tc.GRID))
        if hit["tokens"] == tc.CAP and tc.CAP % tc.GRID:
            grid.append(tc.CAP)
        direct = [r.get("grid_tokens") for r in evidence if r["step"] <= hit["step"]] == grid
    direct_time = save["seconds"] if direct else None
    training_start = next((r for r in raw if r["event"] == "training_start"), {})
    last_tokens = max((r.get("tokens", 0) for r in rows), default=0)
    local_tokens = sum(s["observed_tokens"] for s in receipts)
    inherited = parent["tokens"] if branch else 0
    inherited_replay = parent.get("replay_bound", 0) if branch and parent.get("exposure_exact") else 0
    replayed = max(0, local_tokens + inherited + inherited_replay - last_tokens)
    if any((row.get("parent") or {}).get("anchor_event", "checkpoint") != "checkpoint" for row in starts):
        notes.append("Recovered verified checkpoint state without a save-completion receipt for that update.")
    if any(not s["complete_record"] for s in receipts):
        notes.append("Interrupted or active segment. Observed exposures are a lower bound until reconciled.")
    if hit and not save and run_id:
        notes.append("Qualifying CE observed without a matching target-save receipt.")
    if not direct and run_id:
        notes.append("Direct official time unavailable for this trajectory.")
    if branch and not prefix and first.get("inherited_first"):
        notes.append("Parent had already crossed. Supply its run directory to recover the first observation.")
    result = json.loads((ROOT/"templates/result.json").read_text())
    proposal = optional(directory/"experiment.json")
    result.update(track="C", run_name=directory.name, run_id=run_id, status=outcome,
                  hypothesis=proposal.get("hypothesis"), experiment=proposal,
                  code_revision_or_patch=env.get("revision"), command=env.get("command"),
                  seed=latest.get("args", {}).get("seed"), starting_condition="shared prefix" if branch else "scratch",
                  base_checkpoint_sha256=parent["sha256"] if parent else None, inherited_training_tokens=inherited)
    result["parameters"].update(unique_total_during_training=latest.get("parameters"),
                                trainable=latest.get("trainable"), deployed=latest.get("deployed"),
                                auxiliary=latest.get("auxiliary"), active_per_token=latest.get("active_exact_head"))
    if latest.get("active_by_phase"):
        result["parameters"]["all_block_full_head"] = latest["active_exact_head"]
        result["parameters"]["active_per_token"] = latest["active_by_phase"]
    result["evaluation"]["scoring_backend"] = scoring_backend(latest)
    schedule = latest.get("schedule", {})
    result["data"].update(manifest=env.get("corpus"), sources_and_revisions=env.get("data_metadata", {}).get("datasets"),
                          validation_sha256=env.get("corpus", {}).get("val_l2.bin"),
                          tokenizer_sha256=env.get("corpus", {}).get("tokenizer.json"),
                          replayed_tokens=replayed if run_id else None,
                          nonpadding_token_exposures=local_tokens+inherited+inherited_replay if run_id else last_tokens,
                          auxiliary_prediction_events=0 if run_id else None)
    result["training"].update(context_length=schedule.get("seq_len"), effective_batch_tokens=schedule.get("tokens_per_step"),
                              optimizer_and_schedule=schedule, precision=schedule.get("dtype"))
    evaluation = result["evaluation"]
    observed = [r for r in rows if r["event"] == "validation" and r.get("full_vocabulary")]
    evaluation.update(target_reached=bool(save) if run_id else bool(hit), qualifying_evaluation=hit,
                      preceding_evaluation=prev, actual_evaluation_token_positions=[r.get("consumed_tokens", r["tokens"]) for r in vals],
                      best_ce=min((r["loss"] for r in observed), default=None),
                      last_observed_ce=observed[-1]["loss"] if observed else None,
                      final_ce=observed[-1]["loss"] if observed and observed[-1]["tokens"] == last_tokens else None,
                      test_set_status="public development set")
    evaluation["first_observation_is_upper_bound"] = bool(hit and prev is None and (not branch or prefix))
    if branch and not prefix:
        if first.get("inherited_first"):
            evaluation["inherited_observation"] = first["inherited_first"]
            evaluation["qualifying_evaluation"] = None
            evaluation["preceding_evaluation"] = None
            evaluation["first_observation_is_upper_bound"] = False
        # The checkpoint records whether its prefix had already crossed.
        evaluation["target_reached"] = None if first.get("inherited_first") else bool(save)
    selected = None
    selected_root = directory
    if save and save in raw:
        selected = directory/"segments"/save["segment"]/"target.pt"
    elif save:
        for folder in map(Path, ancestors):
            candidate = folder/"segments"/save["segment"]/"target.pt"
            if candidate.exists():
                selected_root, selected = folder, candidate
                break
    elif outcome in ("partial", "complete") and raw:
        selected = directory/Path(raw[-1]["checkpoint"]).name
    if selected and selected.is_file():
        evaluation["checkpoint_sha256"] = sha256_file(selected)
        evaluation["selected_checkpoint"] = str(selected.relative_to(selected_root))
        evaluation["checkpoint_run_id"] = ((selected_root/"run_id").read_text().strip()
                                           if (selected_root/"run_id").exists() else None)
    elif selected:
        notes.append("Selected checkpoint unavailable in this copy of the run.")
        direct_time = None
    end = raw[-1].get("seconds") if raw else None
    active = sum(r.get("seconds", 0) for r in receipts)
    durations_complete = bool(receipts) and all("seconds" in r for r in receipts)
    parts = time_categories(raw, active if durations_complete else None)
    timing = result["timing"]
    timing.update(definition="process launch through completed eligible target save", segments_and_interruptions=receipts,
                  mode="historical" if not run_id else "branch" if branch else "recovery" if len(attempts)>1 else "single process",
                  process_to_target_seconds=direct_time, training_start_to_target_seconds=(
                      direct_time-training_start["seconds"] if direct_time and training_start else None),
                  reconstructed_to_target_seconds=save.get("trajectory_seconds") if save and (branch or len(attempts)>1) and not direct else None,
                  branch_process_to_target_seconds=save["seconds"] if save and branch and save in raw else None,
                  last_process_observation_seconds=end, compile_cache_policy=env.get("compile_cache_policy"),
                  process_categories_seconds=parts if run_id else None, phase_training=phase_rates(rows),
                  steady_phase_training=phase_rates(rows, steady=True),
                  effective_tokens_per_second=hit["tokens"]/direct_time if direct_time else None)
    if direct_time:
        timing["qualifying_categories_seconds"] = time_categories(raw[:raw.index(save)+1], direct_time)
    timing["actual_segment_seconds_to_save"] = save["seconds"] if save else None
    for field in ("allocated", "reserved"):
        key = f"peak_{field}_bytes"
        maximum = max((r[key] for r in raw if key in r), default=None)
        timing[f"qualifying_peak_{field}_gib"] = save[key]/2**30 if save and key in save else None
        timing[f"peak_{field}_gib"] = maximum/2**30 if maximum is not None else None
    # Compare hardware/software of the process that actually earned a direct time.
    result["environment"] = (target_env if direct else env) or result["environment"]
    positions = next((r["source_positions"] for r in reversed(rows) if "source_positions" in r), None)
    if positions:
        result["data"]["source_positions_at_last_save"] = positions
        result["data"]["mixture_by_token_count"] = {k: v / sum(positions.values()) for k,v in positions.items()}
    result["outcome"] = outcome
    if outcome == "complete":
        if evaluation["target_reached"]:
            result["outcome"] = "qualified"
        elif hit or evaluation["target_reached"] is None:
            result["outcome"] = "completed — qualification evidence incomplete"
        else:
            result["outcome"] = "completed — non-attainment"
    elif proposal.get("termination_reason") and outcome != "failed":
        result["outcome"] = "early termination"
    stop = next((r.get("reason") for r in reversed(rows) if r["event"] == "funding_stop"), None)
    if stop and latest.get("args", {}).get("recipe") == "multirate-copy":
        result["outcome"] = "qualified" if save else stop
    result["training"]["model_config"] = latest.get("model_config")
    result["training"]["arguments"] = latest.get("args")
    result["data"]["exposure_is_lower_bound"] = (any(not s["complete_record"] for s in receipts)
                                                or (branch and not parent.get("exposure_exact", True)))
    result["correctness_checks"] = proposal.get("correctness_checks", [])
    result["timing"]["preprocessing_seconds"] = proposal.get("preprocessing_seconds")
    result["limitations"] = notes
    result["lineage"] = parent
    result["logical_tokens"] = last_tokens
    gpu_seconds = (active if durations_complete and all(e.get("gpu", {}).get("uuid")
                   for e in segments.values()) else None)
    before_endpoint = gpu_seconds
    gpu_seconds = attach_evaluations(directory, result, gpu_seconds)
    if latest.get("args", {}).get("recipe") == "multirate-copy":
        preflight = sum(float(p.read_text()) for p in directory.glob("preflight-*.seconds"))
        endpoint = sum(optional(p)["seconds"] for p in directory.glob("endpoint-*.receipt"))
        timing.update(preflight_seconds=preflight, endpoint_process_seconds=endpoint)
        if before_endpoint is not None and endpoint:
            gpu_seconds = before_endpoint + endpoint
        if gpu_seconds is not None:
            gpu_seconds += preflight
    extras = proposal.get("additional_costs", [])
    for activity in extras:
        if not math.isfinite(activity["gpu_hours"]) or activity["gpu_hours"] < 0:
            raise ValueError("Additional GPU hours must be finite and nonnegative")
    result["training"]["additional_costs"] = extras
    if gpu_seconds is not None:
        gpu_seconds += sum(cost["gpu_hours"]*3600 for cost in extras)
    result["training"]["all_attempts_gpu_hours"] = gpu_seconds/3600 if gpu_seconds is not None else None
    return dict(result=result, rows=rows, raw=raw, prefix=prefix)
