"""Generate a CPU-only Track C report, optionally comparing matched runs."""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment_report import analyze, HEADLINES
from track_c import TARGET, write_json


def comparison(ref, candidate):
    reasons = []
    a, b = ref["environment"], candidate["environment"]
    for field in ("corpus", "compile_cache_policy", "threads", "packages", "platform", "cpu", "cpu_threads", "ram_bytes", "storage_filesystem", "runtime_flags"):
        if not a.get(field) or a.get(field) != b.get(field):
            reasons.append(field)
    for field in ("uuid", "driver_version", "power.limit", "clocks.max.sm", "clocks.max.memory"):
        if not a.get("gpu", {}).get(field) or a["gpu"][field] != b.get("gpu", {}).get(field):
            reasons.append(field)
    for field in ("seq_len", "eval_sequences", "attn", "loss_backend", "dtype"):
        ra = ref["training"].get("arguments") or {}
        ca = candidate["training"].get("arguments") or {}
        if ra.get(field) != ca.get(field):
            reasons.append(field)
    if ref["seed"] != candidate["seed"]:
        reasons.append("seed")
    bt = ref["timing"]["process_to_target_seconds"]
    xt = candidate["timing"]["process_to_target_seconds"]
    if any(r["evaluation"].get("audit_confirms_crossing") is False for r in (ref,candidate)):
        reasons.append("checkpoint CE audit disagrees with online crossing")
    if not bt or not xt:
        reasons.append("direct qualifying time unavailable")
    if reasons:
        return dict(unavailable=reasons)
    bd = ref["evaluation"]["qualifying_evaluation"]["tokens"]
    xd = candidate["evaluation"]["qualifying_evaluation"]["tokens"]
    return dict(speedup=bt/xt, time_reduction_pct=100*(1-xt/bt), token_reduction_pct=100*(1-xd/bd),
                effective_throughput_gain_pct=100*((xd/xt)/(bd/bt)-1),
                time_ratio=xt/bt, token_ratio=xd/bd, effective_time_per_token_ratio=(xt/xd)/(bt/bd))


def plot(runs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(13, 12), layout="constrained")
    ce_d, ce_t, rate, loss, lr, _ = axes.flat
    axes.flat[-1].set_visible(False)
    for name, run in runs.items():
        rows = run["rows"]
        valid = [r for r in rows if r["event"] == "validation" and r.get("eligible", True)]
        training = [r for r in rows if r["event"] == "train"]
        result = run["result"]
        xlabel = result["timing"]["mode"]
        def exposure(r):
            return r.get("consumed_tokens", r["tokens"])
        measured = [r for r in valid if exposure(r) is not None]
        ce_d.plot([exposure(r)/1e9 for r in measured], [r["loss"] for r in measured], ".-", label=name)
        timed = [r for r in valid if r.get("trajectory_seconds") is not None]
        label = "reconstructed" if xlabel in ("branch", "recovery") else xlabel
        if timed:
            ce_t.plot([r["trajectory_seconds"] for r in timed], [r["loss"] for r in timed],
                      ".-", label=f"{name} ({label})")
        for sid in dict.fromkeys(r.get("segment") for r in valid if r.get("trajectory_seconds") is None):
            points = [r for r in valid if r.get("segment") == sid and r.get("trajectory_seconds") is None and "seconds" in r]
            if points:
                ce_t.plot([r["seconds"] for r in points], [r["loss"] for r in points],
                          ".--", label=f"{name} {sid[:8]} (segment seconds)")
        unscored = [r for r in rows if r["event"] == "validation" and r.get("eligible") is False
                    and r.get("trajectory_seconds") is not None]
        if unscored:
            ce_t.scatter([r["trajectory_seconds"] for r in unscored], [r["loss"] for r in unscored],
                         marker="x", label=f"{name} unscored observation")
        for r in rows:
            if r["event"] == "checkpoint" and "target.pt" in r["roles"] and r.get("trajectory_seconds") is not None:
                hit = result["evaluation"]["qualifying_evaluation"]
                if hit and hit["step"] == r["step"]:
                    ce_t.scatter(r["trajectory_seconds"], hit["loss"], marker="*", s=90, label=f"{name} saved")
        training = [r for r in training if exposure(r) is not None]
        rate.plot([exposure(r)/1e9 for r in training], [r["tokens_per_second"] for r in training],
                  label=f"{name} ({xlabel})", linewidth=.9)
        groups = {}
        for r in training:
            key = tuple(r.get("actual_widths", [r["candidate_max"]]))
            groups.setdefault(key, []).append(r)
        for widths, points in groups.items():
            loss.plot([exposure(r)/1e9 for r in points], [r["loss"] for r in points], ".",
                      markersize=2, label=f"{name} {','.join(map(str,widths))}")
        for key in ("lr", "muon_lr"):
            lr.plot([exposure(r)/1e9 for r in training], [r.get(key) for r in training], label=f"{name} {key}")
        schedule = result["training"]["optimizer_and_schedule"] or {}
        boundaries = {}
        def boundary_at(step, description):
            if step:
                boundaries.setdefault(step, []).append(description)
        boundary_at(schedule.get("warmup_steps"), "end warmup")
        boundary_at(schedule.get("mix_start_steps"), "data mix")
        boundary_at(schedule.get("stage1_steps"), "cooldown")
        for step, width in schedule.get("vocabulary_transitions", []):
            boundary_at(step, f"vocabulary {width or 'full'}")
        boundary_at(result["experiment"].get("after_update"), "intervention")
        limit = result["logical_tokens"]
        for step, descriptions in sorted(boundaries.items()):
            pos = step*schedule["tokens_per_step"]
            if pos <= limit:
                boundary = next((r for r in rows if r.get("step") == step and r["event"] == "train"), None)
                if boundary:
                    pos = exposure(boundary)
                if pos is None:
                    continue
                for ax in (ce_d, rate, lr, loss):
                    label = f"{name} · {', '.join(descriptions)}" if ax == ce_d else None
                    ax.axvline(pos/1e9, color="grey", linestyle=":", alpha=.35, label=label)
                r = next((r for r in rows if r["step"] == step and r.get("trajectory_seconds") is not None), None)
                if r:
                    ce_t.axvline(r["trajectory_seconds"], color="grey", ls=":", alpha=.35)
    for ax in (ce_d, ce_t):
        ax.axhline(TARGET, color="black", ls="--", label="official target")
    for ax, title in zip(axes.flat, ("Frozen validation CE", "Frozen validation CE",
                                      "Whole-update throughput (tokens/s)", "Training objective by vocabulary width",
                                      "Optimizer learning rates")):
        ax.set(title=title, xlabel="Elapsed seconds" if ax == ce_t else "Training tokens (billions)")
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    for ext in ("png", "svg"):
        fig.savefig(out/f"trajectories.{ext}", dpi=140)
    plt.close(fig)


def display(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.8g}"
    return str(value)


def generate(directory, out, baseline=None, parent=None, ancestors=()):
    inputs = []
    for path in (baseline, parent):
        if path and Path(path).resolve() not in [*inputs, Path(directory).resolve()]:
            inputs.append(Path(path).resolve())
    inputs.append(Path(directory).resolve())
    sources = [*inputs, *ancestors]
    runs = {str(p): analyze(p, sources) for p in inputs}
    current = runs[str(inputs[-1])]["result"]
    reports = [r["result"] for r in runs.values()]
    comparisons = {ref["run_id"] or ref["run_name"]: comparison(ref, current) for ref in reports[:-1]}
    for ref in reports[:-1]:
        a, b = ref["evaluation"]["benchmarks"], current["evaluation"]["benchmarks"]
        deltas = {t: 100*(b[t]["score"]-a[t]["score"]) for t in HEADLINES if t in a and t in b}
        if deltas:
            comparisons[ref["run_id"] or ref["run_name"]]["benchmark_delta_percentage_points"] = deltas
    current["comparisons"] = comparisons
    out.mkdir(parents=True, exist_ok=True)
    write_json(out/"result.json", current)
    with (out/"ledger.tsv").open("w", newline="") as file:
        ledger = csv.writer(file, delimiter="\t")
        ledger.writerow(("run", "run_id", "revision", "seed", "hypothesis", "parent_checkpoint_sha256",
                         "observed_exposures", "logical_tokens", "own_gpu_hours", "outcome", "decision"))
        for r in reports:
            ledger.writerow((r["run_name"], r["run_id"], r["code_revision_or_patch"], r["seed"], r["hypothesis"],
                             r["base_checkpoint_sha256"], r["data"]["nonpadding_token_exposures"],
                             r["logical_tokens"], r["training"]["all_attempts_gpu_hours"],
                             r["outcome"], r["experiment"].get("decision")))
    labels = [r["run_name"] for r in reports]
    if len(set(labels)) != len(labels):
        labels = [f"{n} ({(r['run_id'] or str(i))[:8]})" for i,(n,r) in enumerate(zip(labels,reports))]
    plot(dict(zip(labels, runs.values())), out)
    lines = [f"# {current['run_name']} · MiniPLE Track C", "", current["hypothesis"] or "Hypothesis unrecorded.",
             "", "| Measurement | " + " | ".join(labels) + " |", "|---|" + "---:|"*len(reports)]
    def row(title, values):
        lines.append("| " + title + " | " + " | ".join(map(display, values)) + " |")
    for title, field in (("Execution outcome","outcome"), ("Logical training tokens","logical_tokens")):
        row(title, [r[field] for r in reports])
    for title, field in (("Target attained","target_reached"), ("Best observed CE","best_ce"),
                         ("Last observed CE","last_observed_ce")):
        row(title, [r["evaluation"][field] for r in reports])
    points = [r["evaluation"]["qualifying_evaluation"] or {} for r in reports]
    row("Qualifying consumed tokens", [point.get("consumed_tokens", point.get("tokens")) for point in points])
    for key in ("step", "loss"):
        row("Qualifying "+key, [(r["evaluation"]["qualifying_evaluation"] or {}).get(key) for r in reports])
    row("Intervention", [r["experiment"].get("intervention") for r in reports])
    row("Seed", [r["seed"] for r in reports])
    row("Qualifying perplexity", [math_exp_hit(r) for r in reports])
    for title, key in (("Timing type","mode"), ("Launch to qualifying save (s)","process_to_target_seconds"),
                       ("First update to qualifying save (s)","training_start_to_target_seconds"),
                       ("Reconstructed time (s)","reconstructed_to_target_seconds"),
                       ("Branch process to target (s)","branch_process_to_target_seconds"),
                       ("Effective throughput (tokens/s)","effective_tokens_per_second"),
                       ("Peak allocated (GiB)","peak_allocated_gib"), ("Peak reserved (GiB)","peak_reserved_gib")):
        row(title, [r["timing"][key] for r in reports])
    row("Actual consumed exposures (observed)", [r["data"]["nonpadding_token_exposures"] for r in reports])
    row("Replayed exposures (observed)", [r["data"]["replayed_tokens"] for r in reports])
    row("Preceding scheduled CE", [(r["evaluation"]["preceding_evaluation"] or {}).get("loss") for r in reports])
    row("Unique parameters", [r["parameters"]["unique_total_during_training"] for r in reports])
    row("Research GPU-hours (own attempts)", [r["training"]["all_attempts_gpu_hours"] for r in reports])
    for category in ("setup", "training", "validation", "checkpointing", "other"):
        row(f"Process {category} (s)", [(r["timing"]["process_categories_seconds"] or {}).get(category) for r in reports])
    for key in sorted({k for r in reports for k in r["timing"]["phase_training"]}):
        row(f"Training tokens/s · width {key}", [r["timing"]["phase_training"].get(key, {}).get("tokens_per_second") for r in reports])
    for key in sorted({k for r in reports for k in r["timing"]["steady_phase_training"]}):
        row(f"Steady tokens/s · width {key}", [r["timing"]["steady_phase_training"].get(key, {}).get("tokens_per_second")
                                                 for r in reports])
    for task, metric in HEADLINES.items():
        row(f"{task} · {metric}", [r["evaluation"]["benchmarks"].get(task, {}).get("score") for r in reports])
    lines.extend(["", "![Measured training trajectories](trajectories.png)", "", "## Comparison", ""])
    for ref, values in comparisons.items():
        lines.append(f"- {ref} · " + ", ".join(f"{k} = {display(v)}" for k,v in values.items()))
    if not comparisons:
        lines.append("Single-run report.")
    lines.extend(["", "## Interpretation", "", current["experiment"].get("interpretation", "Awaiting researcher interpretation."),
                  "", current["experiment"].get("decision", "Next research decision pending."), "",
                  "Single-seed public development-set measurements. Lines between observations are visual guides.",
                  "", *["- "+n for n in current["limitations"]], "",
                  "Full-precision measurements, checkpoint identity, lineage, and segment costs are in result.json."])
    (out/"report.md").write_text("\n".join(lines)+"\n")
    return current


def math_exp_hit(report):
    import math
    hit = report["evaluation"]["qualifying_evaluation"]
    return math.exp(hit["loss"]) if hit else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--ancestor", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = (args.out or args.run/"report").resolve()
    if output.is_relative_to(ROOT/"baselines"):
        parser.error("Use --out outside the frozen baselines tree")
    generate(args.run, output, args.baseline, args.parent, args.ancestor)
    print(output/"report.md")
