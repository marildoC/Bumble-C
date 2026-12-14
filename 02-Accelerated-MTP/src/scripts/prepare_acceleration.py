"""Audit fixed-state measurements and optionally prepare a fresh scratch run. Never launches."""
import argparse
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import track_c as tc
from future_run import WINDOW_REFERENCE, WINDOW_MARGIN
from scripts.prepare_range_window import CORPUS, FOUNDATION, PARENT_PREFLIGHT
from validation_reference import sha256_file

STATES = {0, 3000, 6000, 9250, 4738}
PHASE = {0: "mtp", 3000: "ordinary", 6000: "exact"}
# Healthy production ledger, upper quartile of steady ten-update windows,
# split after 2999 and 6500. These include the optimizer and thermal effects.
HEALTHY_LOG = "3f36e8b7ace6a9ff50b3a7b7b72f8d976770c5acfd3f2fd84e294588e2f5ae3a"
WARM_P75 = {"mtp": 2.093821996671613, "ordinary": 2.097079155733809, "exact": 2.38603158518672}


def conservative_rate(samples):
    if len(samples) < 5 or not all(math.isfinite(x) and x > 0. for x in samples):
        raise ValueError("Need five or more finite warm timing samples")
    return max(statistics.mean(samples), statistics.quantiles(samples, n=4, method="inclusive")[2])


def forecast(groups, shadow, evaluations, parent):
    # Both timings contain a norm reduction. Deliberately keep that small
    # overlap in the estimate. Cold startup is charged once per graph.
    overhead = conservative_rate(shadow["seconds"][1:])
    cold = max(0., shadow["seconds"][0] - overhead)
    rates, factors = {}, {}
    for step, phase in PHASE.items():
        seconds = groups[step]["seconds"]
        warm = conservative_rate(seconds[1:])
        cold += max(0., seconds[0] - warm)
        # Bring short replays onto the long-run clock with the observed
        # parent ratio. Do not credit speed from running the GPU cold.
        factors[phase] = max(1., WARM_P75[phase] / (parent[step]["median"] + overhead))
        rates[phase] = (warm + overhead) * factors[phase]
    # Reserve 2 s per save, the slower of 2.5 s or measured validation,
    # and 60 s for process startup, the separate decision panel and exit.
    grid = 2. + max(2.5, max(v["seconds"] for v in evaluations.values()))

    def cost(h):
        warm = 2999*rates["mtp"] + (h-2750-2999)*rates["ordinary"] + 2750*rates["exact"]
        return cold + 60. + (h//250)*grid + 1.02*warm
    costs = {h: cost(h) for h in range(9250, 12501, 250)}

    def affordable(fraction):
        return max((h for h,t in costs.items() if t <= fraction*tc.MTP_RUNTIME), default=None)

    return dict(steady_seconds=rates, calibration=factors, shadow_seconds=overhead, cold_excess_seconds=cold, grid_seconds=grid,
                inclusive_seconds=costs, ten_percent_faster=affordable(.9), within_original=affordable(1.))


def read(path):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    setup = rows[0]
    if (setup["kind"] != "setup" or rows[-1]["kind"] != "finish" or rows[-1]["training_updates"]
            or setup["seed"] != 1337 or setup["corpus"] != CORPUS):
        raise ValueError("Invalid or incomplete fixed-state verification")
    groups = {r["inputs"]["anchor"]: r for r in rows if r["kind"] == "group"}
    required = STATES | {9000} if setup["arm"] in tc.SINGLE_DECODER else STATES
    if set(groups) != required or any(r["arm"] != setup["arm"] for r in groups.values()):
        raise ValueError("Incomplete anchor coverage")
    return setup, groups, rows


def summary(row):
    details = row["details"]
    groups = {}
    for name, value in details.items():
        key = ("directions" if name.startswith("direction/") else
               "mlp" if ".mlp.fc" in name else "ple" if ".ple." in name else
               "qk" if any(k in name for k in ("qkv", "q_norm", "k_norm")) else
               "sinks" if "sink" in name else "other")
        groups.setdefault(key, []).append((value["cosine"], name, value["relative"]))
    if len(details) != 239+145 or len(groups["directions"]) != 145:
        raise ValueError("Missing gradient or NorMuon direction")
    minima = {}
    for name, items in groups.items():
        cosine, worst, _ = min(items)
        minima[name] = dict(count=len(items), min_cosine=cosine, parameter=worst,
                            max_relative=max(rel or 0. for _, _, rel in items))
    late = {k: v for k,v in details.items() if k.startswith("blocks.17.") and
            k.endswith(("ple.gate.weight", "ple.out_proj.weight", "q_norm.weight", "k_norm.weight"))}
    return dict(total=row["total"], families=minima, last_block=late)


def precision_report(path, setup, groups, rows):
    """Match the independent head calculation before interpreting direction errors."""
    records = [json.loads(s) for s in path.read_text().splitlines()]
    keys = ("gpu", "torch", "seed", "corpus", "precision_verifier", "verifier")
    if (records[0]["arm"] != "fp32-head" or records[-1]["kind"] != "finish"
            or records[-1]["training_updates"] or any(records[0][k] != setup[k] for k in keys)
            or any(records[0]["sources"][k] != setup["sources"][k]
                   for k in ("model.py", "future_supervision.py", "attention_sinks.py", "sampled_softmax.py"))):
        raise ValueError("Mismatched or incomplete FP32 head calculation")
    oracle = {r["inputs"]["anchor"]: r for r in records if r["kind"] == "precision"}
    measures = {r["anchor"]: r for r in rows if r["kind"] == "precision_comparison"}
    if oracle.keys() != groups.keys() or measures.keys() != groups.keys():
        raise ValueError("Incomplete higher precision comparison")
    result = {}
    for step, group in groups.items():
        ref = oracle[step]
        observation = measures[step]
        if (ref["inputs"] != group["inputs"] or ref["tensors"] != 239
                or not math.isclose(ref["norm"], observation["total"]["norm"], rel_tol=1.e-4)):
            raise ValueError("Inconsistent inputs or reference gradient")
        result[step] = dict(**summary(observation), direction_total=observation["direction_total"],
                            loss_delta=group["loss"] - ref["loss"], measured=group,
                            checkpoint_sha256=ref["checkpoint_sha256"])
    return result


def require_healthy(measures, audit, shadow):
    # Engineering rejection rules for this hardware and these observations.
    # The damaged state is a stress test. Never qualify its directions as healthy.
    if measures.keys() != STATES | {9000} or audit.keys() != measures.keys() - {0}:
        raise ValueError("Incomplete verification")
    for step, m in measures.items():
        if step == 4738:
            if not audit[step]["feature_share"] > .5:
                raise ValueError("Failed to detect concentration in the damaged model")
            continue
        limits = dict(mlp=.98, ple=.98, qk=.98, directions=.97, sinks=.90)
        if (not m["total"]["relative"] < (.045 if step <= 6000 else .07)
                or not abs(m["loss_delta"]) < .005
                or any(not m["families"][k]["min_cosine"] >= bound for k,bound in limits.items())
                or step and not (audit[step]["feature_share"] < .5 and audit[step]["projection_rms"] < 128.)):
            raise ValueError(f"Unacceptable numerical comparison at {step}")
    delta = shadow["actual_delta"]
    if not (delta["tensors"] == 239 and delta["cosine"] > .99 and delta["min_cosine"] > .97):
        raise ValueError("Insufficient optimizer agreement")


def analyze(reference, candidate, precision=None):
    base, parent, _ = read(reference)
    setup, groups, rows = read(candidate)
    if base["arm"] != "parent" or any(setup[k] != base[k] for k in ("gpu", "torch", "corpus")):
        raise ValueError("Hardware or reference mismatch")
    comparisons = {r["anchor"]: summary(r) for r in rows if r["kind"] == "comparison"}
    if set(comparisons) != STATES:
        raise ValueError("Missing comparisons")
    for step in STATES:
        entry = groups[step]
        if entry["inputs"] != parent[step]["inputs"]:
            raise ValueError("Unmatched data, sampler, vocabulary or supervision")
        comparisons[step].update(loss_delta=entry["loss"] - parent[step]["loss"],
                                 parent_median=parent[step]["median"], measured=entry)
    audit = {r["anchor"]: r for r in rows if r["kind"] == "validation"}
    shadow = next((r for r in rows if r["kind"] == "shadow"), None)
    projected = forecast(groups, shadow, audit, parent) if shadow and audit else None
    evidence = {}
    if setup["arm"] in tc.SINGLE_DECODER:
        if precision is None:
            raise ValueError("Missing --precision FP32-head evidence")
        evidence = dict(precision=precision_report(precision, setup, groups, rows),
                        precision_sha256=sha256_file(precision))
    return dict(**evidence, setup=setup, parent_sha256=sha256_file(reference), candidate_sha256=sha256_file(candidate),
                comparisons=comparisons, validation=audit, shadow=shadow, forecast=projected,
                elapsed_seconds=rows[-1]["seconds"])


def prepare(report, project, out, horizon):
    project, out = project.resolve(), out.resolve()
    data = project / "data/ultrafineweb_3b"
    parent = project / "runs/track_c_temporary_multitoken"
    if out.exists():
        raise FileExistsError(out)
    setup = report["setup"]
    arm = setup["arm"]
    cost = report["forecast"]
    modern = arm in tc.SINGLE_DECODER
    expected = STATES | {9000} if modern else STATES
    if (arm not in tc.ACCEL_PROFILES or set(report["validation"]) != expected - {0}
            or not cost or horizon not in cost["inclusive_seconds"]
            or cost["inclusive_seconds"][horizon] > tc.MTP_RUNTIME):
        raise ValueError("An audited, affordable accelerator profile is required")
    if (sha256_file(data / tc.MANIFEST) != CORPUS
            or sha256_file(parent / "metrics.jsonl") != HEALTHY_LOG
            or sha256_file(parent / "gate-reference.json") != tc.MTP_GATE_SHA
            or sha256_file(parent / "preflight.json") != PARENT_PREFLIGHT):
        raise ValueError("Unexpected corpus or healthy reference")
    history = tc.events(parent)
    matched = {r["step"]: r["loss"] for r in history if r["event"] == "validation"
               and r["full_vocabulary"] and r["eligible"]}
    if ({k: matched[k] for k in WINDOW_REFERENCE} != WINDOW_REFERENCE
            or any(abs(report["validation"][a]["ce"] - matched[a]) > 1.e-6 for a in expected - {0, 4738})):
        raise ValueError("Ordinary frozen scores changed")
    sources = {f: sha256_file(ROOT / f) for f in sorted(tc.training_sources(True, True))}
    if (any(setup["sources"].get(k) != v for k,v in sources.items())
            or setup["verifier"] != sha256_file(ROOT / "scripts/check_acceleration.py")):
        raise ValueError("Recheck changed training sources on the allocated card")
    if report["shadow"]["actual_delta"]["tensors"] != 239:
        raise ValueError("Incomplete optimizer audit")
    lock = dict(execution=tc.execution_profile(SimpleNamespace(accelerator=arm)), sources=sources,
                reference_ce={str(k): v for k, v in WINDOW_REFERENCE.items()}, margin=WINDOW_MARGIN)
    if modern:
        if setup["precision_verifier"] != sha256_file(ROOT / "scripts/precision_reference.py"):
            raise ValueError("Changed precision verifier")
        require_healthy(report["precision"], report["validation"], report["shadow"])
        lock["recipe"] = tc.DENSE_RECIPE
    receipt = dict(acceleration=lock, horizon=horizon, gate_reference_sha256=tc.MTP_GATE_SHA,
                   steady_seconds=cost["steady_seconds"], measurement_sha256=report["candidate_sha256"],
                   reference_sha256=report["parent_sha256"], gpu=setup["gpu"],
                   forecast_seconds=cost["inclusive_seconds"][horizon])
    if modern:
        receipt["precision_sha256"] = report["precision_sha256"]
    command = ["bash", "scripts/train.sh", "--track-c", "--normuon", "--future-supervision", "candidate",
               "--range-scaled-mlp", "--accelerator", arm, "--dense-endpoint", str(horizon)]
    proposal = dict(track="C", state="prepared", foundation_revision=FOUNDATION,
                    candidate_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    research_goal_ce=3., hard_limit_seconds=tc.MTP_RUNTIME,
                    initialization="scratch", horizon=horizon, logical_targets=163840*horizon,
                    first_exact_update=horizon-2750+1, first_mixed_update=9156,
                    first_ordinary_update=3000, acceleration_reference="3fd82262e712a847f7a1f8011862164c9c6a2fec",
                    auxiliary_events=[489707143, 244361269], seed=1337, trainable_parameters=146496016,
                    auxiliary_parameters=0, corpus_manifest_sha256=CORPUS, cwd=str(ROOT),
                    environment=dict(DATA_DIR=str(data), OUT_DIR=str(out), PYTHON=sys.executable, GPU_ID="0",
                                     OMP_NUM_THREADS="4", TORCHINDUCTOR_COMPILE_THREADS="4"),
                    command=command, acceleration=lock)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / "prepared"
        staged.mkdir()
        shutil.copyfile(parent / "gate-reference.json", staged / "gate-reference.json")
        tc.write_json(staged / "preflight.json", receipt)
        tc.write_json(staged / "experiment.json", proposal)
        staged.rename(out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Healthy fixed-state JSONL")
    parser.add_argument("--candidate", type=Path, required=True, help="Candidate fixed-state JSONL")
    parser.add_argument("--precision", type=Path, help="Independent FP32-head JSONL")
    parser.add_argument("--project", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--horizon", type=int)
    args = parser.parse_args()
    report = analyze(args.reference, args.candidate, args.precision)
    if args.out or args.project or args.horizon:
        if not (args.out and args.project and args.horizon):
            parser.error("Preparation takes --project, --out and --horizon together")
        print(prepare(report, args.project, args.out, args.horizon))
    else:
        print(json.dumps(report, allow_nan=False, indent=2))
