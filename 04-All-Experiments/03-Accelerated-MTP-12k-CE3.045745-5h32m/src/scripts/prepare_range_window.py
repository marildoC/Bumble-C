"""Prepare immutable inputs and a launch manifest for the matched window. Does not launch a job."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import track_c as tc
from future_run import WINDOW_MARGIN, WINDOW_REFERENCE
from validation_reference import sha256_file

FOUNDATION = "0f486f830212c91d18d0509df7aaa014ee5eb0e5"
PARENT_PREFLIGHT = "71eefb694fef4adff30c6fb76fd7fa27cce203c7a032cb0dc80837b0148dcd80"
CORPUS = "84c04b007c58caad8626253ddc00f8c24b20119b619c74931d212a50a5db47fa"


def prepare(project, out):
    project, out = project.resolve(), out.resolve()
    data = project / "data/ultrafineweb_3b"
    parent = project / "runs/track_c_temporary_multitoken"
    anchor = parent / "milestone_3000.pt"
    if out.exists():
        raise FileExistsError(f"Choose a fresh output directory: {out}")
    if (sha256_file(data / tc.MANIFEST) != CORPUS or sha256_file(anchor) != tc.MTP_PREFIX_SHA
            or sha256_file(parent / "gate-reference.json") != tc.MTP_GATE_SHA
            or sha256_file(parent / "preflight.json") != PARENT_PREFLIGHT):
        raise ValueError("Parent checkpoint, data manifest or gate evidence differs from the verified study")
    history = tc.events(parent)
    matched = {r["step"]: r["loss"] for r in history if r["event"] == "validation"
               and r["step"] in WINDOW_REFERENCE and r["full_vocabulary"] and r["eligible"]}
    saved = next(r for r in history if r["event"] == "checkpoint" and "milestone_3000.pt" in r["roles"])
    if (matched != WINDOW_REFERENCE or saved["seconds"] != tc.MTP_PREFIX_SECONDS
            or saved["consumed_tokens"] != 491520000):
        raise ValueError("Original frozen validation results or prefix accounting do not match")
    sources = {f: sha256_file(ROOT / f) for f in sorted(tc.training_sources(True, True))}
    lock = dict(execution=tc.RANGE_PROFILE, stop_update=4250, parent_sha256=tc.MTP_PREFIX_SHA,
                reference_ce={str(k): v for k, v in matched.items()}, margin=WINDOW_MARGIN, sources=sources)
    rates = json.loads((parent / "preflight.json").read_text())["steady_seconds"]
    preflight = dict(range_window=lock, horizon=9250, gate_reference_sha256=tc.MTP_GATE_SHA,
                     steady_seconds=rates, rates_provenance="Healthy parent forecast floor; candidate whole-update cost unmeasured")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    command = ["bash", "scripts/train.sh", "--track-c", "--normuon", "--future-supervision", "candidate",
               "--dense-endpoint", "9250", "--range-scaled-mlp", "--branch-from", str(anchor),
               "--stop-after-update", "4250"]
    proposal = dict(track="C", state="prepared", foundation_revision=FOUNDATION,
                    candidate_revision=revision, research_goal_ce=3.0, runtime_aim_seconds=21600,
                    hard_limit_seconds=tc.FUTURE_LIMIT_SECONDS, parent_run=tc.MTP_PREFIX_RUN,
                    inherited_seconds=tc.MTP_PREFIX_SECONDS, inherited_targets=491520000,
                    inherited_auxiliary_events=[489707143, 244361269], new_targets=204800000,
                    new_auxiliary_events=[0, 0], total_logical_targets=696320000, seed=1337,
                    trainable_parameters=146496016, auxiliary_parameters=0, corpus_manifest_sha256=CORPUS,
                    native_validation="128 x 2048 frozen, full vocabulary", cwd=str(ROOT),
                    environment=dict(DATA_DIR=str(data), OUT_DIR=str(out), PYTHON=sys.executable, GPU_ID="0"),
                    command=command, window=lock)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / "prepared"
        staged.mkdir()
        shutil.copyfile(parent / "gate-reference.json", staged / "gate-reference.json")
        tc.write_json(staged / "preflight.json", preflight)
        tc.write_json(staged / "experiment.json", proposal)
        staged.rename(out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True, help="Checkout holding the original data and runs")
    parser.add_argument("--out", type=Path, required=True, help="Fresh candidate run directory")
    args = parser.parse_args()
    print(prepare(args.project, args.out))
