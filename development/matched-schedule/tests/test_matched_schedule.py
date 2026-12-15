"""CPU checks for the matched-schedule suite: patches, arms, plans, run summaries, report and runner."""

import argparse
import contextlib
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "scripts"))
sys.path.insert(0, str(ROOT / "development" / "runner"))

import common
import evaluate_arm
import materialize
import report
import run_suite
import train_arm
import vast

TARGET = 3.0082439556717873
ARMS = common.load_arms()


@contextlib.contextmanager
def source_modules(src: Path):
    """Import one materialized source tree, then restore the module cache."""
    names = {p.stem for p in src.glob("*.py")}
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    sys.path.insert(0, str(src))
    try:
        yield
    finally:
        sys.path.remove(str(src))
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


class MaterializedArms(unittest.TestCase):
    """Build every arm once from the published snapshots."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.suite = Path(cls.tmp.name) / "suite"
        cls.records = {arm: materialize.materialize(arm, spec, cls.suite) for arm, spec in ARMS["arms"].items()}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_snapshots_stay_published_and_patches_apply(self):
        for arm, spec in ARMS["arms"].items():
            with self.subTest(arm=arm):
                record = self.records[arm]
                self.assertEqual(record["snapshot"], spec["snapshot"])
                src = common.arm_source(self.suite, arm)
                self.assertTrue((src / "baselines" / "validation" / "val_l2.bin").is_file())
                published = (ROOT / spec["snapshot"] / "src" / "track_c.py").read_text()
                patched = (src / "track_c.py").read_text()
                self.assertIn("TARGET = 3.0081611946225166", published)
                self.assertIn(f"TARGET = {TARGET!r}", patched)
                patch_text = (HERE / spec["patch"]).read_text()
                self.assertNotIn("Binary files", patch_text)
                # Only the patched files differ from the snapshot.
                changed = {line[len("+++ "):].split("\t")[0].split("/", 2)[2]
                           for line in patch_text.splitlines() if line.startswith("+++ ")}
                for name, digest in record["files"].items():
                    original = ROOT / spec["snapshot"] / "src" / name
                    if name not in changed:
                        self.assertEqual(digest, common.sha256_file(original), name)

    def test_launchers_do_not_cut_a_matched_run_at_the_study_clock(self):
        # The published MTP launchers kill training after the original study's time budget.
        for arm in ("original-mtp", "accelerated-mtp"):
            with self.subTest(arm=arm):
                published = (ROOT / ARMS["arms"][arm]["snapshot"] / "src" / "scripts" / "track_c_launch.py")
                patched = common.arm_source(self.suite, arm) / "scripts" / "track_c_launch.py"
                self.assertIn('if "--future-supervision" in command:', published.read_text())
                text = patched.read_text()
                self.assertIn('if "--future-supervision" in command and "--matched-schedule" not in command:',
                              text)
                self.assertNotIn('if "--future-supervision" in command:\n', text)
                self.assertIn("--matched-schedule", ARMS["arms"][arm]["train_args"])

    @unittest.skipUnless(shutil.which("git"), "git not installed")
    def test_materialize_inside_a_git_repository_still_patches(self):
        # On the GPU the suite directory lives under runs/ inside the clone.
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["git", "init", "-q", tmp], check=True)
            suite = Path(tmp) / "runs" / "suite"
            record = materialize.materialize("original-mtp", ARMS["arms"]["original-mtp"], suite)
            src = common.arm_source(suite, "original-mtp")
            self.assertIn("--matched-schedule", (src / "train.py").read_text())
            self.assertIn(f"TARGET = {TARGET!r}", (src / "track_c.py").read_text())
            self.assertEqual(record["files"]["train.py"], common.sha256_file(src / "train.py"))

    def test_existing_destination_is_refused(self):
        with self.assertRaises(FileExistsError):
            materialize.materialize("baseline", ARMS["arms"]["baseline"], self.suite)

    def test_each_arm_command_parses_with_its_patched_trainer(self):
        for arm, spec in ARMS["arms"].items():
            with self.subTest(arm=arm):
                src = common.arm_source(self.suite, arm)
                code = ("import json, sys; sys.argv = ['train.py'] + json.loads(sys.argv[1]); import train; "
                        "a = train.parse_args(); print(json.dumps({'stop': a.stop_on_target, "
                        "'matched': getattr(a, 'matched_schedule', None), 'track': a.track_c, "
                        "'lr': a.lr, 'muon': a.muon_lr, 'dense': getattr(a, 'dense_endpoint', None)}))")
                argv = ["--data-dir", "d", "--out-dir", "o", *spec["train_args"]]
                out = subprocess.run([sys.executable, "-c", code, json.dumps(argv)], cwd=src,
                                     capture_output=True, text=True, check=True).stdout
                parsed = json.loads(out.strip().splitlines()[-1])
                self.assertTrue(parsed["stop"] and parsed["track"])
                self.assertIsNone(parsed["dense"])
                self.assertEqual(parsed["matched"], None if arm == "baseline" else True)

    def test_rates_follow_each_published_recipe(self):
        rates = {arm: spec["train_args"][spec["train_args"].index("--lr") + 1:
                                          spec["train_args"].index("--lr") + 4:2]
                 for arm, spec in ARMS["arms"].items()}
        self.assertEqual(rates["baseline"], ["6e-4", "8e-4"])
        self.assertEqual(rates["original-mtp"], ["6e-4", "8e-4"])
        self.assertEqual(rates["accelerated-mtp"], ["0.0012", "0.0016"])

    def test_matched_mtp_schedule_decays_linearly(self):
        for arm in ("original-mtp", "accelerated-mtp"):
            with self.subTest(arm=arm), source_modules(common.arm_source(self.suite, arm)):
                import train
                text = (common.arm_source(self.suite, arm) / "train.py").read_text()
                self.assertIn("bool(args.short_dense or (future and not args.matched_schedule))", text)
                self.assertAlmostEqual(train.wsd_lr(15563, 18310, 12817, 1.0, 62, sqrt_decay=False), 0.5, places=3)
                self.assertAlmostEqual(train.wsd_lr(12816, 18310, 12817, 1.0, 62, sqrt_decay=False), 1.0)

    def future_run(self, arm, accelerator=None):
        src = common.arm_source(self.suite, arm)
        out = Path(self.tmp.name) / f"run-{arm}-{accelerator}"
        (out / "segments" / "s").mkdir(parents=True)
        events = []

        class Meter:
            segment = "s"

            def __init__(self):
                self.out = out

            def emit(self, event, **fields):
                events.append((event, fields))

        args = argparse.Namespace(future_supervision="candidate", matched_schedule=True,
                                  dense_endpoint=None, accelerator=accelerator, range_scaled_mlp=bool(accelerator),
                                  stop_after_update=None, joint_study=None, branch_from=None)
        with source_modules(src):
            from future_run import FutureRun
            run = FutureRun(args, Meter(), out, {"bos_token_id": 32759})
        return run, events, out

    def test_matched_future_run_needs_no_receipt_and_never_gates(self):
        run, _, out = self.future_run("original-mtp")
        self.assertTrue((out / "segments" / "s" / "training-exposures.tsv").exists())
        self.assertIsNone(run.horizon)
        for done in (3000, 5750, 6000):
            self.assertFalse(run.gate(done, 3.3, None, None, None))
        self.assertIsNone(run.state()["gate_reference_sha256"])

    def test_accelerated_keeps_its_numerical_health_stop(self):
        run, events, _ = self.future_run("accelerated-mtp", accelerator="fp16")
        self.assertTrue(run.accelerated)
        self.assertFalse(run.paired)
        run.health = {"late_gate_ratios": [1.0, 1.0, 1.0], "projection_rms": 20.0, "feature_share": 0.1}
        self.assertFalse(run.gate(4250, 3.3, None, None, None))
        self.assertFalse(run.gate(6000, 3.3, None, None, None))
        # Sustained 2x LR on the matched schedule naturally approaches projection_rms ~128:
        # keep logging projection_rms without tripping a false-positive stop.
        run.health = {"late_gate_ratios": [1.0, 1.0, 1.0], "projection_rms": 140.0, "feature_share": 0.1}
        self.assertFalse(run.gate(6250, 3.3, None, None, None))
        self.assertFalse(run.gate(6500, 3.3, None, None, None))
        self.assertEqual(events[-1][0], "accelerator_health")
        self.assertEqual(events[-1][1]["projection_rms"], 140.0)
        # Gate-ratio blowup (persisting twice) and feature-share collapse still stop training.
        run.health = {"late_gate_ratios": [1.0, 1.0, 1.6], "projection_rms": 20.0, "feature_share": 0.1}
        self.assertFalse(run.gate(6750, 3.3, None, None, None))
        self.assertTrue(run.gate(7000, 3.3, None, None, None))
        run.gate_warnings = 0
        run.health = {"late_gate_ratios": [1.0, 1.0, 1.0], "projection_rms": 20.0, "feature_share": 0.9}
        self.assertTrue(run.gate(7250, 3.3, None, None, None))
        self.assertEqual(events[-1][0], "accelerator_health")

    def test_meter_restore_accepts_matched_and_stop_on_target_flags(self):
        import os
        from unittest import mock

        for arm, spec in ARMS["arms"].items():
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as tmp:
                src = common.arm_source(self.suite, arm)
                out = Path(tmp) / "run"
                seg1, seg2 = "seg1", "seg2"
                (out / "segments" / seg1).mkdir(parents=True)
                (out / "segments" / seg2).mkdir(parents=True)
                ckpt_path = out / "latest.pt"
                ckpt_path.write_bytes(b"ckpt")
                argv = ["--data-dir", str(Path(tmp) / "data"), "--out-dir", str(out),
                        "--resume", str(ckpt_path), *spec["train_args"]]
                with source_modules(src):
                    import track_c as tc
                    import train
                    with mock.patch.object(sys, "argv", ["train.py", *argv]):
                        args = train.parse_args()
                    sources = {p.name: "0" * 64 for p in src.glob("*.py")}
                    env_json = {"run_id": "run1", "corpus": {"a": "1"}, "source_sha256": sources}
                    (out / "segments" / seg2 / "environment.json").write_text(json.dumps(env_json))
                    (out / "attempts.jsonl").write_text(
                        json.dumps({"segment": seg1}) + "\n" + json.dumps({"segment": seg2}) + "\n"
                    )
                    (out / "metrics.jsonl").write_text(
                        json.dumps({"event": "checkpoint", "segment": seg1, "step": 250, "tokens": 250 * 163840})
                        + "\n"
                    )
                    (out / "segments" / seg1 / "training-exposures.tsv").write_text("")
                    with mock.patch.dict(os.environ, {"MINIPLE_LAUNCH_NS": "1", "MINIPLE_SEGMENT": seg2}):
                        meter = tc.RunMeter(args)
                    saved_args = dict(vars(args), resume=None, out_dir=out)
                    loaders = {
                        "stage1": {"pos": 0, "rng": 0},
                        "val": {"pos": 0, "rng": 0},
                        "decay_l2": {"pos": 0, "rng": 0},
                        "decay_l3": {"loaders": {"l2": {"pos": 0, "rng": 0}, "qa": {"pos": 0, "rng": 0},
                                                 "style": {"pos": 0, "rng": 0}}, "index": 0, "pattern": ()},
                        "sampled_softmax": {"sweep_offset": 0},
                    }
                    ckpt = {
                        "step": 249, "model": {}, "optimizer": {}, "scaler": {},
                        "schedule": {"tokens_per_step": 163840}, "loader_states": loaders,
                        "torch_rng": 0, "numpy_rng": 0, "python_rng": 0, "args": saved_args,
                        "track_c": {
                            "version": 1, "run_id": "run1", "segment": seg1, "completed_updates": 250,
                            "sources": meter.sources, "tokens": 250 * 163840, "exposure_exact": True,
                            "replay_bound": 0, "corpus": {"a": "1"}, "previous": None, "first": None,
                        },
                    }
                    if hasattr(meter, "_restore_state"):
                        meter._restore_state(ckpt, args, ckpt_path, common.sha256_file(ckpt_path))
                    else:
                        meter.restore(ckpt, args, ckpt_path)
                    self.assertEqual(meter.tokens, 250 * 163840)

    def test_train_arm_creates_run_dir_for_accelerated_capacity_check(self):
        import io
        from unittest import mock

        src = common.arm_source(self.suite, "accelerated-mtp")
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing_run"
            # Without run_dir created, accelerated-mtp's launcher fails in shutil.disk_usage(out).
            with source_modules(src):
                sys.path.insert(0, str(src / "scripts"))
                try:
                    import track_c_launch
                    with self.assertRaises(FileNotFoundError):
                        track_c_launch.checkpoint_capacity(missing)
                finally:
                    sys.path.remove(str(src / "scripts"))
                    sys.modules.pop("track_c_launch", None)

            out = Path(tmp) / "step_out"
            run_dir_existed = []

            class FakeProc:
                stdout = io.StringIO("")

                def wait(self):
                    return 0

            def fake_popen(cmd, **kwargs):
                run_dir_existed.append((out / "run").is_dir())
                return FakeProc()

            with mock.patch.object(train_arm, "gpu_uuid", return_value="GPU-TEST"), \
                 mock.patch.object(train_arm.subprocess, "run", return_value=None), \
                 mock.patch.object(train_arm.subprocess, "Popen", side_effect=fake_popen):
                code = train_arm.main([
                    "--arm", "accelerated-mtp", "--suite-dir", str(self.suite),
                    "--data-dir", str(Path(tmp) / "data"), "--out", str(out),
                    "--stop-after-update", "250",
                ])
            self.assertEqual(code, 0)
            self.assertEqual(run_dir_existed, [True])


def write_run(run_dir: Path, ces: list[float], *, final="complete", target_at=None):
    """A minimal raw event log in the snapshots' Track C format."""
    run_dir.mkdir(parents=True)
    (run_dir / "segments" / "s").mkdir(parents=True)
    (run_dir / "attempts.jsonl").write_text(json.dumps({"segment": "s"}) + "\n")
    rows = [{"event": "start", "segment": "s", "seconds": 1.0, "step": 0, "tokens": 0, "parameters": 146496016,
             "trainable": 146496016, "run_id": "r"},
            {"event": "training_start", "segment": "s", "seconds": 4.0, "step": 0, "tokens": 0}]
    step = 0
    for i, ce in enumerate(ces):
        step = 250 * (i + 1)
        rows.append({"event": "train", "segment": "s", "seconds": 10.0 * step, "step": step,
                     "tokens": 163840 * step, "tokens_per_second": 1e5 + i, "requested_width": 10240,
                     "steady_window": i > 0, "peak_allocated_bytes": 2**34, "peak_reserved_bytes": 2**35})
        rows.append({"event": "validation", "segment": "s", "seconds": 10.0 * step + 2, "step": step,
                     "tokens": 163840 * step, "consumed_tokens": 163840 * step, "loss": ce, "eligible": True})
        if target_at == step:
            rows.append({"event": "checkpoint", "segment": "s", "seconds": 10.0 * step + 3, "step": step,
                         "tokens": 163840 * step, "roles": ["target.pt", f"partial_{step}.pt"]})
            rows.append({"event": "target_stop", "segment": "s", "seconds": 10.0 * step + 3, "step": step})
            break
    rows.append({"event": final, "segment": "s", "seconds": 10.0 * step + 4, "step": step,
                 "tokens": 163840 * step})
    (run_dir / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run_dir / "segments" / "s" / "exit.json").write_text(json.dumps({"seconds": 10.0 * step + 5}))
    return step


class RunSummaryAndReport(unittest.TestCase):
    def test_reached_run_reports_first_crossing_and_both_clocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            write_run(run, [3.2, 3.009, 3.007, 3.0], final="partial", target_at=750)
            s = common.summarize_run(run, TARGET)
            self.assertEqual(s["status"], "reached")
            self.assertEqual(s["qualifying"]["step"], 750)
            self.assertEqual(s["preceding"]["ce"], 3.009)
            self.assertEqual(s["primary_seconds_to_target"], 7503.0)
            self.assertEqual(s["secondary_seconds_to_target"], 7499.0)
            self.assertEqual(s["finish_reason"], "target")
            self.assertAlmostEqual(s["peak_allocated_gib"], 16.0)
            self.assertEqual(s["median_steady_tokens_per_second"], {"10240": 1e5 + 1.5})

    def test_missed_target_is_not_reached_and_has_no_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            write_run(run, [3.3, 3.1, 3.009])
            s = common.summarize_run(run, TARGET)
            self.assertEqual(s["status"], "not reached")
            self.assertIsNone(s["qualifying"])
            self.assertIsNone(s["primary_seconds_to_target"])
            self.assertEqual(s["best_scheduled"]["ce"], 3.009)

    def test_torn_last_line_is_tolerated_but_not_an_interior_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            write_run(run, [3.3])
            with (run / "metrics.jsonl").open("a") as f:
                f.write('{"event": "tra')
            self.assertEqual(common.summarize_run(run, TARGET)["status"], "not reached")
            lines = (run / "metrics.jsonl").read_text().splitlines()
            (run / "metrics.jsonl").write_text("\n".join([lines[0], "{bad", *lines[1:]]) + "\n")
            with self.assertRaises(json.JSONDecodeError):
                common.summarize_run(run, TARGET)

    def evaluated_suite(self, tmp, arm="baseline", prefix="train", **overrides):
        suite = Path(tmp)
        write_run(suite / f"{prefix}_{arm}" / "run", [3.2, 3.007], final="partial", target_at=500)
        (suite / f"{prefix}_{arm}" / "run" / "target.pt").write_bytes(b"ckpt")
        sha = common.sha256_file(suite / f"{prefix}_{arm}" / "run" / "target.pt")
        out = suite / f"eval_{arm}"
        common.write_json(out / "checkpoint.json", {"checkpoint": "target.pt", "checkpoint_sha256": sha})
        common.write_json(out / "frozen-validation.json", {"step": 500, "loss": 3.007, "checkpoint_sha256": sha})
        results = {task: {"sample_len": n, f"{metric},none": 0.5} for task, _, metric, n in report.TASKS}
        bench = {"checkpoint_sha256": sha, "limit": None, "truncated_requests": 0, "results": results}
        bench.update(overrides)
        common.write_json(out / "benchmarks.json", bench)
        return suite

    def test_report_gates_pass_and_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite = self.evaluated_suite(tmp)
            row = report.arm_row("baseline", ARMS["arms"]["baseline"], suite, TARGET)
            self.assertTrue(row["passed"], row["failures"])
            self.assertEqual(row["scores"]["PIQA"], 50.0)
            text = report.markdown([row], report.fast16_row())
            self.assertIn("| MiniPLE baseline | reached | 500 | 3.007000 | 3.200000 |", text)
            self.assertIn("Fast16 (separate instance, 350 W)", text)
        for override in ({"limit": 20}, {"truncated_requests": 2}, {"checkpoint_sha256": "0" * 64}):
            with tempfile.TemporaryDirectory() as tmp, self.subTest(override=override):
                suite = self.evaluated_suite(tmp, **override)
                self.assertFalse(report.arm_row("baseline", ARMS["arms"]["baseline"], suite, TARGET)["passed"])

    def test_smoke_report_reads_pilot_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite = self.evaluated_suite(tmp, prefix="pilot")
            json_out = Path(tmp) / "s.json"
            code = report.main(["--suite-dir", str(suite), "--md-out", str(Path(tmp) / "r.md"),
                                "--json-out", str(json_out), "--run-prefix", "pilot"])
            self.assertEqual(code, 0)
            self.assertEqual([row["arm"] for row in json.loads(json_out.read_text())["arms"]], ["baseline"])
            self.assertEqual(report.main(["--suite-dir", str(suite), "--md-out", str(Path(tmp) / "r.md"),
                                          "--json-out", str(json_out)]), 1)

    def test_submission_checkpoint_follows_the_course_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for name in ("target.pt", "partial_250.pt", "partial_2000.pt"):
                (run / name).write_bytes(b"x")
            self.assertEqual(evaluate_arm.submission_checkpoint(run, {"status": "reached"}).name, "target.pt")
            self.assertEqual(evaluate_arm.submission_checkpoint(run, {"status": "stopped (x)"}).name,
                             "partial_2000.pt")
            (run / "final_l3_mix.pt").write_bytes(b"x")
            self.assertEqual(evaluate_arm.submission_checkpoint(run, {"status": "not reached"}).name,
                             "final_l3_mix.pt")

    def test_train_command_goes_through_the_track_c_launcher(self):
        command = train_arm.train_command(Path("src"), Path("/data"), Path("/run"), ["--track-c"], 250)
        self.assertEqual(command[1:5], ["scripts/track_c_launch.py", "launch", "/data", "--out"])
        split = command.index("--")
        self.assertEqual(command[split + 2:split + 4], ["-u", "train.py"])
        self.assertEqual(command[-2:], ["--stop-after-update", "250"])

    def test_early_stopped_full_run_fails_report_gate_but_pilot_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite = Path(tmp)
            for prefix, reason in (("train", "numerical_health"), ("pilot", None)):
                run = suite / f"{prefix}_baseline" / "run"
                write_run(run, [3.5], final="partial")
                if reason:
                    with (run / "metrics.jsonl").open("a") as f:
                        f.write(json.dumps({"event": "future_supervision_finish", "segment": "s",
                                            "seconds": 2505.0, "step": 250, "reason": reason}) + "\n")
                ckpt = run / "partial_250.pt"
                ckpt.write_bytes(b"ckpt")
                sha = common.sha256_file(ckpt)
                eval_dir = suite / "eval_baseline"
                common.write_json(eval_dir / "checkpoint.json",
                                  {"checkpoint": ckpt.name, "checkpoint_sha256": sha})
                common.write_json(eval_dir / "frozen-validation.json",
                                  {"step": 250, "loss": 3.5, "checkpoint_sha256": sha})
                results = {task: {"sample_len": n, f"{metric},none": 0.5}
                           for task, _, metric, n in report.TASKS}
                common.write_json(eval_dir / "benchmarks.json",
                                  {"checkpoint_sha256": sha, "limit": None,
                                   "truncated_requests": 0, "results": results})
                row = report.arm_row("baseline", ARMS["arms"]["baseline"], suite, TARGET, run_prefix=prefix)
                if prefix == "train":
                    self.assertFalse(row["passed"])
                    self.assertIn("run stopped (numerical_health)", row["failures"])
                else:
                    self.assertTrue(row["passed"], row["failures"])

    def test_multiresume_summary_sums_segment_clocks_and_prunes_discarded_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            (run / "segments" / "s1").mkdir(parents=True)
            (run / "segments" / "s2").mkdir(parents=True)
            (run / "attempts.jsonl").write_text(
                json.dumps({"segment": "s1"}) + "\n" + json.dumps({"segment": "s2"}) + "\n"
            )
            (run / "segments" / "s1" / "exit.json").write_text(json.dumps({"seconds": 5000.0}))
            (run / "segments" / "s2" / "exit.json").write_text(json.dumps({"seconds": 3000.0}))
            rows = [
                {"event": "start", "segment": "s1", "seconds": 1.0, "step": 0, "tokens": 0, "run_id": "r"},
                {"event": "training_start", "segment": "s1", "seconds": 5.0, "step": 0, "tokens": 0},
                {"event": "validation", "segment": "s1", "seconds": 1000.0, "step": 250,
                 "tokens": 250 * 163840, "loss": 3.20, "eligible": True},
                {"event": "checkpoint", "segment": "s1", "seconds": 1002.0, "step": 250,
                 "tokens": 250 * 163840, "roles": ["latest.pt"]},
                # Discarded tail after s1 checkpoint (crashed before saving step 500).
                {"event": "validation", "segment": "s1", "seconds": 4000.0, "step": 500,
                 "tokens": 500 * 163840, "loss": 3.005, "eligible": True},
                # Resumed segment s2 from s1 checkpoint at step 250.
                {"event": "start", "segment": "s2", "seconds": 2.0, "step": 250, "tokens": 250 * 163840,
                 "run_id": "r", "parent": {"run_id": "r", "segment": "s1", "step": 250,
                                           "anchor_event": "checkpoint"}},
                {"event": "training_start", "segment": "s2", "seconds": 6.0, "step": 250, "tokens": 250 * 163840},
                {"event": "validation", "segment": "s2", "seconds": 1500.0, "step": 500,
                 "tokens": 500 * 163840, "loss": 3.05, "eligible": True},
                {"event": "validation", "segment": "s2", "seconds": 2900.0, "step": 750,
                 "tokens": 750 * 163840, "loss": 3.007, "eligible": True},
                {"event": "checkpoint", "segment": "s2", "seconds": 2905.0, "step": 750,
                 "tokens": 750 * 163840, "roles": ["target.pt", "partial_750.pt"]},
                {"event": "target_stop", "segment": "s2", "seconds": 2905.0, "step": 750},
                {"event": "partial", "segment": "s2", "seconds": 2906.0, "step": 750, "tokens": 750 * 163840},
            ]
            (run / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            s = common.summarize_run(run, TARGET)
            self.assertEqual(s["status"], "reached")
            self.assertEqual(s["scheduled_validations"], 3)
            self.assertEqual(s["qualifying"]["step"], 750)
            self.assertEqual(s["preceding"]["ce"], 3.05)
            self.assertEqual(s["primary_seconds_to_target"], 5000.0 + 2905.0)
            self.assertEqual(s["secondary_seconds_to_target"], 5000.0 + 2905.0 - 5.0)


class PlansAndRunner(unittest.TestCase):
    def test_every_plan_validates_and_dry_runs(self):
        for path in sorted((HERE / "suites").glob("*.json")):
            with self.subTest(plan=path.name), tempfile.TemporaryDirectory() as tmp:
                plan = run_suite.load_plan(path)
                self.assertEqual(run_suite.dry_run(plan, Path(tmp) / plan["suite"]), [])
                names = [s["name"] for s in plan["steps"]]
                for step in plan["steps"]:
                    if step["name"].startswith(("train_", "eval_", "pilot_")):
                        arm = step["args"][step["args"].index("--arm") + 1]
                        self.assertIn(arm, ARMS["arms"])
                    if step["name"].startswith("train_"):
                        self.assertNotIn("--stop-after-update", step["args"])
                        self.assertEqual(step["requires"], [step["name"].replace("train_", "pilot_")])
                    if step["name"].startswith("eval_"):
                        source = step["args"][step["args"].index("--run-dir") + 1].split("/")[1]
                        self.assertIn(source, step["requires"])
                        self.assertEqual(source.split("_", 1)[1], step["name"].split("_", 1)[1])
                self.assertEqual(names[-1], "report")

    def test_wrong_gpu_writes_nothing_and_failed_requirements_skip(self):
        plan = run_suite.load_plan(HERE / "suites" / "rtx3090_matched_baseline.json")
        gpu = {"name": "NVIDIA GeForce RTX 3090", "uuid": "u", "power_limit_w": 420.0, "temperature_c": 30.0}
        with tempfile.TemporaryDirectory() as tmp:
            code, record = run_suite.run_suite(plan, Path(tmp) / "s", read_gpu=lambda: gpu)
            self.assertEqual(code, run_suite.WRONG_GPU_EXIT)
            self.assertFalse((Path(tmp) / "s").exists())
            ran = []
            ok = dict(gpu, power_limit_w=350.0)

            def step(step, suite_dir, out_dir):
                ran.append(step["name"])
                return 1 if step["name"] == "prepare_data" else 0

            code, record = run_suite.run_suite(plan, Path(tmp) / "s", read_gpu=lambda: ok, run_step=step)
            self.assertEqual(code, run_suite.STEP_FAILED_EXIT)
            skipped = [s["name"] for s in record["steps"] if s["status"] == "skipped"]
            self.assertIn("pilot_baseline", skipped)
            self.assertIn("train_baseline", skipped)
            self.assertIn("report", ran)

    def test_remote_script_checks_the_gpu_before_installing(self):
        plan = run_suite.load_plan(HERE / "suites" / "rtx3090_matched_all.json")
        script = vast.build_remote_script("development/matched-schedule/suites/rtx3090_matched_all.json",
                                          plan, commit="abc")
        self.assertLess(script.index("GPU check"), script.index("apt-get"))
        self.assertLess(script.index("apt-get"), script.index("git config"))
        self.assertLess(script.index("git config"), script.index("git rev-parse HEAD"))
        self.assertLess(script.index("git rev-parse HEAD"), script.index("install.sh"))
        self.assertIn("p >= 344.5 && p <= 355.5", script)
        self.assertIn("--no-same-owner", script)
        self.assertIn("git rev-parse HEAD", script)
        self.assertIn("development/runner/run_suite.py", script)
        self.assertNotIn("VAST_API_KEY", script)

    def test_downloads_keep_checkpoints_but_not_rolling_states(self):
        self.assertIn("latest.pt", vast.download_excludes(False))
        self.assertNotIn("*.pt", vast.download_excludes(False))
        self.assertIn("*.pt", vast.download_excludes(True))

    def test_settings_hide_the_key_and_env_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / ".env"
            env.write_text("# comment\nVAST_API_KEY='secret'\nVAST_DISK_GB=80\n")
            settings = vast.load_vast_settings(env, {"VAST_DISK_GB": "120"})
            self.assertEqual(settings["VAST_DISK_GB"], "120")
            self.assertEqual(settings["VAST_API_KEY"], "secret")
            self.assertNotIn("VAST_API_KEY", vast.public_vast_settings(settings))

    def test_wrong_gpu_on_vast_leaves_suite_dir_clean_for_retry(self):
        class FakeClient:
            destroyed = []

            def create_instance(self, offer_id, *, image, disk_gb, label):
                return 42

            def destroy_instance(self, instance_id):
                self.destroyed.append(instance_id)
                return {}

        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            plan_path = HERE / "suites" / "rtx3090_matched_smoke.json"
            client = FakeClient()
            code = vast.run_suite_on_vast(
                plan_path,
                settings=dict(vast.VAST_DEFAULTS, VAST_API_KEY="k"),
                offer_id=99,
                allow_dirty=True,
                client=client,
                runs_dir=runs_dir,
                remote_runner=lambda *args: run_suite.WRONG_GPU_EXIT,
            )
            self.assertEqual(code, run_suite.WRONG_GPU_EXIT)
            self.assertEqual(client.destroyed, [42])
            self.assertFalse((runs_dir / "rtx3090_matched_smoke").exists())

    def test_prepare_data_compare_hashes_each_file_once(self):
        from unittest import mock
        import prepare_data

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            expected = {}
            for name in prepare_data.CHECKED:
                (data / name).write_bytes(name.encode())
                expected[name] = common.sha256_file(data / name)
            with mock.patch.object(prepare_data, "sha256_file", wraps=common.sha256_file) as spy:
                out = prepare_data.compare(data, expected)
            self.assertEqual(spy.call_count, len(prepare_data.CHECKED))
            self.assertTrue(all(item["match"] for item in out.values()))

    @unittest.skipUnless(shutil.which("git"), "git not installed")
    def test_export_clone_ships_git_metadata_at_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            (repo / "a.txt").write_text("a")
            subprocess.run([*git, "add", "a.txt"], cwd=repo, check=True)
            subprocess.run([*git, "commit", "-q", "-m", "a"], cwd=repo, check=True)
            tar_path = Path(tmp) / "src.tar.gz"
            commit = vast.export_clone(repo, tar_path)
            with tarfile.open(tar_path) as archive:
                names = archive.getnames()
            self.assertIn("./.git/HEAD", names)
            self.assertIn("./a.txt", names)
            self.assertEqual(len(commit), 40)
            (repo / "a.txt").write_text("changed")
            with self.assertRaises(RuntimeError):
                vast.export_clone(repo, tar_path)


if __name__ == "__main__":
    unittest.main()
