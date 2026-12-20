"""CPU checks for the one-GPU experiment suite runner (fake GPU, clock and steps)."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_suite

A10 = {"name": "NVIDIA A10", "uuid": "GPU-a", "power_limit_w": 150.0}


def plan(**overrides):
    value = {
        "suite": "s1",
        "gpu": {"name": "NVIDIA A10", "power_limit_w": 150},
        "baseline_wait_s": 180,
        "cooldown": {"tolerance_c": 1, "max_wait_s": 60, "poll_s": 10},
        "steps": [
            {"name": "control", "kind": "profile", "env": {"MAX_STEPS": "5"}},
            {"name": "bench", "kind": "microbench", "args": ["--case", "loss-head"]},
        ],
    }
    value.update(overrides)
    return value


class FakeGpu:
    """Temperatures are returned in order; the last one repeats."""

    def __init__(self, temperatures, gpu=A10, uuids=None):
        self.temperatures = list(temperatures)
        self.gpu = gpu
        self.uuids = list(uuids or [])
        self.reads = 0

    def __call__(self):
        self.reads += 1
        temperature = (
            self.temperatures.pop(0)
            if len(self.temperatures) > 1
            else (self.temperatures[0])
        )
        uuid = self.uuids.pop(0) if self.uuids else self.gpu["uuid"]
        return {**self.gpu, "uuid": uuid, "temperature_c": temperature}


class Clock:
    def __init__(self):
        self.t = 1000.0
        self.sleeps = []

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.t += seconds

    def now(self):
        return self.t


class PlanValidationTests(unittest.TestCase):
    def test_valid_plan_passes(self):
        run_suite.validate_plan(plan())

    def test_invalid_plans_are_rejected(self):
        bad = [
            plan(suite="../x"),
            plan(steps=[]),
            plan(gpu={"name": "", "power_limit_w": 150}),
            plan(gpu={"name": "NVIDIA A10"}),
            plan(
                gpu={
                    "name": "NVIDIA A10",
                    "power_limit_min_w": 350,
                    "power_limit_max_w": 300,
                }
            ),
            plan(cooldown={"tolerance_c": 1, "max_wait_s": 60, "poll_s": 0}),
            plan(
                cooldown={
                    "tolerance_c": 1,
                    "max_wait_s": 60,
                    "poll_s": 10,
                    "plateau_window_s": 30,
                }
            ),
            plan(
                cooldown={
                    "tolerance_c": 1,
                    "max_wait_s": 60,
                    "poll_s": 10,
                    "plateau_window_s": 0,
                    "plateau_delta_c": 0.5,
                }
            ),
            plan(
                cooldown={
                    "tolerance_c": 1,
                    "max_wait_s": 60,
                    "poll_s": 10,
                    "plateau_window_s": 30,
                    "plateau_delta_c": -0.1,
                }
            ),
            plan(steps=[{"name": "a", "kind": "profile"}] * 2),
            plan(steps=[{"name": "a", "kind": "shell"}]),
            plan(steps=[{"name": "a", "kind": "profile", "env": {"OUT_DIR": "x"}}]),
            plan(steps=[{"name": "a", "kind": "profile", "env": {"MAX_STEPS": 5}}]),
            plan(steps=[{"name": "a", "kind": "microbench", "args": ["--out", "x"]}]),
            plan(steps=[{"name": "a", "kind": "unittest"}]),
            plan(
                steps=[
                    {"name": "a", "kind": "profile", "requires": ["b"]},
                    {"name": "b", "kind": "profile"},
                ]
            ),
        ]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(run_suite.PlanError):
                run_suite.validate_plan(value)

    def test_committed_suite_plans_are_valid(self):
        for path in sorted((ROOT / "experiments" / "suites").glob("*.json")):
            with self.subTest(path=path.name):
                run_suite.load_plan(path)


class GpuTests(unittest.TestCase):
    def test_parse_nvidia_smi_query(self):
        line = "NVIDIA A10, GPU-1b0d, 150.00, 43\n"
        self.assertEqual(
            run_suite.parse_gpu_query(line),
            {
                "name": "NVIDIA A10",
                "uuid": "GPU-1b0d",
                "power_limit_w": 150.0,
                "temperature_c": 43.0,
            },
        )

    def test_mismatch_detects_model_and_power_limit(self):
        expected = {"name": "NVIDIA A10", "power_limit_w": 150}
        self.assertIsNone(run_suite.gpu_mismatch(expected, A10))
        a10g = {**A10, "name": "NVIDIA A10G", "power_limit_w": 300.0}
        self.assertIn("A10G", run_suite.gpu_mismatch(expected, a10g))
        capped = {**A10, "power_limit_w": 120.0}
        self.assertIn("power limit", run_suite.gpu_mismatch(expected, capped))
        ranged = {
            "name": "NVIDIA GeForce RTX 3090",
            "power_limit_min_w": 345,
            "power_limit_max_w": 485,
        }
        rtx = {
            "name": "NVIDIA GeForce RTX 3090",
            "uuid": "GPU-3090",
            "power_limit_w": 390.0,
        }
        self.assertIsNone(run_suite.gpu_mismatch(ranged, rtx))
        self.assertIn(
            "power limit",
            run_suite.gpu_mismatch(ranged, {**rtx, "power_limit_w": 250.0}),
        )


COOLDOWN = {"tolerance_c": 1, "max_wait_s": 60, "poll_s": 10}


class CooldownTests(unittest.TestCase):
    def test_waits_until_within_tolerance(self):
        clock = Clock()
        temperatures = iter([60.0, 55.0, 46.0, 45.5])
        result = run_suite.wait_for_baseline(
            45.0, COOLDOWN, lambda: next(temperatures), clock.sleep
        )
        self.assertEqual(clock.sleeps, [10, 10])
        self.assertEqual(
            result,
            {
                "start_temperature_c": 46.0,
                "cooldown_waited_s": 20,
                "cooldown_reached": True,
            },
        )

    def test_wait_is_capped_and_recorded(self):
        clock = Clock()
        result = run_suite.wait_for_baseline(45.0, COOLDOWN, lambda: 70.0, clock.sleep)
        self.assertEqual(sum(clock.sleeps), 60)
        self.assertFalse(result["cooldown_reached"])
        self.assertEqual(result["cooldown_waited_s"], 60)

    def test_no_wait_when_already_cool(self):
        clock = Clock()
        result = run_suite.wait_for_baseline(45.0, COOLDOWN, lambda: 44.0, clock.sleep)
        self.assertEqual(clock.sleeps, [])
        self.assertTrue(result["cooldown_reached"])

    def test_plateau_stops_early_when_gpu_stabilizes_above_baseline(self):
        clock = Clock()
        cfg = {
            "tolerance_c": 3,
            "max_wait_s": 180,
            "poll_s": 10,
            "plateau_window_s": 30,
            "plateau_delta_c": 0.5,
        }
        temps = iter([65.0, 54.0, 48.0, 46.5, 46.2, 46.1, 46.0])
        result = run_suite.wait_for_baseline(
            42.0, cfg, lambda: next(temps), clock.sleep
        )
        self.assertEqual(result["cooldown_waited_s"], 60.0)
        self.assertFalse(result["cooldown_reached"])
        self.assertTrue(result["cooldown_stabilized"])
        self.assertEqual(result["cooldown_reason"], "plateau")
        self.assertEqual(result["start_temperature_c"], 46.0)

    def test_plateau_still_exits_on_baseline_first(self):
        clock = Clock()
        cfg = {
            "tolerance_c": 3,
            "max_wait_s": 180,
            "poll_s": 10,
            "plateau_window_s": 30,
            "plateau_delta_c": 0.5,
        }
        temps = iter([60.0, 50.0, 44.5])
        result = run_suite.wait_for_baseline(
            42.0, cfg, lambda: next(temps), clock.sleep
        )
        self.assertEqual(result["cooldown_waited_s"], 20.0)
        self.assertTrue(result["cooldown_reached"])
        self.assertTrue(result["cooldown_stabilized"])
        self.assertEqual(result["cooldown_reason"], "baseline")

    def test_plateau_does_not_trigger_while_still_cooling_fast(self):
        clock = Clock()
        cfg = {
            "tolerance_c": 3,
            "max_wait_s": 60,
            "poll_s": 10,
            "plateau_window_s": 30,
            "plateau_delta_c": 0.5,
        }
        temps = iter([70.0, 68.0, 66.0, 64.0, 62.0, 60.0, 58.0])
        result = run_suite.wait_for_baseline(
            42.0, cfg, lambda: next(temps), clock.sleep
        )
        self.assertEqual(result["cooldown_waited_s"], 60.0)
        self.assertFalse(result["cooldown_reached"])
        self.assertFalse(result["cooldown_stabilized"])
        self.assertEqual(result["cooldown_reason"], "timeout")


class RunSuiteTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.clock = Clock()
        self.ran = []
        self.done = []

    def fake_step(self, code=0):
        def run(step, data_dir, out_dir):
            self.ran.append(step["name"])
            out_dir.mkdir(parents=True)
            return code

        return run

    def run_with(self, gpu, value=None, step=None):
        return run_suite.run_suite(
            value or plan(),
            self.root / "s1",
            self.root / "data",
            read_gpu=gpu,
            run_step=step or self.fake_step(),
            sleep=self.clock.sleep,
            now=self.clock.now,
            on_step_done=self.done.append,
        )

    def test_wrong_gpu_runs_nothing_and_writes_nothing(self):
        gpu = FakeGpu([30.0], gpu={**A10, "name": "NVIDIA A10G"})
        code, record = self.run_with(gpu)
        self.assertEqual(code, run_suite.WRONG_GPU_EXIT)
        self.assertEqual(record["status"], "wrong_gpu")
        self.assertEqual(self.ran, [])
        self.assertFalse((self.root / "s1").exists())  # restart with the same name

    def test_baseline_after_settling_then_steps_in_order(self):
        # read 1: model check; 2: baseline after 180 s; then per step:
        # UUID check, cooldown read(s), end read.
        gpu = FakeGpu([40.0, 44.0, 44.0, 44.0, 60.0, 60.0, 60.0, 50.0, 45.0, 59.0])
        code, record = self.run_with(gpu)
        self.assertEqual(code, 0)
        self.assertEqual(self.clock.sleeps[0], 180)
        self.assertEqual(record["baseline_temperature_c"], 44.0)
        self.assertEqual(self.ran, ["control", "bench"])
        first, second = record["steps"]
        self.assertTrue(first["cooldown_reached"])
        self.assertEqual(first["cooldown_waited_s"], 0)
        self.assertEqual(second["cooldown_waited_s"], 20)
        self.assertEqual(second["start_temperature_c"], 45.0)
        self.assertEqual(second["end_temperature_c"], 59.0)
        saved = json.loads((self.root / "s1" / "suite.json").read_text())
        self.assertEqual(saved["status"], "completed")
        self.assertEqual(saved["steps"], record["steps"])
        self.assertEqual(
            self.done, [self.root / "s1" / "control", self.root / "s1" / "bench"]
        )

    def test_gpu_change_stops_the_suite(self):
        gpu = FakeGpu([40.0], uuids=["GPU-a", "GPU-a", "GPU-b"])
        code, record = self.run_with(gpu)
        self.assertEqual(code, run_suite.GPU_CHANGED_EXIT)
        self.assertEqual(record["status"], "gpu_changed")
        self.assertEqual(self.ran, [])

    def test_failed_step_is_recorded_and_the_suite_continues(self):
        code, record = self.run_with(FakeGpu([40.0]), step=self.fake_step(code=2))
        self.assertEqual(code, run_suite.STEP_FAILED_EXIT)
        self.assertEqual(record["status"], "completed_with_failures")
        self.assertEqual([s["exit_code"] for s in record["steps"]], [2, 2])

    def test_steps_requiring_a_failed_step_are_skipped(self):
        value = plan(
            steps=[
                {"name": "tests", "kind": "unittest", "args": ["discover"]},
                {"name": "a", "kind": "profile", "requires": ["tests"]},
                {"name": "b", "kind": "profile"},
            ]
        )

        def step(step, data_dir, out_dir):
            self.ran.append(step["name"])
            return 1 if step["name"] == "tests" else 0

        code, record = self.run_with(FakeGpu([40.0]), value=value, step=step)
        self.assertEqual(self.ran, ["tests", "b"])
        self.assertEqual(code, run_suite.STEP_FAILED_EXIT)
        statuses = [(s["name"], s["status"]) for s in record["steps"]]
        self.assertEqual(
            statuses, [("tests", "failed"), ("a", "skipped"), ("b", "succeeded")]
        )

    def test_steps_requiring_a_successful_step_run(self):
        value = plan(
            steps=[
                {"name": "tests", "kind": "unittest", "args": ["discover"]},
                {"name": "a", "kind": "profile", "requires": ["tests"]},
            ]
        )
        code, _ = self.run_with(FakeGpu([40.0]), value=value)
        self.assertEqual((code, self.ran), (0, ["tests", "a"]))

    def test_existing_suite_directory_is_never_reused(self):
        (self.root / "s1").mkdir()
        with self.assertRaises(FileExistsError):
            self.run_with(FakeGpu([40.0]))


class CommandTests(unittest.TestCase):
    def test_profile_environment_adds_smoke_args_paths_and_cold_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            (data / "smoke_args.txt").write_text("--micro-batch 2 --seq-len 64\n")
            step = {
                "name": "a",
                "kind": "profile",
                "env": {"EXTRA_ARGS": "--split-compile", "MAX_STEPS": "5"},
            }
            env = run_suite.profile_environment(step, data, Path("/out/a"))
        self.assertEqual(
            env["EXTRA_ARGS"], "--micro-batch 2 --seq-len 64 --split-compile"
        )
        self.assertEqual(env["OUT_DIR"], "/out/a")
        self.assertEqual(env["COMPILE_CACHE"], "cold")
        self.assertEqual(env["MAX_STEPS"], "5")

    def test_train_argv_reflects_track_c_variables(self):
        step = {
            "env": {
                "PROFILE_MODE": "off",
                "SPLIT_COMPILE": "1",
                "LIGER_CHUNK_MEM_CONST": "4",
                "EXTRA_ARGS": "--seq-len 64",
            }
        }
        step["env"].update(
            MLP_BACKEND="fused",
            ROPE_IMPL="pairswap",
            ATTN_SINK_ROWSUM="flash",
            DTYPE="fp16",
            FP16_ACCUM="1",
        )
        argv = run_suite.train_argv_for_step(step)
        self.assertIn("--split-compile", argv)
        self.assertIn("--fp16-accum", argv)
        self.assertEqual(argv[argv.index("--dtype") + 1], "fp16")
        for flag, value in (
            ("--mlp-backend", "fused"),
            ("--rope-impl", "pairswap"),
            ("--attn-sink-rowsum", "flash"),
        ):
            self.assertEqual(argv[argv.index(flag) + 1], value)
        self.assertEqual(argv[argv.index("--liger-chunk-mem-const") + 1], "4")
        self.assertEqual(argv[argv.index("--profile") + 1], "off")
        self.assertEqual(argv[-2:], ["--seq-len", "64"])

    def test_dry_run_flags_bad_train_flags_and_existing_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            value = copy.deepcopy(plan())
            value["steps"][0]["env"]["EXTRA_ARGS"] = "--no-such-flag"
            problems = run_suite.dry_run(value, root / "s1", root)
            self.assertTrue(any("rejects" in p for p in problems), problems)
            (root / "s1").mkdir()
            problems = run_suite.dry_run(plan(), root / "s1", root)
            self.assertTrue(any("exists" in p for p in problems), problems)

    def test_launcher_variables_match_profile_sh(self):
        text = (ROOT / "scripts" / "profile.sh").read_text()
        block = text[text.index("# Track C options (") :]
        for variable in (*run_suite.SWITCH_FLAGS, *run_suite.VALUE_FLAGS):
            self.assertIn(variable, run_suite.PROFILE_ENV_KEYS)
            self.assertIn("${" + variable, block)
        for variable, flag in {
            **run_suite.SWITCH_FLAGS,
            **run_suite.VALUE_FLAGS,
        }.items():
            self.assertIn(flag, block, variable)

    def test_dry_run_rejects_bad_microbench_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            value = plan(
                steps=[{"name": "b", "kind": "microbench", "args": ["--case", "nope"]}]
            )
            problems = run_suite.dry_run(value, Path(directory) / "s1", Path(directory))
        self.assertTrue(any("microbench rejects" in p for p in problems), problems)

    def test_microbench_output_goes_to_the_step_directory(self):
        step = {"name": "bench", "kind": "microbench", "args": ["--case", "x"]}
        command = run_suite.microbench_command(step, Path("/runs/s1/bench"))
        self.assertEqual(command[-2:], ["--out", "/runs/s1/bench/microbench.json"])


FAKE_PYTHON = """#!/bin/bash
# Exit with the next code from CODES (one per call); record each call.
echo "$*" >> "$CALLS"
n=$(wc -l < "$CALLS")
code=$(echo "$CODES" | cut -d, -f"$n")
exit "${code:-0}"
"""


class RetryScriptTests(unittest.TestCase):
    script = ROOT / "scripts" / "suite_until_gpu.sh"

    def run_script(self, codes, max_attempts="5", plan_exists=True):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake = root / "python"
            fake.write_text(FAKE_PYTHON)
            fake.chmod(0o755)
            plan = root / "plan.json"
            if plan_exists:
                plan.write_text("{}")
            calls = root / "calls.txt"
            calls.touch()
            env = {
                **os.environ,
                "PYTHON": str(fake),
                "CALLS": str(calls),
                "CODES": ",".join(str(c) for c in codes),
                "MAX_ATTEMPTS": max_attempts,
                "RETRY_SLEEP": "0",
            }
            result = subprocess.run(
                ["bash", str(self.script), str(plan)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            return result.returncode, calls.read_text().splitlines()

    def test_retries_only_on_the_wrong_gpu_exit_code(self):
        code, calls = self.run_script([3, 3, 0])
        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 3)
        self.assertTrue(
            all(c.startswith("scripts/modal_profile.py suite ") for c in calls)
        )

    def test_other_failures_stop_immediately(self):
        for failure in (1, 5):
            with self.subTest(failure=failure):
                code, calls = self.run_script([3, failure, 0])
                self.assertEqual((code, len(calls)), (failure, 2))

    def test_gives_up_after_max_attempts(self):
        code, calls = self.run_script([3, 3, 3, 3], max_attempts="3")
        self.assertEqual((code, len(calls)), (run_suite.WRONG_GPU_EXIT, 3))

    def test_rejects_bad_arguments(self):
        self.assertEqual(self.run_script([0], max_attempts="0")[0], 2)
        self.assertEqual(self.run_script([0], plan_exists=False)[0], 2)

    def test_exit_code_matches_run_suite(self):
        text = self.script.read_text()
        self.assertIn(f"wrong_gpu_exit={run_suite.WRONG_GPU_EXIT}", text)

    def test_profile_step_cleans_compiler_cache_by_default_and_respects_keep_flag(self):
        def fake_step(step, data_dir, out_dir):
            cache = out_dir / "compiler_cache" / "inductor"
            cache.mkdir(parents=True)
            (cache / "blob.bin").write_bytes(b"abc")
            return 0

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_clean = plan(steps=[{"name": "a", "kind": "profile"}])
            code, _ = run_suite.run_suite(
                p_clean,
                root / "s_clean",
                root,
                read_gpu=FakeGpu([30.0]),
                run_step=fake_step,
                sleep=lambda _: None,
            )
            self.assertEqual(code, 0)
            self.assertFalse((root / "s_clean" / "a" / "compiler_cache").exists())

            p_keep = plan(
                keep_compiler_cache=True,
                steps=[{"name": "a", "kind": "profile"}],
            )
            code2, _ = run_suite.run_suite(
                p_keep,
                root / "s_keep",
                root,
                read_gpu=FakeGpu([30.0]),
                run_step=fake_step,
                sleep=lambda _: None,
            )
            self.assertEqual(code2, 0)
            self.assertTrue((root / "s_keep" / "a" / "compiler_cache").exists())


class ScriptAndOverrideTests(unittest.TestCase):
    def test_validates_disk_gb_skip_cooldown_and_script_paths(self):
        for bad_disk in (0, -5, True, "80"):
            with self.assertRaises(run_suite.PlanError):
                run_suite.validate_plan(plan(disk_gb=bad_disk))
        run_suite.validate_plan(plan(disk_gb=80))

        for bad_script in (
            "/tmp/evil.py",
            "scripts/../train.py",
            "train.py",
            "scripts/does_not_exist_12345.py",
        ):
            with self.assertRaises(run_suite.PlanError):
                run_suite.validate_plan(
                    plan(
                        steps=[
                            {
                                "name": "s",
                                "kind": "script",
                                "script": bad_script,
                            }
                        ]
                    )
                )

        with self.assertRaises(run_suite.PlanError):
            run_suite.validate_plan(
                plan(
                    steps=[
                        {
                            "name": "s",
                            "kind": "profile",
                            "skip_cooldown": "yes",
                        }
                    ]
                )
            )

    def test_script_command_substitutes_dirs_and_runs_gating_and_overrides(self):
        step = {
            "name": "gate",
            "kind": "script",
            "skip_cooldown": True,
            "script": "scripts/check_a11_pilot.py",
            "args": ["--suite", "{suite_dir}", "--out", "{step_dir}/out.json"],
        }
        cmd = run_suite.script_command(step, Path("/tmp/s1"), Path("/tmp/s1/gate"))
        self.assertEqual(
            cmd,
            [
                sys.executable,
                "-u",
                "scripts/check_a11_pilot.py",
                "--suite",
                "/tmp/s1",
                "--out",
                "/tmp/s1/gate/out.json",
            ],
        )

        seen_data_dirs = []

        def fake_step(s, d, out_dir):
            seen_data_dirs.append((s["name"], str(d)))
            return 1 if s["name"] == "gate" else 0

        p = plan(
            steps=[
                {"name": "p1", "kind": "profile", "env": {"MAX_STEPS": "5"}},
                {**step, "requires": ["p1"]},
                {
                    "name": "p2",
                    "kind": "profile",
                    "requires": ["gate"],
                    "data_dir": "data/ultrafineweb_3b",
                    "env": {"MAX_STEPS": "5"},
                },
                {
                    "name": "p3",
                    "kind": "profile",
                    "skip_cooldown": True,
                    "data_dir": "data/custom_3b",
                    "env": {"MAX_STEPS": "5"},
                },
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gpu = FakeGpu([30.0, 30.0, 80.0, 80.0, 80.0])
            code, record = run_suite.run_suite(
                p,
                root / "s1",
                root / "smoke_ref",
                read_gpu=gpu,
                run_step=fake_step,
                sleep=lambda _: None,
            )
            self.assertEqual(code, run_suite.STEP_FAILED_EXIT)
            self.assertEqual(
                [s["status"] for s in record["steps"]],
                ["succeeded", "failed", "skipped", "succeeded"],
            )
            self.assertEqual(record["steps"][1]["cooldown_reason"], "skipped")
            self.assertEqual(record["steps"][3]["cooldown_reason"], "skipped")
            self.assertEqual(
                seen_data_dirs,
                [
                    ("p1", str(root / "smoke_ref")),
                    ("gate", str(root / "smoke_ref")),
                    ("p3", "data/custom_3b"),
                ],
            )


if __name__ == "__main__":
    unittest.main()
