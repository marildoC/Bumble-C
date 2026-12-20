"""CPU checks for the Track C profiling module, launcher and smoke data."""

import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import make_smoke_data
import numpy as np
import torch

import profiling
import train


def step_record(step, wall, **regions):
    return {"step": step, "wall_s": wall, "regions": regions}


class SummarizeTests(unittest.TestCase):
    def test_skipped_steps_are_excluded_from_steady_statistics(self):
        records = [
            step_record(1, 10.0, update=9.0),
            step_record(2, 2.0, update=1.5, eval=0.4),
            step_record(3, 2.0, update=1.5),
        ]
        summary = profiling.summarize(records, skip_steps=1)
        self.assertEqual(summary["skipped_steps"], [1])
        self.assertEqual(summary["skipped_wall_s"], 10.0)
        self.assertEqual(summary["steady_wall_s"], 4.0)
        update = summary["regions"]["update"]
        self.assertEqual(update["count_all"], 3)
        self.assertEqual(update["total_all_s"], 12.0)
        self.assertEqual(update["steady_count"], 2)
        self.assertAlmostEqual(update["steady_share"], 0.75)
        eval_stats = summary["regions"]["eval"]
        self.assertEqual(eval_stats["steady_count"], 1)
        self.assertAlmostEqual(eval_stats["steady_mean_s"], 0.4)
        self.assertAlmostEqual(eval_stats["steady_share"], 0.1)

    def test_region_only_in_skipped_steps_has_no_steady_stats(self):
        summary = profiling.summarize([step_record(1, 1.0, compile=1.0)], skip_steps=1)
        self.assertIsNone(summary["regions"]["compile"]["steady_mean_s"])
        self.assertIsNone(summary["steady_mean_step_s"])
        self.assertIn("compile", profiling.format_summary(summary))

    def test_negative_skip_is_rejected(self):
        with self.assertRaises(ValueError):
            profiling.summarize([], skip_steps=-1)


class ProfilerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)

    def read_records(self):
        lines = (self.out / "profile.jsonl").read_text().splitlines()
        return [json.loads(line) for line in lines]

    def test_off_mode_is_a_no_op_and_writes_nothing(self):
        prof = profiling.Profiler("off", self.out, "cpu")
        prof.start("a")
        prof.start("a")  # no bookkeeping at all when disabled
        prof.stop("never-started")
        with prof.region("b"):
            pass
        prof.setup_end()
        prof.end_step(1)
        self.assertIsNone(prof.close())
        self.assertEqual(list(self.out.iterdir()), [])

    def test_sync_mode_accumulates_nested_and_repeated_regions(self):
        prof = profiling.Profiler("sync", self.out, "cpu", skip_steps=0)
        with prof.region("P0/setup"):
            time.sleep(0.01)
        prof.record("P0/external", 0.5)
        prof.setup_end(note="x")
        prof.start("outer")
        for _ in range(2):
            with prof.region("inner"):
                time.sleep(0.01)
        prof.stop("outer")
        prof.end_step(1)
        with prof.region("P5/final"):
            pass
        summary = prof.close()
        setup, step, final = self.read_records()
        self.assertEqual(setup["event"], "setup")
        self.assertEqual(setup["note"], "x")
        self.assertGreaterEqual(setup["regions"]["P0/setup"], 0.01)
        self.assertEqual(setup["regions"]["P0/external"], 0.5)
        self.assertIn("packages", setup["environment"])
        self.assertGreaterEqual(step["regions"]["inner"], 0.02)
        self.assertGreaterEqual(step["regions"]["outer"], step["regions"]["inner"])
        self.assertGreaterEqual(step["wall_s"], step["regions"]["outer"])
        self.assertEqual(final["event"], "final")
        self.assertIn("P5/final", summary["final_regions"])
        written = json.loads((self.out / "profile_summary.json").read_text())
        self.assertEqual(written["regions"]["inner"]["steady_count"], 1)

    def test_unbalanced_regions_are_errors(self):
        prof = profiling.Profiler("sync", self.out, "cpu")
        with self.assertRaises(RuntimeError):
            prof.stop("missing")
        prof.start("a")
        with self.assertRaises(RuntimeError):
            prof.start("a")
        with self.assertRaises(RuntimeError):
            prof.end_step(1)

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            profiling.Profiler("bogus", self.out)
        with self.assertRaises(ValueError):
            profiling.Profiler("sync", None)
        with self.assertRaises(ValueError):
            profiling.Profiler("trace", self.out, trace_start=0)

    def test_trace_mode_captures_only_the_requested_window(self):
        prof = profiling.Profiler(
            "trace", self.out, "cpu", trace_start=1, trace_steps=2
        )
        prof.setup_end()
        for step in range(1, 5):
            with prof.region("P1/update"):
                torch.ones(8, 8) @ torch.ones(8, 8)
            prof.end_step(step)
        prof.close()
        trace = self.out / "trace_steps_2-3.json"
        self.assertTrue(trace.exists())
        events = json.loads(trace.read_text())["traceEvents"]
        updates = [e for e in events if e.get("name") == "P1/update"]
        self.assertEqual(len(updates), 2)
        self.assertIn("aten::mm", (self.out / "trace_summary.txt").read_text())

    def test_process_age_is_available_on_linux(self):
        age = profiling.process_age_seconds()
        if sys.platform.startswith("linux"):
            self.assertIsNotNone(age)
            self.assertGreaterEqual(age, 0.0)
        self.assertLessEqual(profiling.launch_monotonic(), time.monotonic())


class RevisionTests(unittest.TestCase):
    def test_revision_is_the_checkout_head_or_the_launched_commit(self):
        try:
            head = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            # No checkout (a Modal container): the launcher's commit must be used.
            launched = os.environ.get("MINIPLE_SOURCE_COMMIT")
            if not launched:
                self.skipTest("no git checkout and no launcher revision")
            self.assertEqual(profiling.git_revision(ROOT)["commit"], launched)
            return
        self.assertEqual(profiling.git_revision(ROOT)["commit"], head)

    def test_without_a_checkout_the_launcher_revision_is_used(self):
        # Modal containers hold the source without .git (profile.jsonl had "git": {}).
        env = {"MINIPLE_SOURCE_COMMIT": "abc123", "MINIPLE_SOURCE_DIRTY": "0"}
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict("os.environ", env):
                revision = profiling.git_revision(Path(directory))
            with patch.dict("os.environ", {"MINIPLE_SOURCE_COMMIT": ""}):
                self.assertEqual(profiling.git_revision(Path(directory)), {})
        self.assertEqual(
            revision, {"commit": "abc123", "dirty": False, "source": "launcher"}
        )


def train_command_flags(script: Path) -> dict[str, str | None]:
    """Flags of the training train.py call in a launcher, with defaults resolved."""
    text = script.read_text()
    defaults = dict(re.findall(r'^(\w+)="\$\{\w+:-([^}]*)\}"', text, re.MULTILINE))
    calls = [
        c
        for c in re.findall(r"train\.py (.*?)2>&1", text, re.DOTALL)
        if "--out-dir" in c
    ]
    tokens = shlex.split(calls[0].replace("\\\n", " "))
    flags, index = {}, 0
    while index < len(tokens):
        flag = tokens[index]
        value = None
        if index + 1 < len(tokens) and not tokens[index + 1].startswith("--"):
            value = tokens[index + 1]
            match = re.fullmatch(r"\$\{?(\w+)\}?", value)
            if match:
                value = defaults.get(match.group(1), value)
            index += 1
        flags[flag] = value
        index += 1
    return flags


def track_c_block(script: Path) -> str:
    """The opt-in Track C option block of a launcher (between its markers)."""
    text = script.read_text()
    start = text.index("# Track C options (")
    end = text.index("# End of Track C options.")
    return text[start:end]


def train_parser_actions():
    """argparse actions of train.parse_args, captured without parsing argv."""
    captured = {}
    original = train.argparse.ArgumentParser.parse_args

    def capture(parser, *args, **kwargs):
        captured["actions"] = parser._actions
        return original(parser, ["--data-dir", "x"])

    with patch.object(train.argparse.ArgumentParser, "parse_args", capture):
        train.parse_args()
    return captured["actions"]


class LauncherTests(unittest.TestCase):
    def test_profile_launcher_uses_the_reference_flags(self):
        reference = train_command_flags(ROOT / "scripts" / "train.sh")
        profile = train_command_flags(ROOT / "scripts" / "profile.sh")
        # train.sh forwards only --resume; both append the opt-in Track C options
        self.assertEqual(reference.pop("${track_c_args[@]}"), "$@")
        self.assertIsNone(profile.pop("${track_c_args[@]}"))
        for path_flag in ("--data-dir", "--out-dir"):
            reference.pop(path_flag)
            profile.pop(path_flag)
        for flag, value in reference.items():
            self.assertIn(flag, profile)
            self.assertEqual(profile[flag], value, flag)
        added = set(profile) - set(reference)
        self.assertTrue(
            all(
                f.startswith(("--profile", "--max-steps", "--force-"))
                or f == "${extra_args[@]}"
                for f in added
            ),
            added,
        )

    def test_launchers_share_the_track_c_option_block(self):
        blocks = [track_c_block(ROOT / "scripts" / name)
                  for name in ("train.sh", "profile.sh")]
        self.assertEqual(blocks[0], blocks[1])
        cases = [
            ({}, []),
            ({"SPLIT_COMPILE": "1"}, ["--split-compile"]),
            ({"LIGER_CHUNK_MEM_CONST": "4"}, ["--liger-chunk-mem-const", "4"]),
            ({"SAMPLED_FP32_WEIGHT": "1"}, ["--sampled-fp32-weight"]),
            ({"MLP_BACKEND": "fused"}, ["--mlp-backend", "fused"]),
            ({"ROPE_IMPL": "pairswap"}, ["--rope-impl", "pairswap"]),
            ({"ATTN_SINK_ROWSUM": "flash"}, ["--attn-sink-rowsum", "flash"]),
            ({"MLP_BACKEND": "fused_prologue"}, ["--mlp-backend", "fused_prologue"]),
            ({"QKV_BACKEND": "fused"}, ["--qkv-backend", "fused"]),
            ({"NORM_BACKEND": "fused"}, ["--norm-backend", "fused"]),
            ({"MUON_BUCKETS": "merged"}, ["--muon-buckets", "merged"]),
            ({"TARGET_VAL_LOSS": "3.01"}, ["--target-val-loss", "3.01"]),
            ({"STOP_ON_TARGET": "1"}, ["--stop-on-target"]),
            ({"COMPILED_EVAL": "1"}, ["--compiled-eval"]),
            ({"DTYPE": "fp16"}, ["--dtype", "fp16"]),
            ({"FP16_ACCUM": "1"}, ["--fp16-accum"]),
            ({"MUON_LR": "1.6e-3"}, ["--muon-lr", "1.6e-3"]),
            ({"ADAMW_LR": "9e-4"}, ["--lr", "9e-4"]),
        ]
        script = blocks[0] + '\nprintf "%s\\n" "${track_c_args[@]}"\n'
        for env, expected in cases:
            with self.subTest(env=env):
                result = subprocess.run(
                    ["bash", "-euo", "pipefail", "-c", script],
                    env={"PATH": "/usr/bin:/bin", **env},
                    capture_output=True, text=True, check=True,
                )
                self.assertEqual([x for x in result.stdout.split("\n") if x], expected)

    def test_new_flags_keep_reference_defaults(self):
        with patch.object(sys, "argv", ["train.py", "--data-dir", "x"]):
            args = train.parse_args()
        self.assertEqual(args.profile, "off")
        self.assertEqual(args.max_steps, 0)
        self.assertEqual(args.force_candidates, -1)
        self.assertFalse(args.compile)
        self.assertFalse(args.split_compile)
        self.assertEqual(args.liger_chunk_mem_const, 1)
        self.assertFalse(args.sampled_fp32_weight)
        self.assertEqual(args.mlp_backend, "reference")
        self.assertEqual(args.rope_impl, "reference")
        self.assertEqual(args.attn_sink_rowsum, "recompute")
        self.assertEqual(args.qkv_backend, "reference")
        self.assertEqual(args.norm_backend, "reference")
        self.assertEqual(args.muon_buckets, "shape")
        self.assertIsNone(args.target_val_loss)
        self.assertFalse(args.stop_on_target)
        self.assertFalse(args.compiled_eval)
        self.assertFalse(args.fp16_accum)
        modes = next(a for a in train_parser_actions() if a.dest == "profile").choices
        self.assertEqual(tuple(modes), profiling.MODES)
        argv = ["train.py", "--data-dir", "x", "--compile", "--no-compile"]
        with patch.object(sys, "argv", argv):
            self.assertFalse(train.parse_args().compile)


class SmokeDataTests(unittest.TestCase):
    def test_schedule_satisfies_trainer_cycle_checks(self):
        for updates in (6, 7, 24, 61):
            for accum in (4, 8):
                s = make_smoke_data.smoke_schedule(updates, accum)
                self.assertEqual(s["stage1"] + s["decay"], updates)
                self.assertTrue(0 < s["mix_start"] <= s["stage1"])
                self.assertEqual((s["stage1"] - s["mix_start"]) * accum % 8, 0)
                self.assertEqual(s["decay"] * accum % 4, 0)
        with self.assertRaises(ValueError):
            make_smoke_data.smoke_schedule(24, 2)

    def test_smoke_directory_passes_the_real_data_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "smoke"
            args = make_smoke_data.write_smoke_data(out, 2, 4, 16, 6)
            meta = train.load_metadata(out)
            train.validate_prepared_data(out, meta)
            self.assertTrue(meta["synthetic_smoke_data"])
            tokens = np.fromfile(out / "stage1_l2.bin", dtype=np.uint16)
            self.assertLess(int(tokens.max()), make_smoke_data.VOCAB_SIZE)
            self.assertEqual((out / "smoke_args.txt").read_text().split(), args)

    def test_smoke_tokens_keep_the_sampled_softmax_sampled(self):
        # A reference-size microbatch must fit in the smallest candidate width.
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "smoke"
            make_smoke_data.write_smoke_data(out, 20, 4, 2048, 6)
            tokens = np.fromfile(out / "stage1_l2.bin", dtype=np.uint16)
            distinct = len(np.unique(tokens[: 20 * 2048]))
            self.assertLess(distinct, 10_240)


if __name__ == "__main__":
    unittest.main()
