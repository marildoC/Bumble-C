"""CPU checks for scripts/vast_3090.py (settings, queries, client, lifecycle)."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import capture_env_snapshot
import prepare_and_verify_3b
import vast_3090


class FakeResponse:
    def __init__(self, payload: dict):
        self.raw = json.dumps(payload).encode("utf-8")

    def read(self):
        return self.raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class SettingsTests(unittest.TestCase):
    def test_precedence_and_secret_stripping(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("VAST_API_KEY=secret-from-file\nVAST_DISK_GB=60\n")
            settings = vast_3090.load_vast_settings(
                env_file, {"VAST_MAX_PRICE_USD_HR": "0.35"}
            )
            self.assertEqual(settings["VAST_API_KEY"], "secret-from-file")
            self.assertEqual(settings["VAST_DISK_GB"], "60")
            self.assertEqual(settings["VAST_MAX_PRICE_USD_HR"], "0.35")
            pub = vast_3090.public_vast_settings(settings)
            self.assertNotIn("VAST_API_KEY", pub)
            self.assertNotIn("secret-from-file", json.dumps(pub))

    def test_offer_search_query_filters_single_rtx_3090(self):
        query = vast_3090.offer_search_query(vast_3090.VAST_DEFAULTS)
        self.assertEqual(query["gpu_name"], {"eq": "RTX 3090"})
        self.assertEqual(query["num_gpus"], {"eq": 1})
        self.assertEqual(query["verified"], {"eq": True})
        self.assertEqual(query["dph_total"], {"lte": 0.45})
        self.assertEqual(query["cuda_max_good"], {"gte": 12.8})

    def test_remote_script_contains_no_secrets_and_runs_suite(self):
        script = vast_3090.build_remote_script(
            "experiments/suites/rtx3090_cal01.json",
            commit="abc123",
            dirty=False,
        )
        self.assertNotIn("VAST_API_KEY", script)
        self.assertIn("make_smoke_data.py", script)
        self.assertIn("scripts/run_suite.py", script)
        self.assertIn("suite.exit", script)

    def test_remote_script_installs_venv_and_repairs_partial_env(self):
        script = vast_3090.build_remote_script(
            "experiments/suites/rtx3090_cal01.json",
            commit="abc123",
            dirty=False,
        )
        self.assertIn("import ensurepip, venv", script)
        self.assertIn("Python.h", script)
        self.assertIn("python3.12-venv", script)
        self.assertIn("python3.12-dev", script)
        self.assertIn("g++", script)
        self.assertIn("rm -rf .venv", script)
        install = script.index("apt-get install")
        self.assertLess(install, script.index("bash scripts/install.sh"))


class ClientAndLifecycleTests(unittest.TestCase):
    def test_client_http_methods_and_auth_header(self):
        calls = []

        def fake_opener(req, timeout=30):
            calls.append(
                (req.get_method(), req.full_url, req.headers.get("Authorization"))
            )
            if req.full_url.endswith("/bundles/"):
                return FakeResponse({"offers": [{"id": 42, "dph_total": 0.30}]})
            if req.full_url.endswith("/asks/42/"):
                return FakeResponse({"new_contract": 999})
            if req.full_url.endswith("/api/v1/instances/"):
                return FakeResponse(
                    {
                        "instances": [
                            {
                                "id": 999,
                                "ssh_host": "ssh1.vast.ai",
                                "ssh_port": 12345,
                                "actual_status": "running",
                            }
                        ]
                    }
                )
            return FakeResponse({})

        client = vast_3090.VastClient("key-xyz", opener=fake_opener)
        offers = client.search_offers({"num_gpus": {"eq": 1}})
        self.assertEqual(offers[0]["id"], 42)
        cid = client.create_instance(42, image="img", disk_gb=40, label="lbl")
        self.assertEqual(cid, 999)
        inst = client.get_instance(999)
        self.assertEqual(inst["ssh_host"], "ssh1.vast.ai")
        self.assertEqual(inst["ssh_port"], 12345)
        client.destroy_instance(999)
        self.assertEqual(
            calls,
            [
                ("POST", "https://console.vast.ai/api/v0/bundles/", "Bearer key-xyz"),
                ("PUT", "https://console.vast.ai/api/v0/asks/42/", "Bearer key-xyz"),
                ("GET", "https://console.vast.ai/api/v1/instances/", "Bearer key-xyz"),
                (
                    "DELETE",
                    "https://console.vast.ai/api/v0/instances/999/",
                    "Bearer key-xyz",
                ),
            ],
        )

    def test_dry_run_validates_cal01_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = vast_3090.run_suite_on_vast(
                vast_3090.DEFAULT_PLAN,
                settings=vast_3090.VAST_DEFAULTS,
                dry_run=True,
                runs_dir=Path(tmp),
            )
            self.assertEqual(code, 0)

    def test_instance_is_always_destroyed_on_failure_unless_kept(self):
        class FakeClient:
            def __init__(self):
                self.destroyed = []

            def search_offers(self, query):
                return [{"id": 77, "dph_total": 0.29}]

            def create_instance(self, offer_id, **kwargs):
                return 888

            def destroy_instance(self, instance_id):
                self.destroyed.append(instance_id)
                return {}

        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            client = FakeClient()

            def failing_runner(*args):
                raise RuntimeError("boom")

            with patch.object(
                vast_3090,
                "export_clean_archive",
                return_value=("deadbeef", False),
            ):
                with self.assertRaises(RuntimeError):
                    vast_3090.run_suite_on_vast(
                        vast_3090.DEFAULT_PLAN,
                        settings={
                            **vast_3090.VAST_DEFAULTS,
                            "VAST_API_KEY": "secret",
                        },
                        allow_dirty=True,
                        client=client,
                        runs_dir=runs_dir,
                        remote_runner=failing_runner,
                    )
                self.assertEqual(client.destroyed, [888])

                client2 = FakeClient()
                code = vast_3090.run_suite_on_vast(
                    vast_3090.DEFAULT_PLAN,
                    settings={
                        **vast_3090.VAST_DEFAULTS,
                        "VAST_API_KEY": "secret",
                    },
                    keep_instance=True,
                    allow_dirty=True,
                    client=client2,
                    runs_dir=runs_dir,
                    remote_runner=lambda *a: 0,
                )
            self.assertEqual(code, 0)
            self.assertEqual(client2.destroyed, [])
            meta = json.loads(
                (runs_dir / "rtx3090_cal01" / "vast_suite.json").read_text()
            )
            self.assertNotIn("secret", json.dumps(meta))

    def test_poll_remote_suite_survives_ssh_drop_and_returns_exit_code(self):
        responses = [
            subprocess.CompletedProcess([], 255, stdout="", stderr="Connection reset"),
            subprocess.CompletedProcess(
                [], 0, stdout="SIZE:6\nSTATUS:RUNNING\nline1\n", stderr=""
            ),
            subprocess.CompletedProcess(
                [], 0, stdout="SIZE:12\nSTATUS:EXIT:0\nline2\n", stderr=""
            ),
        ]
        idx = 0

        def fake_run(*args, **kwargs):
            nonlocal idx
            resp = responses[idx]
            idx += 1
            return resp

        t = 0.0

        def fake_monotonic():
            return t

        def fake_sleep(dt):
            nonlocal t
            t += dt

        code = vast_3090.poll_remote_suite(
            "ssh.example",
            22,
            "~/.ssh/id_ed25519",
            timeout_s=300.0,
            poll_s=5.0,
            run_cmd=fake_run,
            sleep=fake_sleep,
            monotonic=fake_monotonic,
        )
        self.assertEqual(code, 0)
        self.assertEqual(idx, 3)

    def test_poll_remote_suite_returns_124_on_timeout(self):
        t = 0.0

        def fake_run(*args, **kwargs):
            return subprocess.CompletedProcess(
                [], 0, stdout="SIZE:0\nSTATUS:RUNNING\n", stderr=""
            )

        def fake_monotonic():
            return t

        def fake_sleep(dt):
            nonlocal t
            t += dt

        code = vast_3090.poll_remote_suite(
            "ssh.example",
            22,
            "~/.ssh/id_ed25519",
            timeout_s=10.0,
            poll_s=5.0,
            run_cmd=fake_run,
            sleep=fake_sleep,
            monotonic=fake_monotonic,
        )
        self.assertEqual(code, 124)

    def test_destroy_retries_in_finally(self):
        class FlakyClient:
            def __init__(self):
                self.attempts = 0

            def search_offers(self, query):
                return [{"id": 77, "dph_total": 0.29}]

            def create_instance(self, offer_id, **kwargs):
                return 888

            def destroy_instance(self, instance_id):
                self.attempts += 1
                if self.attempts == 1:
                    raise RuntimeError("transient 502")
                return {}

        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            client = FlakyClient()
            with (
                patch.object(
                    vast_3090,
                    "export_clean_archive",
                    return_value=("deadbeef", False),
                ),
                patch.object(vast_3090.time, "sleep"),
            ):
                code = vast_3090.run_suite_on_vast(
                    vast_3090.DEFAULT_PLAN,
                    settings={**vast_3090.VAST_DEFAULTS, "VAST_API_KEY": "secret"},
                    allow_dirty=True,
                    client=client,
                    runs_dir=runs_dir,
                    remote_runner=lambda *a: 0,
                )
            self.assertEqual(code, 0)
            self.assertEqual(client.attempts, 2)

    def test_plan_disk_gb_floor_and_cli_override(self):
        class CaptureClient:
            def __init__(self):
                self.queries = []
                self.created_disks = []

            def search_offers(self, query):
                self.queries.append(query)
                return [{"id": 77, "dph_total": 0.29}]

            def create_instance(self, offer_id, **kwargs):
                self.created_disks.append(kwargs["disk_gb"])
                return 888

            def destroy_instance(self, instance_id):
                return {}

        with tempfile.TemporaryDirectory() as tmp:
            plan_path = Path(tmp) / "p.json"
            plan_path.write_text(
                json.dumps(
                    {
                        "suite": "s_disk",
                        "gpu": {
                            "name": "NVIDIA GeForce RTX 3090",
                            "power_limit_w": 350,
                        },
                        "baseline_wait_s": 0,
                        "cooldown": {"tolerance_c": 1, "max_wait_s": 10, "poll_s": 5},
                        "disk_gb": 80,
                        "steps": [{"name": "u", "kind": "unittest", "args": ["-h"]}],
                    }
                )
            )
            client = CaptureClient()
            with patch.object(
                vast_3090,
                "export_clean_archive",
                return_value=("deadbeef", False),
            ):
                code1 = vast_3090.run_suite_on_vast(
                    plan_path,
                    settings={**vast_3090.VAST_DEFAULTS, "VAST_API_KEY": "secret"},
                    allow_dirty=True,
                    client=client,
                    repo_root=Path(tmp),
                    runs_dir=Path(tmp) / "runs1",
                    remote_runner=lambda *a: 0,
                )
                code2 = vast_3090.run_suite_on_vast(
                    plan_path,
                    settings={**vast_3090.VAST_DEFAULTS, "VAST_API_KEY": "secret"},
                    disk_gb=120,
                    allow_dirty=True,
                    client=client,
                    repo_root=Path(tmp),
                    runs_dir=Path(tmp) / "runs2",
                    remote_runner=lambda *a: 0,
                )
            self.assertEqual((code1, code2), (0, 0))
            self.assertEqual(client.queries[0]["disk_space"], {"gte": 80})
            self.assertEqual(client.queries[1]["disk_space"], {"gte": 120})
            self.assertEqual(client.created_disks, [80, 120])

    def test_download_suite_outputs_tar_excludes(self):
        seen_cmds = []

        class FakeProc:
            def __init__(self):
                self.stdout = type("S", (), {"close": lambda self: None})()

            def wait(self):
                return 0

        def fake_popen(cmd, **kwargs):
            seen_cmds.append(cmd)
            return FakeProc()

        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp)
            with (
                patch.object(
                    vast_3090.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess([], 0),
                ),
                patch.object(vast_3090.subprocess, "Popen", side_effect=fake_popen),
            ):
                vast_3090.download_suite_outputs(
                    "ssh.example", 22, "~/.ssh/id_ed25519", "s1", runs_dir
                )
                vast_3090.download_suite_outputs(
                    "ssh.example",
                    22,
                    "~/.ssh/id_ed25519",
                    "r1",
                    runs_dir,
                    include_target_ckpt=True,
                )
        self.assertIn("--exclude='*.pt'", seen_cmds[0][-1])
        self.assertNotIn("--exclude='*.pt'", seen_cmds[1][-1])
        self.assertNotIn("--exclude='final_l3_mix.pt'", seen_cmds[1][-1])
        self.assertIn("--exclude='latest.pt'", seen_cmds[1][-1])
        self.assertIn("--exclude='compiler_cache'", seen_cmds[1][-1])


class Run3BAndSnapshotTests(unittest.TestCase):
    def test_capture_env_snapshot_parses_gpu_strips_secrets_and_writes_json(self):
        line = (
            "NVIDIA GeForce RTX 3090, GPU-1234, 570.124, 350.00 W, "
            "350.00 W, 2100 MHz, 9751 MHz, 28, 24576 MiB"
        )
        parsed = capture_env_snapshot.parse_gpu_snapshot(line)
        self.assertEqual(parsed["name"], "NVIDIA GeForce RTX 3090")
        self.assertEqual(parsed["uuid"], "GPU-1234")
        self.assertEqual(parsed["driver_version"], "570.124")

        selected = capture_env_snapshot.collect_selected_env(
            {
                "VAST_API_KEY": "super-secret",
                "DTYPE": "fp16",
                "FP16_ACCUM": "1",
                "MUON_LR": "1.6e-3",
                "ADAMW_LR": "1.2e-3",
                "TORCHINDUCTOR_COMPILE_THREADS": "8",
            }
        )
        self.assertNotIn("VAST_API_KEY", selected)
        self.assertEqual(selected["FP16_ACCUM"], "1")
        self.assertEqual(selected["MUON_LR"], "1.6e-3")
        self.assertEqual(selected["ADAMW_LR"], "1.2e-3")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "snap"
            with (
                patch.object(capture_env_snapshot.shutil, "which", return_value=None),
                patch.object(
                    capture_env_snapshot.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        [], 0, stdout="", stderr=""
                    ),
                ),
            ):
                code = capture_env_snapshot.main(
                    ["--out-dir", str(out_dir), "--arm", "candidate"]
                )
            self.assertEqual(code, 0)
            data = json.loads((out_dir / "environment.json").read_text())
            self.assertEqual(data["arm"], "candidate")
            self.assertIn("python", data["packages"])
            self.assertIn("cpu_count", data["host"])

    def test_3b_arms_validate_and_remote_script_has_expected_commands(self):
        for arm in ("candidate", "reference"):
            for stop_flag in (True, False):
                env = vast_3090.arm_env(arm, stop_on_target=stop_flag)
                argv = vast_3090.validate_3b_arm_flags(env)
                self.assertIn("--target-val-loss", argv)
                if stop_flag:
                    self.assertIn("--stop-on-target", argv)
                else:
                    self.assertNotIn("--stop-on-target", argv)

        cand_script = vast_3090.build_remote_3b_script(
            "rtx3090_a11_3b",
            arm="candidate",
            env=vast_3090.arm_env("candidate"),
            commit="deadbeef",
            dirty=False,
        )
        self.assertIn("prepare_and_verify_3b.py", cand_script)
        self.assertIn("capture_env_snapshot.py", cand_script)
        self.assertIn("bash scripts/train.sh", cand_script)
        self.assertIn("scripts/evaluate_loss.py", cand_script)
        self.assertIn("--dtype bf16", cand_script)
        self.assertIn("loss_plots.py", cand_script)
        self.assertIn("scripts/make_track_c_report.py", cand_script)
        self.assertLess(
            cand_script.index("bash scripts/train.sh"),
            cand_script.index("scripts/evaluate_loss.py"),
        )
        self.assertIn("export FP16_ACCUM=1", cand_script)
        self.assertIn("export MUON_LR=1.6e-3", cand_script)
        self.assertIn("export ADAMW_LR=1.2e-3", cand_script)
        self.assertIn("TORCHINDUCTOR_CACHE_DIR=", cand_script)
        self.assertNotIn("VAST_API_KEY", cand_script)

        ref_script = vast_3090.build_remote_3b_script(
            "rtx3090_ref_3b",
            arm="reference",
            env=vast_3090.arm_env("reference"),
            commit="deadbeef",
            dirty=False,
        )
        self.assertNotIn("FP16_ACCUM", ref_script)
        self.assertNotIn("MUON_LR", ref_script)
        self.assertNotIn("ADAMW_LR", ref_script)
        self.assertIn("bash scripts/train.sh", ref_script)

    def test_run_3b_dry_run_existing_guard_and_mocked_lifecycle(self):
        class CaptureClient:
            def __init__(self):
                self.queries = []
                self.created_disks = []
                self.destroyed = []

            def search_offers(self, query):
                self.queries.append(query)
                return [{"id": 99, "dph_total": 0.28}]

            def create_instance(self, offer_id, **kwargs):
                self.created_disks.append(kwargs["disk_gb"])
                return 777

            def destroy_instance(self, instance_id):
                self.destroyed.append(instance_id)
                return {}

        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            dry_code = vast_3090.run_3b_on_vast(
                "rtx3090_a11_3b",
                arm="candidate",
                settings={**vast_3090.VAST_DEFAULTS, "VAST_API_KEY": "secret"},
                dry_run=True,
                runs_dir=runs_dir,
            )
            self.assertEqual(dry_code, 0)

            client = CaptureClient()
            with patch.object(
                vast_3090, "export_clean_archive", return_value=("deadbeef", False)
            ):
                code = vast_3090.run_3b_on_vast(
                    "rtx3090_a11_3b",
                    arm="candidate",
                    settings={**vast_3090.VAST_DEFAULTS, "VAST_API_KEY": "secret"},
                    allow_dirty=True,
                    client=client,
                    runs_dir=runs_dir,
                    remote_runner=lambda *a: 0,
                )
            self.assertEqual(code, 0)
            self.assertEqual(client.queries[0]["disk_space"], {"gte": 90})
            self.assertEqual(client.created_disks, [90])
            self.assertEqual(client.destroyed, [777])
            meta = json.loads(
                (runs_dir / "rtx3090_a11_3b" / "vast_3b.json").read_text()
            )
            self.assertEqual(meta["arm"], "candidate")
            self.assertEqual(meta["instance_id"], 777)

            # Re-running the same run_name must be rejected before renting a GPU.
            dup_code = vast_3090.run_3b_on_vast(
                "rtx3090_a11_3b",
                arm="candidate",
                settings={**vast_3090.VAST_DEFAULTS, "VAST_API_KEY": "secret"},
                dry_run=True,
                runs_dir=runs_dir,
            )
            self.assertEqual(dup_code, 1)

    def test_prepare_and_verify_3b_records_timing_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            data_dir.mkdir()
            (data_dir / "metadata.json").write_text("{}\n")
            sample = data_dir / "stage1_l2.bin"
            sample.write_bytes(b"abc")
            digest = prepare_and_verify_3b.sha256_file(sample)
            sha_file = Path(tmp) / "data.sha256"
            sha_file.write_text(f"{digest}  stage1_l2.bin\n")
            out_path = Path(tmp) / "data_verify.json"
            with patch.object(
                prepare_and_verify_3b.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0),
            ):
                rc = prepare_and_verify_3b.main(
                    [
                        "--data-dir",
                        str(data_dir),
                        "--sha256-file",
                        str(sha_file),
                        "--out",
                        str(out_path),
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(out_path.read_text())
            self.assertFalse(payload["prepared_fresh"])
            for key in ("prepare_seconds", "verify_seconds", "total_seconds"):
                self.assertIn(key, payload)
                self.assertGreaterEqual(payload[key], 0.0)


if __name__ == "__main__":
    unittest.main()
