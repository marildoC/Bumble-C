"""CPU checks for the Modal settings, image pins and upload filter."""

import importlib.util
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import modal_config as config


class EnvParsingTests(unittest.TestCase):
    def test_parses_comments_export_and_quotes(self):
        text = (
            '# comment\n\nA=1\nexport B = two words \nC="quoted # value"\n'
            "D='x'\nE=\nF=a=b\n"
        )
        self.assertEqual(
            config.parse_env_text(text),
            {
                "A": "1",
                "B": "two words",
                "C": "quoted # value",
                "D": "x",
                "E": "",
                "F": "a=b",
            },
        )

    def test_rejects_malformed_lines(self):
        for line in ("NOVALUE", "1BAD=x", "BAD KEY=x"):
            with self.assertRaises(ValueError):
                config.parse_env_text(line)

    # The Modal image excludes every .env* file (no secrets in containers), so
    # this check only runs in a local checkout.
    @unittest.skipUnless((ROOT / ".env.example").is_file(), ".env.example not present")
    def test_example_file_parses_and_has_only_known_keys(self):
        values = config.parse_env_text((ROOT / ".env.example").read_text())
        self.assertEqual(set(values) - set(config.KNOWN_KEYS), set())
        for key in config.SECRET_KEYS:
            self.assertEqual(values[key], "", "the example must not hold credentials")


class SettingsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.env_file = Path(directory.name) / ".env"

    def test_precedence_environ_over_file_over_container_over_defaults(self):
        self.env_file.write_text("MODAL_GPU=L4\nMAX_STEPS=10\nUNRELATED=1\n")
        container = json.dumps({"MODAL_GPU": "T4", "MODAL_DATA_DIR": "smoke_ref"})
        environ = {"MAX_STEPS": "99", "HOME": "/x", config.SETTINGS_ENV: container}
        settings = config.load_settings(self.env_file, environ)
        self.assertEqual(settings["MODAL_GPU"], "L4")
        self.assertEqual(settings["MAX_STEPS"], "99")
        self.assertEqual(settings["MODAL_DATA_DIR"], "smoke_ref")
        self.assertEqual(settings["MODAL_APP_NAME"], config.DEFAULTS["MODAL_APP_NAME"])
        self.assertNotIn("UNRELATED", settings)
        self.assertNotIn("HOME", settings)

    def test_missing_file_gives_defaults(self):
        self.assertEqual(config.load_settings(self.env_file, {}), config.DEFAULTS)

    def test_credentials_never_leave_the_local_client(self):
        self.env_file.write_text("MODAL_TOKEN_ID=ak-1\nMODAL_TOKEN_SECRET=as-2\n")
        settings = config.load_settings(self.env_file, {"PROFILE_MODE": "trace"})
        self.assertEqual(settings["MODAL_TOKEN_SECRET"], "as-2")
        for forwarded in (
            config.public_settings(settings),
            config.container_settings(settings),
            config.profile_environment(settings),
        ):
            self.assertNotIn("as-2", json.dumps(forwarded))
            self.assertNotIn("ak-1", json.dumps(forwarded))

    def test_profile_environment_keeps_non_empty_profile_keys(self):
        settings = {"PROFILE_MODE": "trace", "EXTRA_ARGS": "", "MODAL_GPU": "A10"}
        self.assertEqual(
            config.profile_environment(settings), {"PROFILE_MODE": "trace"}
        )

    def test_run_names_are_single_safe_components(self):
        self.assertEqual(config.validate_run_name("a10_sync-p1.0"), "a10_sync-p1.0")
        for bad in ("", "../x", "a/b", ".hidden", "a b"):
            with self.assertRaises(ValueError):
                config.validate_run_name(bad)


class UploadFilterTests(unittest.TestCase):
    def test_secrets_outputs_and_checkpoints_are_not_uploaded(self):
        for path in (
            ".env",
            ".env.example",
            ".git/config",
            ".venv/bin/python",
            "runs/x/profile.jsonl",
            "data/ultrafineweb_3b/stage1_l2.bin",
            "baselines/3b/final_l3_mix.pt",
            "scripts/__pycache__/x.pyc",
            "presentation/MiniPLE_Challenge.pptx",
        ):
            self.assertTrue(config.is_ignored(Path(path)), path)

    def test_code_and_frozen_references_are_uploaded(self):
        for path in (
            "train.py",
            "scripts/profile.sh",
            "baselines/validation/val_l2.bin",
            "baselines/validation/tokenizer.json",
            "baselines/3b/data.sha256",
            "tests/test_profiling.py",
        ):
            self.assertFalse(config.is_ignored(Path(path)), path)


class SourceUploadFilterTests(unittest.TestCase):
    def setUp(self):
        self.ignore = config.make_upload_filter(
            {
                "train.py",
                "scripts/profile.sh",
                "baselines/validation/val_l2.bin",
                ".env",
            }
        )

    def test_only_source_files_and_their_directories_are_uploaded(self):
        for kept in (
            "train.py",
            "scripts",
            "scripts/profile.sh",
            "baselines",
            "baselines/validation",
            "baselines/validation/val_l2.bin",
        ):
            self.assertFalse(self.ignore(Path(kept)), kept)

    def test_scratch_files_and_secrets_are_skipped(self):
        # prepare_modal.log grew during the upload and broke the image build.
        for skipped in (
            "prepare_modal.log",
            "notes.txt",
            "tests",
            "baselines/50b",
            ".env",
        ):
            self.assertTrue(self.ignore(Path(skipped)), skipped)

    def test_without_git_falls_back_to_the_static_filter(self):
        self.assertIs(config.make_upload_filter(None), config.is_ignored)


class PinTests(unittest.TestCase):
    def test_image_pins_match_install_script(self):
        script = (ROOT / "scripts" / "install.sh").read_text()
        torch = re.search(r"torch==(\S+) --index-url (\S+)", script)
        self.assertEqual(torch.groups(), (config.TORCH_VERSION, config.TORCH_INDEX_URL))
        extras = re.search(r"-r requirements\.txt (.+)$", script, re.MULTILINE)
        self.assertEqual(tuple(extras.group(1).split()), config.BUILD_PACKAGES)
        self.assertIn(f"liger-kernel=={config.LIGER_VERSION}", script)
        self.assertIn(config.FLASH_ATTN_WHEEL, script)
        self.assertIn(f"python{config.PYTHON_VERSION}", script)

    def test_image_requirements_match_requirements_file(self):
        lines = (ROOT / "requirements.txt").read_text().splitlines()
        pins = tuple(line for line in lines if line and not line.startswith("#"))
        self.assertEqual(pins, config.REQUIREMENTS)


@unittest.skipUnless(importlib.util.find_spec("modal"), "modal client not installed")
class ModalAppDefinitionTests(unittest.TestCase):
    def test_app_defines_the_functions_without_network(self):
        import modal_profile

        for name in (
            "check_environment",
            "make_smoke",
            "prepare_corpus",
            "profile_remote",
            "suite_remote",
            "run_suite_on_modal",
        ):
            self.assertTrue(hasattr(modal_profile, name), name)
        self.assertEqual(
            modal_profile.GPU_OPTIONS["gpu"], modal_profile.SETTINGS["MODAL_GPU"]
        )

    def test_suite_runs_detached_and_a_lost_client_is_reported(self):
        import contextlib
        from unittest import mock

        import modal
        import modal_profile

        plan = {
            "suite": "s_lost",
            "data_dir": "smoke_ref",
            "timeout_minutes": 5,
            "modal": {"gpu": "A10G"},
        }
        remote = mock.Mock()
        remote.remote.side_effect = modal.exception.AuthError("Jwt is expired")
        runs = []

        @contextlib.contextmanager
        def fake_run(**kwargs):
            runs.append(kwargs)
            yield

        source = {"commit": "abc", "dirty": False, "untracked": []}
        with (
            mock.patch.object(modal_profile.run_suite, "load_plan", return_value=plan),
            mock.patch.object(modal_profile.run_suite, "dry_run", return_value=[]),
            mock.patch.object(
                modal_profile, "local_source_record", return_value=(source, "")
            ),
            mock.patch.object(modal_profile.suite_remote, "with_options") as options,
            mock.patch.object(modal_profile.app, "run", fake_run),
            mock.patch.object(modal_profile, "download") as download,
            mock.patch("modal.enable_output", contextlib.nullcontext),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            options.return_value = remote
            with self.assertRaises(SystemExit) as raised:
                modal_profile.run_suite_on_modal(Path("plan.json"))
        self.assertEqual(raised.exception.code, modal_profile.CLIENT_LOST_EXIT)
        self.assertNotEqual(modal_profile.CLIENT_LOST_EXIT, 3)  # no relaunch
        self.assertEqual(runs, [{"detach": True}])
        download.assert_not_called()
        self.assertIn("download --name s_lost", out.getvalue())

    def test_launched_revision_reaches_the_container_environment(self):
        import modal_profile

        record = {"source": {"commit": "abc123", "dirty": True}}
        self.assertEqual(
            modal_profile.source_revision_env(record),
            {"MINIPLE_SOURCE_COMMIT": "abc123", "MINIPLE_SOURCE_DIRTY": "1"},
        )
        self.assertEqual(modal_profile.source_revision_env({}), {})


if __name__ == "__main__":
    unittest.main()
