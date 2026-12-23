"""Release selection and artifact checks with disposable, byte-sized checkpoints."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

from scripts import model_release, prepare_layout, reconstruct, verify


class ResourceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = model_release.REFERENCE / "manifests" / "models.json"
        self.entries = json.loads(path.read_text(encoding="utf-8"))

    def test_release_keys_match_published_checkpoints(self):
        expected = {"fast16": "04-Fast16",
                    "reference-accelerated": "03-Accelerated-MTP",
                    "reference-original": "02-Original-MTP",
                    "reference-baseline": "01-Baseline-MiniPLE"}
        models = model_release.index_models(self.entries)
        self.assertEqual(models.keys(), expected.keys())
        for key, folder in expected.items():
            path = model_release.ROOT / folder / "checkpoints" / "manifest.json"
            self.assertEqual(models[key], json.loads(path.read_text(encoding="utf-8")))

    def test_cli_selects_reference_accelerated_after_manifest_reordering(self):
        # Exercise the actual CLI with only the requested checkpoint present.
        scripts_dir = self.root / "scripts"
        manifests_dir = self.root / "reference" / "manifests"
        scripts_dir.mkdir(parents=True)
        manifests_dir.mkdir(parents=True)
        script = scripts_dir / "model_release.py"
        shutil.copyfile(model_release.__file__, script)
        entries = sorted(self.entries, key=lambda spec: spec["folder"])
        accelerated = next(spec for spec in entries if spec["folder"] == "03-Accelerated-MTP")
        checkpoint = self.root / accelerated["folder"] / "checkpoints" / accelerated["asset"]
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"a")
        accelerated.update(size=1, sha256=hashlib.sha256(b"a").hexdigest())
        (manifests_dir / "models.json").write_text(json.dumps(entries[::-1]))
        result = subprocess.run(
            [sys.executable, str(script), "verify", "reference-accelerated"], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(checkpoint.name, result.stdout)

    def test_missing_duplicate_and_unknown_folders_are_rejected(self):
        *rest, d = self.entries
        for entries in (rest, [*rest, rest[0]], [*rest, d, d], [*rest, dict(d, folder="unknown")]):
            with self.subTest(folders=[s["folder"] for s in entries]), self.assertRaises(ValueError):
                model_release.index_models(entries)

    def test_checkpoint_digest_catches_same_size_corruption(self):
        checkpoint = self.root / "model.pt"
        spec = {"size": 1, "sha256": hashlib.sha256(b"a").hexdigest()}
        checkpoint.write_bytes(b"a")
        model_release.verify(checkpoint, spec)
        checkpoint.write_bytes(b"b")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            model_release.verify(checkpoint, spec)

    def test_layout_install_preserves_existing_files(self):
        source = self.root / "source"
        target = self.root / "layout" / "copy"
        source.write_bytes(b"original")
        prepare_layout.install(source, target)
        prepare_layout.install(source, target)
        source.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Refusing to overwrite"):
            prepare_layout.install(source, target)
        self.assertEqual(target.read_bytes(), b"original")

    def test_patch_reconstruction_ignores_local_products_in_base(self):
        # Tests, installers and prepare_layout.py leave __pycache__/, .venv/ and staged files in src/.
        base = self.root / "base"
        (base / "src" / "__pycache__").mkdir(parents=True)
        (base / "configs").mkdir()
        (base / "src" / "train.py").write_text("a = 1\n")
        (base / "src" / "__pycache__" / "train.cpython-312.pyc").write_bytes(b"stale")
        (base / "src" / "distribution.json").write_text("{}")
        (base / "configs" / "source.json").write_text(json.dumps(
            {"published_files": {"train.py": hashlib.sha256(b"a = 1\n").hexdigest()}}))
        patch = self.root / "changes.patch"
        patch.write_text("--- a/train.py\n+++ b/train.py\n@@ -1 +1 @@\n-a = 1\n+a = 2\n")
        dest = self.root / "rebuilt"
        verify.apply_unified_patch(base / "src", patch, dest)
        verify.verify_tree(dest, {"train.py": hashlib.sha256(b"a = 2\n").hexdigest()}, dest)

    def test_reconstruct_rebuilds_an_exploratory_snapshot(self):
        run = model_release.ROOT / "experiments" / "prefixes" / "normuon"
        dest = self.root / "normuon"
        count = reconstruct.reconstruct(run, dest)
        self.assertGreater(count, 0)
        self.assertTrue((dest / "src" / "train.py").is_file())
        self.assertTrue((dest / "configs" / "source.json").is_file())
        src_mode = (verify.BASE_SRC / "scripts" / "install.sh").stat().st_mode & 0o777
        rebuilt_mode = (dest / "src" / "scripts" / "install.sh").stat().st_mode & 0o777
        self.assertEqual(rebuilt_mode, src_mode)
        with self.assertRaisesRegex(ValueError, "existing"):
            reconstruct.reconstruct(run, dest)
        with self.assertRaisesRegex(ValueError, "inside"):
            reconstruct.reconstruct(run, run / "configs" / "nested")

    def test_patch_handles_no_trailing_newline_on_deleted_and_added_lines(self):
        base = self.root / "base_nonl"
        (base / "src").mkdir(parents=True)
        (base / "configs").mkdir()
        (base / "src" / "f.py").write_text("x = 1\ny = 2")
        (base / "configs" / "source.json").write_text(json.dumps(
            {"published_files": {"f.py": hashlib.sha256(b"x = 1\ny = 2").hexdigest()}}))
        patch = self.root / "nonl.patch"
        patch.write_text("--- a/f.py\n+++ b/f.py\n@@ -1,2 +1,2 @@\n x = 1\n-y = 2\n\\ No newline at end of file\n+y = 3\n")
        dest = self.root / "rebuilt_nonl"
        verify.apply_unified_patch(base / "src", patch, dest)
        self.assertEqual((dest / "f.py").read_text(), "x = 1\ny = 3\n")

    def test_release_url_builds_expected_github_download_link(self):
        spec = {"tag": "models-v1.0", "asset": "reference-fast16-17750.pt"}
        self.assertEqual(
            model_release.release_url(spec),
            "https://github.com/marildoC/Bumble-C/releases/download/models-v1.0/reference-fast16-17750.pt",
        )

    def test_fetch_downloads_verifies_and_rejects_bad_payloads(self):
        payloads = {
            "/good.pt": b"valid checkpoint payload",
            "/corrupt.pt": b"wrong checkpoint payload",
            "/oversized.pt": b"this payload is longer than expected",
        }

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                data = payloads.get(self.path)
                if data is None:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}"

        good = payloads["/good.pt"]
        spec = {"tag": "models-v1.0", "asset": "good.pt", "size": len(good),
                "sha256": hashlib.sha256(good).hexdigest()}
        target = self.root / "checkpoints" / "good.pt"
        model_release.fetch(spec, target, url=f"{base}/good.pt")
        self.assertEqual(target.read_bytes(), good)
        # Existing verified file returns without hitting the network again.
        model_release.fetch(spec, target, url=f"{base}/missing.pt")

        corrupt_target = self.root / "checkpoints" / "corrupt.pt"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            model_release.fetch(spec, corrupt_target, url=f"{base}/corrupt.pt")
        self.assertFalse(corrupt_target.exists())

        oversized_target = self.root / "checkpoints" / "oversized.pt"
        with self.assertRaisesRegex(ValueError, "exceeds expected size"):
            model_release.fetch(spec, oversized_target, url=f"{base}/oversized.pt")
        self.assertFalse(oversized_target.exists())
