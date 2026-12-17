"""Release selection and artifact checks with disposable, byte-sized checkpoints."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from resources import model_release, prepare_layout


class ResourceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = model_release.HERE / "models.json"
        self.entries = json.loads(path.read_text(encoding="utf-8"))

    def test_release_keys_match_published_checkpoints(self):
        expected = {"baseline": "01-Baseline-MiniPLE", "accelerated": "02-Accelerated-MTP",
                    "original": "03-Original-MTP", "fast16": "04-Fast16",
                    "reference-accelerated": "05-All-Experiments/15-Reference-Accelerated-MTP-CE3.002041-7h39m",
                    "reference-original": "05-All-Experiments/16-Reference-Original-MTP-CE3.003684-10h33m",
                    "reference-baseline": "05-All-Experiments/17-Reference-Baseline-MiniPLE-CE3.009984-10h41m"}
        models = model_release.index_models(self.entries)
        self.assertEqual(models.keys(), expected.keys())
        for key, folder in expected.items():
            path = model_release.ROOT / folder / "checkpoints" / "manifest.json"
            self.assertEqual(models[key], json.loads(path.read_text(encoding="utf-8")))

    def test_cli_selects_accelerated_after_manifest_reordering(self):
        # Exercise the actual CLI with only the requested checkpoint present.
        resources = self.root / "resources"
        resources.mkdir()
        script = resources / "model_release.py"
        shutil.copyfile(model_release.__file__, script)
        entries = sorted(self.entries, key=lambda spec: spec["folder"])
        accelerated = next(spec for spec in entries if spec["folder"] == "02-Accelerated-MTP")
        checkpoint = self.root / "02-Accelerated-MTP" / "checkpoints" / accelerated["asset"]
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"a")
        accelerated.update(size=1, sha256=hashlib.sha256(b"a").hexdigest())
        (resources / "models.json").write_text(json.dumps(entries[::-1]))
        result = subprocess.run(
            [sys.executable, str(script), "verify", "accelerated"], capture_output=True, text=True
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
