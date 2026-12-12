import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from capture import collect_unified_eval_views as views


class UnifiedOutputTests(unittest.TestCase):
    def test_timestamped_default(self):
        out = views.default_output_dir()
        self.assertEqual(out.parent, views.ROOT / "runs/captures")
        self.assertRegex(out.name, r"^\d{8}-\d{6}-unified-60-75$")
        self.assertNotEqual(out.name, "20261211-unified-60-75-104")

    def test_nonempty_directory_requires_overwrite(self):
        with TemporaryDirectory(prefix="tmp_") as tmp:
            out = Path(tmp)
            views.ensure_safe_output_dir(out, overwrite=False)
            (out / "images").mkdir()
            args = ["--out-dir", tmp, "--target-ids", "no-matching-target"]
            with self.assertRaises(FileExistsError):
                views.main(args)
            views.main([*args, "--overwrite"])
            self.assertEqual(json.loads((out / "manifest.json").read_text())["rows"], [])
            self.assertTrue((out / "images").is_dir())

    def test_manifest_replace_preserves_previous_file_on_failure(self):
        with TemporaryDirectory(prefix="tmp_") as tmp:
            out = Path(tmp)
            manifest = out / "manifest.json"
            views.write_manifest(out, {"count": 1})
            with patch.object(os, "replace", side_effect=OSError("replace failed")) as replace:
                with self.assertRaises(OSError):
                    views.write_manifest(out, {"count": 2})
            src, dst = replace.call_args.args
            self.assertEqual(src.parent, out)
            self.assertEqual(dst, manifest)
            self.assertEqual(list(out.iterdir()), [manifest])
            self.assertEqual(json.loads(manifest.read_text()), {"count": 1})
            views.write_manifest(out, {"count": 2})
            self.assertEqual(json.loads(manifest.read_text()), {"count": 2})
