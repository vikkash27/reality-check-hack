"""Integrity checks for captures made from unpublished local policy exports."""
import json
from pathlib import Path
import tempfile
import unittest

from data_pipeline.sim.playground import load_local_export


class LocalExportIntegrity(unittest.TestCase):
    def test_changed_source_is_rejected_before_import(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "code").mkdir()
            (root / "code/challenger.py").write_text("changed")
            (root / "release.json").write_text(json.dumps({
                "entry_point": "challenger:VisionIK", "files_sha256": {"code/challenger.py": "0" * 64}}))
            with self.assertRaisesRegex(ValueError, "file changed"):
                load_local_export(root)

    def test_manifest_cannot_reference_files_outside_release(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "release.json").write_text(json.dumps({
                "entry_point": "challenger:VisionIK", "files_sha256": {"../outside": "0" * 64}}))
            with self.assertRaisesRegex(ValueError, "Invalid local release path"):
                load_local_export(root)

    def test_missing_identity_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "release.json").write_text(json.dumps({
                "entry_point": "challenger:VisionIK", "files_sha256": {}}))
            with self.assertRaisesRegex(ValueError, "Missing local release identity"):
                load_local_export(root)


if __name__ == "__main__":
    unittest.main()
