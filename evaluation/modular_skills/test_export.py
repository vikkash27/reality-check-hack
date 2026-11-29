"""Check the composed artifact against its immutable upstream tree."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from .export import CODE, PRIOR, ROOT, export, hashes, verify_weights


class FrozenExportTest(unittest.TestCase):
    def test_exact_baseline_and_only_measured_height_change(self):
        with TemporaryDirectory() as root:
            baseline, _ = export(Path(root) / "baseline", baseline=True)
            candidate, receipt = export(Path(root) / "candidate")
            before, after = hashes(baseline), hashes(candidate)
            self.assertEqual([name for name in after if after[name] != before[name]], ["washer.py"])
            self.assertEqual(before["washer.py"], "67f6b8ead1302f59ee2f8e904fd97baf61220230cfc6ed9fd2dde4b85e2c7279")
            self.assertEqual(after["washer.py"], "47dd03b679e81f347d81bf63c40ea074d4387ebf48e7750a8f89367ce50fc37c")
            self.assertEqual(json.loads(receipt.read_text())["participant_sha256"], after)
            self.assertFalse((candidate / "evaluation").exists())
            self.assertFalse((candidate / "capabilities.json").exists())
            with self.assertRaises(FileExistsError):
                export(candidate)

    def test_prior_skill_is_identical_to_latest(self):
        def source(revision, path):
            return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{revision}:{path}"])
        for path in ("washer.py", "washer_rim.py", "hybrid/policy.py", "bolt_transport/entrypoint.py"):
            self.assertEqual(source(CODE, path), source(PRIOR, path), path)

    def test_wrong_weights_fail(self):
        with TemporaryDirectory() as root:
            Path(root, "config.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "calibration"):
                verify_weights(root)


if __name__ == "__main__":
    unittest.main()
