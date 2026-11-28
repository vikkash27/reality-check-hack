"""Exercise the same local staging used by the Modal launcher, without allocating resources."""
import json
from pathlib import Path
import shutil
import stat
import tempfile
import unittest

from infra.modal.pilot import ROOT, find_pinned_archive, stage


class ModalPilotStageTests(unittest.TestCase):
    def test_staged_hold_is_readable_by_submission_uid(self):
        archive = find_pinned_archive()
        if not archive or not shutil.which("uv"):
            self.skipTest("requires the SHA-pinned participant archive and uv")
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            provenance = stage(None, archive, directory)
            fixture = directory / "weights/policy_config.json"
            self.assertEqual(stat.S_IMODE(fixture.stat().st_mode), 0o444)
            self.assertEqual(json.loads(fixture.read_text())["backend"], "hold")
            self.assertEqual({p.name for p in (directory / "submission").iterdir()}, {"manifest.json", "policy"})
            self.assertFalse((directory / "pilot/engine/.venv").exists())
            expected = json.loads((ROOT / "configs/participant_pack.json").read_text())
            self.assertEqual(provenance["pack_published_from"], expected["published_from"])
