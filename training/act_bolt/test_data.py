"""Decision-alignment regressions for the bolt ACT cache."""

import hashlib
import io
import json
import tarfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from .data import episode
from .spec import CAMERAS, HORIZON


def fixture(bad_delta=False):
    # Deliberate tracking error separates measured joints from commanded targets.
    t = np.arange(16)
    targets = np.tile(0.001 * t[:, None], (1, 6))
    state = np.tile(-0.02 * t[:-1, None], (1, 7))
    grip = (t[:-1] < 5).astype(float)
    action = np.column_stack((np.diff(targets, axis=0), grip))
    if bad_delta:
        action[:, 0] = -0.02
    tr = io.BytesIO()
    np.savez(tr, target=targets, state=state, action=action, requested=action)
    raw = tr.getvalue()
    ep = {
        "seed": 12,
        "steps": len(state),
        "trajectory_sha256": hashlib.sha256(raw).hexdigest(),
    }
    m = {
        **ep,
        "calls": [{"frame": i} for i in (0, 4, 8, 12)],
        "replayed": True,
        "success": True,
        "admitted": True,
        "decoys_clear": True,
        "protective_stop": False,
    }
    files = {"episode.json": json.dumps(m).encode(), "trajectory.npz": raw}
    for frame in (0, 4):
        for i, r in enumerate(CAMERAS):
            pic = io.BytesIO()
            Image.new("RGB", (3, 3), (20 + frame + i, 0, 0)).save(pic, format="PNG")
            files[f"{frame}-{r}.jpg"] = pic.getvalue()
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w") as tar:
        for name, value in files.items():
            info = tarfile.TarInfo("12/" + name)
            info.size = len(value)
            tar.addfile(info, io.BytesIO(value))
    packed.seek(0)
    return tarfile.open(fileobj=packed), ep


class DataTest(unittest.TestCase):
    def test_fresh_starts_full_chunks_absolute_gripper(self):
        tar, ep = fixture()
        with tar:
            rows = list(episode(tar, ep))
        self.assertEqual([r[-1] for r in rows], [0, 4])
        rgb, state, action, _, _ = rows[1]
        np.testing.assert_array_equal(rgb[:, 0, 0, 0], [24, 25, 26])
        np.testing.assert_allclose(state, -0.08)
        np.testing.assert_allclose(action[:, :6], 0.001)
        np.testing.assert_array_equal(action[:, 6], [1] + [0] * (HORIZON - 1))

    def test_measured_joint_difference_rejected(self):
        tar, ep = fixture(bad_delta=True)
        with tar, self.assertRaises(AssertionError):
            list(episode(tar, ep))

    def test_predeclared_parents(self):
        parents = json.loads(Path(__file__).with_name("parents.json").read_text())
        self.assertEqual(len(set(parents["train"])), 101)
        self.assertEqual(len(set(parents["validation"])), 4)
        self.assertTrue(set(parents["train"]).isdisjoint(parents["validation"]))


if __name__ == "__main__":
    unittest.main()
