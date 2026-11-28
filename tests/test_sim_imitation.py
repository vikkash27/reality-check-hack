import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from data_pipeline.sim.imitation import export


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Run in the engine environment for NumPy")
class ExportTests(unittest.TestCase):
    def test_increments_and_proprio_align_with_pre_action_frame(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            (source / "goal").mkdir(parents=True)
            (source / "images").mkdir()
            meta = dict(accepted=True, outcome=dict(success=True, score=80., steps=1),
                        replay=dict(success=True, hashes_match=True, reproduced=True, score=80.),
                        task_id="lab_nut_alignment", seed=11001, instruction="Seat the nut.", phases=[],
                        teacher=dict(source_sha256="0" * 64))
            (source / "episode.json").write_text(json.dumps(meta))
            row = dict(step=1, phase="lift", applied=1, action={"values":[0.04]*6,"gripper":0.3},
                       state_hash="hash", success=True, score=80., doneness=1., speed_scaled={})
            (source / "steps.jsonl").write_text(json.dumps(row))
            state = np.array([[0.] * 6, [0.4] * 6])
            np.savez(source / "arrays.npz", commanded_target=np.array([[1.] * 6, [1.01] * 6]),
                     joint_pos=state, joint_vel=state, gripper=[0.6, 0.4], ee_pos=state[:, :3],
                     ee_quat=state[:, :4])
            target = export(source, Path(tmp) / "training")
            label = json.loads((target / "steps.jsonl").read_text())
            self.assertEqual(label["step"], 0)
            self.assertEqual(label["proprio"]["gripper"], 0.6)
            self.assertAlmostEqual(label["action"][0], 0.01)
            self.assertEqual(label["action"][-1], 0.3)
            self.assertEqual(label["sent_action"][0], 0.04)
            meta["accepted"] = False
            (source / "episode.json").write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                export(source, Path(tmp) / "invalid")
