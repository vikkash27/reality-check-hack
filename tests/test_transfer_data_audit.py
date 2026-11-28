import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from training.transfer_data_audit import CAMERAS, audit

try:
    import numpy as np
except ImportError:
    np = None


@skipUnless(np is not None, "window audit requires NumPy")
class TransferAuditTests(TestCase):
    def fixture(self, path, rows):
        windows = []
        for i,(split, parent, goal, instruction, grip) in enumerate(rows):
            frames = {f"images.{camera}":np.full((1,3,2,2),j,np.uint8) for j,camera in enumerate(CAMERAS)}
            frames.update({f"images.goal_{camera}":np.full((1,3,2,2),goal+j,np.uint8) for j,camera in enumerate(CAMERAS)})
            action = np.zeros((16,7),np.float32)
            action[:,6] = grip
            file = path/f"{i}.npz"
            np.savez(file, state=np.zeros(7,np.float32), action=action, **frames)
            windows.append(dict(split=split,parent=parent,scene_group="one",instruction=instruction,
                                file=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
        m = path/"manifest.json"
        m.write_text(json.dumps({"windows":windows}))
        return m

    def test_detects_conditioned_action_divergence_and_split_aliases(self):
        with TemporaryDirectory() as folder:
            m = self.fixture(Path(folder),[("train","left",5,"bolt",0),("validation","right",6,"washer",1)])
            r = audit([m])
            self.assertEqual(r["different_condition_and_action_groups"],1)
            self.assertEqual(r["condition_pairs"]["both"],{"pairs":1,"distinct_action":1})
            self.assertEqual(r["split_overlap"]["scene_group"]["cross_split"],1)
            self.assertEqual(r["split_overlap"]["parent"]["cross_split"],0)
            self.assertEqual(r["split_overlap"]["current_rgb_and_state"]["cross_split"],1)

    def test_identical_condition_conflict_and_same_label_paraphrase(self):
        with TemporaryDirectory() as folder:
            m=self.fixture(Path(folder),[("train","p",0,"bolt",0),("train","p",0,"bolt",1),
                                         ("train","p",0,"place bolt",1)])
            r=audit([m])
            self.assertEqual(r["same_condition_different_action_groups"],1)
            self.assertEqual(r["pair_counts"]["different_condition"],2)
            self.assertEqual(r["pair_counts"]["different_condition_and_action"],1)
            self.assertEqual(r["counts"]["goal_identical_to_current_all_views"],3)

    def test_corrupt_file_rejected(self):
        with TemporaryDirectory() as folder:
            m=self.fixture(Path(folder),[("train","p",0,"bolt",0)])
            (m.parent/"0.npz").write_bytes(b"replaced")
            with self.assertRaisesRegex(ValueError,"checksum"):
                audit([m])
