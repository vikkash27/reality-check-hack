import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "evaluation/challengers/washer_release"


@unittest.skipUnless(cv2, "requires the participant OpenCV environment")
class ReleaseVisionTests(unittest.TestCase):
    def test_estimates_ring_offset_and_rejects_blank(self):
        from evaluation.challengers.washer_release.release import held_ring
        camera = (np.array([0,0,.35]), np.diag([1.,-1.,-1.]), 305.)
        pose = {"ee_pos":[0.,0.,.28]}
        module = SimpleNamespace(wrist_camera=lambda _:camera)
        with patch.dict(sys.modules,{"kinematics":module}):
            image = np.zeros((360,640,3),np.uint8)
            self.assertIsNone(held_ring(image,pose))
            cv2.circle(image,(326,176),46,(180,180,180),-1)
            cv2.circle(image,(326,176),26,(0,0,0),-1)
            centre,size = held_ring(image,pose)
            np.testing.assert_allclose(centre,[.004,-.002],atol=.0021)
            self.assertAlmostEqual(size,.060,delta=.005)

    def test_unconfirmed_and_chromatic_routes_preserve_grip(self):
        from evaluation.challengers.washer_release.release import release_grip, release_waypoint, update_release
        pose={"gripper":.44}
        for stage,delta in [("close",None),("release",None),("transfer",np.array([.002,0]))]:
            controller=SimpleNamespace(stage=stage,release_delta=delta)
            self.assertEqual(release_grip(controller,pose,0.),0.)
            np.testing.assert_array_equal(release_waypoint(controller,np.array([.5,0]),.18)[0],[.5,0])
        controller=SimpleNamespace(stage="release",release_delta=None,use_chromatic_rim=True)
        with patch.dict(sys.modules,{"vision":SimpleNamespace(decode=lambda _:None)}):
            update_release(controller,{},pose)
        self.assertIsNone(controller.release_delta)
        controller.release_delta=np.array([.002,0.])
        self.assertAlmostEqual(release_grip(controller,pose,0.),.51)


class ReleaseIntegrationTests(unittest.TestCase):
    def test_composed_export_matches_evaluated_code(self):
        from evaluation.challengers.washer_geometry.install import install_washer_detector
        from evaluation.challengers.washer_release.install import install_washer_release
        measured=json.loads((PACKAGE/"evidence/paired.json").read_text())["candidate_sources"]
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/"washer.py").write_bytes((ROOT/"evaluation/challengers/washer_tray/washer.py").read_bytes())
            (p/"unrelated.py").write_text("custom fixture")
            install_washer_detector(p)
            install_washer_release(p)
            install_washer_release(p)
            for fn in ("washer.py","washer_rim.py","washer_release_servo.py"):
                self.assertEqual(hashlib.sha256((p/fn).read_bytes()).hexdigest(),measured[fn])
            self.assertEqual((p/"unrelated.py").read_text(),"custom fixture")

    def test_frozen_rooms_and_prior_successes(self):
        report=json.loads((PACKAGE/"evidence/paired.json").read_text())
        fresh=[r for r in report["cases"] if r["panel"]=="fresh"]
        self.assertEqual({r["room"] for r in fresh},{"workshop","office","industrial_bay","real_cell"})
        self.assertEqual(sum(r["candidate"]["success"] for r in fresh),2)
        self.assertFalse(any(r["baseline"]["success"] for r in fresh))
        self.assertFalse(any(r["baseline"]["success"] and not r["candidate"]["success"] for r in report["cases"]))
        for r in report["cases"]:
            if r["panel"]=="brass":
                self.assertEqual(r["baseline"]["action_sha256"],r["candidate"]["action_sha256"])


if __name__=="__main__":
    unittest.main()
