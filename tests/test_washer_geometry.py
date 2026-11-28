import json
from pathlib import Path
import sys
import types
import hashlib
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import cv2
    import numpy as np
except ImportError:
    cv2=None


@unittest.skipIf(cv2 is None,"requires OpenCV from the native participant runtime")
class WasherGeometryTests(unittest.TestCase):
    def test_coloured_ring_requires_a_hole_and_evidence_on_rim(self):
        from evaluation.challengers.washer_geometry.rim import rims
        calibration=types.SimpleNamespace(TABLE_Z=0.,on_plane=lambda xy,c,z:np.c_[np.asarray(xy)/1000,np.zeros(len(xy))])
        with patch.dict(sys.modules,{"kinematics":calibration}):
            for color,inner,accept in [((78,180,210),14,True),((180,180,180),14,False),((78,180,210),0,False)]:
                with self.subTest(color=color,inner=inner):
                    mask=np.zeros((120,120),np.uint8)
                    cv2.circle(mask,(60,60),26,1,-1)
                    if inner:
                        cv2.circle(mask,(60,60),inner,0,-1)
                    image=np.zeros((120,120,3),np.uint8)
                    image[mask>0]=color
                    found=rims(mask,image,None)
                    self.assertEqual(bool(found),accept)
                    if accept:
                        np.testing.assert_allclose(found[0][1],[.060,.060],atol=.001)
                        self.assertEqual(rims(mask,image,None,near=np.array([.5,.5])),[])

    def test_neutral_wrist_keeps_original_result(self):
        from evaluation.challengers.washer_geometry.rim import wrist_refine
        sentinel=object()
        self.assertIs(wrist_refine(None,None,None,False,lambda *_:sentinel),sentinel)


class DetectorInstallTests(unittest.TestCase):
    def test_independent_export_can_be_composed(self):
        from evaluation.challengers.washer_geometry.install import install_washer_detector, PATCHED_WASHER
        repo=Path(__file__).resolve().parents[1]
        source=(repo/"evaluation/challengers/washer_tray/washer.py").read_bytes()
        with TemporaryDirectory() as directory:
            dest=Path(directory)
            (dest/"washer.py").write_bytes(source)
            (dest/"fixture.py").write_text("unrelated candidate")
            for _ in range(2):
                install_washer_detector(dest)
            self.assertEqual((dest/"fixture.py").read_text(),"unrelated candidate")
            self.assertEqual(hashlib.sha256((dest/"washer.py").read_bytes()).hexdigest(),PATCHED_WASHER)
            (dest/"washer_rim.py").write_text("foreign detector")
            with self.assertRaises(ValueError):
                install_washer_detector(dest)

    def test_changed_controller_is_left_intact(self):
        from evaluation.challengers.washer_geometry.install import install_washer_detector
        with TemporaryDirectory() as directory:
            dest=Path(directory)
            (dest/"washer.py").write_text("other implementation")
            with self.assertRaises(ValueError):
                install_washer_detector(dest)
            self.assertEqual((dest/"washer.py").read_text(),"other implementation")
            self.assertFalse((dest/"washer_rim.py").exists())

    def test_report_matches_frozen_detector_and_paired_controls(self):
        repo=Path(__file__).resolve().parents[1]
        package=repo/"evaluation/challengers/washer_geometry"
        report=json.loads((package/"evidence/paired.json").read_text())
        self.assertEqual(hashlib.sha256((package/"rim.py").read_bytes()).hexdigest(),
                         report["candidate_sources"]["washer_rim.py"])
        rows=report["cases"]
        controls=[r for r in rows if r["appearance"]=="grey" or r["panel"]=="public"]
        self.assertEqual(len(controls),12)
        self.assertTrue(all(r["equal_action_sha256"] and not r["used_rim"] for r in controls))
        prospective=[r for r in rows if r["panel"]=="prospective" and r["appearance"]=="brass"]
        self.assertEqual(len(prospective),4)
        self.assertTrue(all(r["candidate"]["success"] and not r["original"]["success"] for r in prospective))


if __name__=="__main__":
    unittest.main()
