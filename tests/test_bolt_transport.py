import math
from pathlib import Path
import sys
from unittest import SkipTest, TestCase
from unittest.mock import Mock, patch


class BoltTransportTests(TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import numpy as np
            import cv2
        except ImportError as exc:
            raise SkipTest("Native RGB and geometry dependencies are required") from exc
        base=Path(__file__).resolve().parents[1]/"evaluation/challengers"
        with patch.object(sys,"path",[str(base),str(base/"vision_ik"),*sys.path]):
            from bolt_transport import pose
            from bolt_transport.entrypoint import TrayExecutors
        cls.pose,cls.router,cls.np=pose,TrayExecutors,np

    def test_model_dimensions_match_m30_drawing(self):
        points=self.pose.rings()
        self.assertAlmostEqual(self.np.ptp(points[:,0]),.1187)
        self.assertAlmostEqual(points[:,2].max()-points[:,2].min(),.046)

    def test_three_pose_hypotheses_include_face_constraint(self):
        models=self.pose.candidates(.83)
        self.assertEqual({r[0] for r in models},{"lying","standing","leaning"})
        lean=next(r for r in models if r[0]=="leaning")
        self.assertEqual(lean[1],.83)
        self.assertTrue(all(math.isfinite(r[2]) for r in models))

    def test_only_planned_bolt_uses_new_transport(self):
        bolt,washer=Mock(),Mock()
        with patch("bolt_transport.entrypoint.BoltTransport",return_value=bolt):
            router=self.router(washer)
        for instruction,expected in (("Put the bolt in the tray.",bolt),("Put the washer in the tray.",washer)):
            obs={"instruction":instruction,"task_id":"unrelated","seed":999}
            router.act(obs)
            expected.act.assert_called_with(obs)
            self.assertIs(router.active,expected)
