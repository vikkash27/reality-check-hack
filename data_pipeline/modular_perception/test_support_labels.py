import unittest
from types import SimpleNamespace
import numpy as np
from data_pipeline.modular_perception.support_labels import part_faces,yolo_support_rows

class PhysicalFaceTests(unittest.TestCase):
    def test_bolt_faces_follow_physical_axis(self):
        part=SimpleNamespace(shape='bolt',tip_x=-.055,under_head_x=.045,diameter=.03,across_flats=.05)
        for rotation in (np.eye(3),np.array([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]])):
            faces=part_faces(part,rotation)
            self.assertEqual([f[0] for f in faces],[14,15])
            self.assertTrue(np.allclose(faces[0][1],[-.055,0,0]))
            self.assertTrue(np.allclose(rotation@faces[0][2],-rotation[:,0]))
            self.assertGreater(faces[1][3],part.diameter/2)
            self.assertLess(faces[1][3],part.across_flats/2)
    def test_upper_annulus_tracks_inverted_body(self):
        part=SimpleNamespace(shape='nut',thickness=.02,hole=.018,across_flats=.03)
        for sign in (-1,1):
            rotation=np.diag([1.,sign,sign])
            slot,point,normal,radius=part_faces(part,rotation)[0]
            self.assertEqual(slot,16)
            self.assertTrue(np.allclose(rotation@normal,[0,0,1]))
            self.assertAlmostEqual((rotation@point)[2],.01)
            self.assertGreater(radius,part.hole/2)
            self.assertLess(radius,part.across_flats/2)
    def test_yolo_class_is_integer_and_unused_slots_zero(self):
        row=yolo_support_rows([dict(class_id=1,bbox_xyxy=[0,0,640,360],keypoints=dict(xy=[[0,0]]*18,visibility=[0]*18))])[0]
        self.assertEqual(row.split()[0],'1')
        self.assertEqual(len(row.split()),59)

if __name__=='__main__':unittest.main()
