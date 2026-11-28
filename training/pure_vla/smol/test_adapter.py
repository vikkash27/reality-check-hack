import unittest
import torch
from .model import normalized_commands,physical_commands,paired_images,seven_inputs


class AdapterTests(unittest.TestCase):
    def test_increments_absolute_aperture_and_bounds(self):
        commanded=torch.tensor([[.03,-.05,.05,.0,.01,-.02,.75]])
        torch.testing.assert_close(physical_commands(normalized_commands(commanded)),commanded)
        self.assertEqual(physical_commands(torch.ones(1,32)*3).shape[-1],7)
        torch.testing.assert_close(physical_commands(torch.ones(1,32)*3),torch.tensor([[.05]*6+[1.]]))
        v=torch.arange(32.).reshape(1,32)
        torch.testing.assert_close(seven_inputs(None,(v,))[0][0,:7],v[0,:7])
        self.assertFalse(seven_inputs(None,(v,))[0][0,7:].any())

    def test_all_camera_pairs_preserve_order(self):
        current=torch.zeros(1,3,54,96,3,dtype=torch.uint8)
        goal=current.clone()
        for i in range(3):
            current[:,i]=20*(1+i)
            goal[:,i]=30*(4+i)
        eyes=paired_images(current,goal,108)
        self.assertEqual(len(eyes),3)
        for i,image in enumerate(eyes):
            self.assertAlmostEqual(float(image[0,0,25,50]),20*(1+i)/127.5-1,places=5)
            self.assertAlmostEqual(float(image[0,0,80,50]),30*(4+i)/127.5-1,places=5)
