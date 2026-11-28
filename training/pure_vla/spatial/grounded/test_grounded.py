import unittest
import numpy as np
import torch
from ..model import SpatialPolicy
from .labels import trajectory_labels
from .fit import location_loss
from .model import GroundedPolicy


class GroundedTests(unittest.TestCase):
    def test_initial_action_equality_link_gradient_and_live_intervention(self):
        torch.manual_seed(78226)
        baseline = SpatialPolicy()
        torch.manual_seed(78226)
        model = GroundedPolicy()
        images = torch.randint(256, (2, 3, 54, 96, 3), dtype=torch.uint8)
        args = (images, images.flip(1), torch.ones((2, 30), dtype=torch.long), torch.zeros((2, 7)))
        acts, xyz = model.actions_and_offset(*args)
        self.assertTrue(torch.equal(acts, baseline(*args)))
        acts.sum().backward()
        self.assertTrue(torch.all(model.offset_logits.weight.grad.abs().sum(1)>0))
        # Exercise the diagnostic link explicitly without fitting any train parameters.
        with torch.no_grad():
            model.offset_logits.weight.fill_(.08)
        views = torch.cat([args[0][0],args[1][0]]).numpy()
        diagnostic = model.inspect_offsets(views, "move the requested part", args[3][0].numpy(), {"zero":np.zeros(3)})
        xyz, nominal, alternate = diagnostic
        self.assertEqual(xyz.shape,(3,))
        np.testing.assert_array_equal(nominal,model.act(views,"move the requested part",args[3][0].numpy()))
        self.assertTrue(np.all(np.abs(nominal-alternate["zero"]).sum(0)>0))

    def test_masked_loss_and_frame_join(self):
        pred = torch.zeros((2,3),requires_grad=True)
        loss = location_loss(pred,torch.tensor([[.2,-.1,.1],[float("nan")]*3]),torch.tensor([True,False]))
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertTrue((pred.grad[0].abs()>0).all())
        self.assertEqual(pred.grad[1].abs().sum(),0)
        row = dict(scene_group="a",seed=12,split="train",trajectory_sha256="pin")
        archive = dict(frame=np.array([0,4]),offset_xyz=np.zeros((2,3),np.float32),valid=np.array([True,False]),
                       in_frame=np.ones((2,3),bool))
        label = dict(**row,valid_count=1,target_id="small_bolt")
        self.assertEqual(trajectory_labels(row,label,archive,np.array([0,4]))[1].sum(),1)
        with self.assertRaises(ValueError):
            trajectory_labels(row,label,archive,np.array([1,5]))
        self.assertFalse(trajectory_labels(row,None,None,np.array([0]))[1].any())
