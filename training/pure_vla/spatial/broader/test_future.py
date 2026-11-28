import unittest
import numpy as np
import torch
from .future import Scales, TrainingModel, auxiliary_loss, future_observations


class FutureTests(unittest.TestCase):
    def test_earliest_real_state_or_no_label(self):
        time=np.array([0,6,18,30,62,103])
        q=np.tile(time[:,None],(1,7)).astype("float32")
        q[:,6]=[1,1,0,0,.75,.9]
        target,valid,gaps=future_observations(time,q)
        self.assertEqual(valid.tolist(),[True,True,False,True,False,False])
        np.testing.assert_equal(gaps,[30,24,32])
        np.testing.assert_equal(target[0,:6],30)
        self.assertEqual(target[3,6],.75)
        self.assertTrue(np.isnan(target[~valid]).all())

    def test_missing_state_never_contributes_gradients(self):
        pred=torch.randn(2,7,requires_grad=True)
        labels=torch.zeros(2,7)
        labels[0]=float("nan")
        loss=auxiliary_loss(pred,labels,torch.tensor([False,True]),Scales(torch.zeros(6),torch.ones(6)))
        loss.backward()
        self.assertEqual(float(pred.grad[0].abs().sum()),0.)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(pred.grad[1].abs().sum()),0.)

    def test_auxiliary_gradient_reaches_visual_trunk_only_during_fit(self):
        torch.manual_seed(4)
        model=TrainingModel()
        rgb=torch.randint(0,255,(2,3,54,96,3),dtype=torch.uint8)
        act,y=model(rgb,rgb,torch.ones((2,64),dtype=torch.long),torch.zeros((2,7)))
        y.square().mean().backward()
        self.assertTrue(model.policy.vision[0].weight.grad.abs().sum()>0)
        self.assertIsNone(model.policy.joints.weight.grad)
        self.assertEqual(tuple(act.shape),(2,6,7))
        self.assertFalse(any('auxiliary' in k for k in model.policy.state_dict()))
