"""Synthetic contract checks only; no physics, renders, training or datasets."""
import unittest
from types import SimpleNamespace
import numpy as np
from .recorder import labels,record_trace,admission

class RecorderContract(unittest.TestCase):
    def test_command_labels_do_not_follow_measured_lag(self):
        class Env:
            target=np.zeros(6)
            count=0
            def state_hash(self):return str(self.count)
            def step(self,action):
                self.target=self.target+.5*np.clip(action.values,-.05,.05)
                self.count+=1
                raw=SimpleNamespace(joint_pos=np.zeros(6),gripper=.9)
                return SimpleNamespace(obs=raw,done=self.count==2,success=self.count==2)
        class Teacher:
            def act(self,step):return np.r_[np.full(6,.2),.3],'synthetic'
        class Schema:
            def parse_action(self,raw):return [SimpleNamespace(values=np.array(raw['values']),gripper=raw['gripper'])]
        raw=SimpleNamespace(joint_pos=np.zeros(6),gripper=.9)
        rows,result,initial,_=record_trace(Env(),raw,Teacher(),Schema(),4)
        np.testing.assert_array_equal(rows[0]['observation_state'],[0]*6+[.9])
        np.testing.assert_array_equal(rows[0]['command_target'],[.025]*6+[.3])
        np.testing.assert_array_equal(rows[1]['command_target'],[.05]*6+[.3])
        np.testing.assert_array_equal(rows[1]['applied_increment'],[.025]*6+[.3])
        self.assertEqual(rows[1]['timestamp'],.05)
        self.assertTrue(result.success)
    def test_failed_or_unverified_or_stopped_never_admitted(self):
        for success in [False,True]:
            for replay in [False,True]:
                for stop in [None,{'limit':'test'}]:
                    self.assertEqual(admission(success,replay,stop),success and replay and not stop)
    def test_bad_command_history_rejected(self):
        with self.assertRaises(ValueError):labels([0]*5,[0]*6,.5)
        with self.assertRaises(ValueError):labels([0]*6,[np.nan]*6,.5)
        with self.assertRaises(ValueError):labels([0]*6,[0]*6,2)
if __name__=='__main__':unittest.main()
