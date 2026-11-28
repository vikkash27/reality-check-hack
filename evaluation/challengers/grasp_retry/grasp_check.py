"""Verify that the gripper remains occupied when the bolt transfer begins."""
from challenger import VisionIK


class GraspCheckedVisionIK(VisionIK):
    def advance(self, obs):
        # The lift-stage check can see an opening gripper from the previous chunk.
        # In our completed grasps the measured aperture during transfer was ~0.255;
        # after a missed close it settled at ~0.073. Check the live observation again.
        if (self.stage == "transfer" and self.retries < self.parameters.control["max_retries"]
                and obs["proprio"]["gripper"] < 0.10):
            self.stage = "retry"
            self.stage_step = obs["step"]
        return super().advance(obs)
