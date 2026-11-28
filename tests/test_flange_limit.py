"""The policy-side flange stop and the new J1/J3 box."""
from __future__ import annotations

import math
import unittest

import numpy as np

from policy.flange_limit import (
    CONTROL_DT,
    FLANGE_SPEED_LIMIT,
    HOME_Q,
    J3_LIMITS,
    arm,
    limit_joint_step,
)


class FlangeLimitTest(unittest.TestCase):
    def test_large_step_is_scaled_to_the_flange_stop(self) -> None:
        increment = np.array([0.05, 0.05, 0.0, 0.0, 0.0, 0.0])
        limited = limit_joint_step(HOME_Q, increment)
        _, _, jac = arm(HOME_Q + limited)
        speed = float(np.linalg.norm(jac[:3] @ limited) / CONTROL_DT)
        self.assertLessEqual(speed, FLANGE_SPEED_LIMIT + 1e-6)
        self.assertLess(float(np.linalg.norm(limited)), float(np.linalg.norm(increment)))

    def test_j3_cannot_rise_through_minus_30_degrees(self) -> None:
        q = HOME_Q.copy()
        q[2] = J3_LIMITS[1] - 0.01
        limited = limit_joint_step(q, np.array([0.0, 0.0, 0.05, 0.0, 0.0, 0.0]))
        self.assertLessEqual(q[2] + limited[2], J3_LIMITS[1] + 1e-9)

    def test_j1_stays_within_90_degrees_of_home(self) -> None:
        q = HOME_Q.copy()
        q[0] = HOME_Q[0] + math.pi / 2 - 0.01
        limited = limit_joint_step(q, np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0]))
        self.assertLessEqual(q[0] + limited[0], HOME_Q[0] + math.pi / 2 + 1e-9)

    def test_zero_step_stays_zero(self) -> None:
        limited = limit_joint_step(HOME_Q, np.zeros(6))
        self.assertTrue(np.allclose(limited, 0.0))


if __name__ == "__main__":
    unittest.main()
