"""Focused state-machine tests for PhasePlannedMixin (reobserve, retry, safe_hold, pending pause)."""
from __future__ import annotations

import io
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

import numpy as np

from evaluation.gemini_phase_planner.interface import DecisionStore, PlannerDecision

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_COMMIT = "7dc723c6ce81fac35d72a179f6be42bc5663d0c3"


class _StubBase:
    def __init__(self, next_after_lift: str = "transfer") -> None:
        self.stage = "detect"
        self.next_after_lift = next_after_lift
        self.target = np.array([0.65, -0.32], dtype=float)
        self.heading = 0.0
        self.command = np.zeros(6, dtype=float)
        self.retries = 0
        self.stage_step = 0

    def advance(self, obs: dict) -> dict:
        if self.stage == "detect":
            self.stage = "approach"
        elif self.stage == "lift":
            self.stage = self.next_after_lift
        return {"type": "action_chunk", "actions": [{"type": "joint_delta", "values": [0.0] * 6, "gripper": 0.0}] * 6}


def _obs(step: int, gripper: float = 0.073, ee_pos: list[float] | None = None) -> dict:
    return {
        "episode_id": "ep",
        "step": step,
        "instruction": "Pick up the bolt and place it in the tray.",
        "images": {"wrist": "w", "left": "l", "right": "r"},
        "goal": {"wrist": "gw", "left": "gl", "right": "gr"},
        "proprio": {
            "joint_pos": [0.0] * 6,
            "joint_vel": [0.0] * 6,
            "gripper": gripper,
            "ee_pos": ee_pos or [0.65, -0.32, 0.10],
            "ee_quat": [0.0, 0.0, 1.0, 0.0],
        },
    }


class PhasePlannedMixinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="rc-prim-test-")
        base = Path(cls._tmp.name) / "base"
        base.mkdir()
        archive = subprocess.check_output(["git", "-C", str(REPO_ROOT), "archive", "--format=tar", BASE_COMMIT])
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
            tar.extractall(base, filter="data")
        sys.path.insert(0, str(base))
        cls._base_str = str(base)
        from evaluation.gemini_phase_planner.primitives import PhasePlannedMixin, compute_reobserve_vantage
        cls.PhasePlannedMixin = PhasePlannedMixin
        cls.compute_reobserve_vantage = staticmethod(compute_reobserve_vantage)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._base_str in sys.path:
            sys.path.remove(cls._base_str)
        cls._tmp.cleanup()

    def _make_skill(self, decisions: list[tuple[int, str, str]]) -> tuple[object, DecisionStore]:
        store = DecisionStore(Path(self._tmp.name) / "nonexistent.json")
        for idx, ckpt, sk in decisions:
            store.put(
                PlannerDecision(
                    case_id="TEST_01",
                    decision_index=idx,
                    checkpoint=ckpt,
                    skill=sk,
                    confidence="high",
                    observed_evidence="mock",
                    rationale="unit test decision",
                )
            )

        class Skill(self.PhasePlannedMixin, _StubBase):
            pass

        skill = Skill()
        skill.planner_store = store
        skill.planner_case_id = "TEST_01"
        skill.planner_packets_dir = None
        return skill, store

    def test_pre_grasp_safe_hold_stops_motion(self) -> None:
        skill, _ = self._make_skill([(0, "pre_grasp", "safe_hold")])
        out = skill.advance(_obs(0, gripper=0.995))
        self.assertEqual(skill.stage, "planner_hold")
        self.assertEqual(len(out["actions"]), 16)
        self.assertAlmostEqual(out["actions"][0]["gripper"], 0.995)
        self.assertEqual(out["actions"][0]["values"], [0.0] * 6)

    def test_post_lift_reobserve_then_retry_then_post_retry_continue(self) -> None:
        skill, _ = self._make_skill([
            (0, "pre_grasp", "continue"),
            (1, "post_lift", "reobserve"),
            (2, "post_reobserve", "retry"),
            (3, "post_retry_lift", "continue"),
        ])
        skill.advance(_obs(0, gripper=0.995))
        self.assertEqual(skill.stage, "approach")
        skill.stage = "close"
        skill.advance(_obs(60, gripper=0.5, ee_pos=[0.65, -0.32, -0.058]))
        skill.stage = "lift"
        skill.advance(_obs(96, gripper=0.073, ee_pos=[0.65, -0.32, 0.103]))
        self.assertEqual(skill.stage, "reobserve")
        self.assertEqual(skill.planner_reobserves, 1)

        vantage = self.compute_reobserve_vantage(skill.target)
        # First call at vantage enters settle; second call queries post_reobserve -> retry.
        skill.advance(_obs(114, gripper=0.073, ee_pos=vantage.tolist()))
        self.assertEqual(skill.stage, "reobserve")
        self.assertEqual(skill.reobserve_settle, 1)
        skill.advance(_obs(120, gripper=0.073, ee_pos=vantage.tolist()))
        self.assertEqual(skill.stage, "retry")
        self.assertEqual(skill.planner_retries, 1)
        self.assertEqual(skill.retries, 0)

        # Second lift queries post_retry_lift -> continue.
        skill.stage = "lift"
        skill.advance(_obs(210, gripper=0.255, ee_pos=[0.65, -0.32, 0.103]))
        self.assertEqual(skill.stage, "transfer")
        self.assertEqual(len(skill.planner_trace), 4)

    def test_missing_decision_sets_pending_and_holds(self) -> None:
        skill, _ = self._make_skill([])
        skill.advance(_obs(0, gripper=0.995))
        self.assertIsNotNone(skill.pending_decision)
        self.assertEqual(skill.pending_decision["checkpoint"], "pre_grasp")
        self.assertEqual(skill.stage, "planner_hold")


if __name__ == "__main__":
    unittest.main()
