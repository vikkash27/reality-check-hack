"""Unit tests for the offline Gemini Neon AMP phase planner interface, split guards, and state machine."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from evaluation.gemini_phase_planner.distillation import (
    assert_disjoint_parents,
    build_decision_records,
    write_jsonl,
)
from evaluation.gemini_phase_planner.interface import (
    DecisionStore,
    ObservationPacket,
    PlannerDecision,
    allowed_skills_for,
    assert_public_only,
)

PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "evaluation/gemini_phase_planner/protocol.json"


def _sample_obs(step: int = 0, gripper: float = 0.99, ee_z: float = 0.21) -> dict:
    return {
        "episode_id": "episode",
        "step": step,
        "instruction": "Pick up the bolt and place it in the tray.",
        "images": {"wrist": "w_cur", "left": "l_cur", "right": "r_cur"},
        "goal": {"wrist": "w_goal", "left": "l_goal", "right": "r_goal"},
        "proprio": {
            "joint_pos": [0.0, -1.2, -2.0, -1.3, 1.5, 0.6],
            "joint_vel": [0.0] * 6,
            "gripper": gripper,
            "ee_pos": [0.62, -0.28, ee_z],
            "ee_quat": [0.0, 0.0, 1.0, 0.0],
        },
    }


class InterfaceAndProtocolTests(unittest.TestCase):
    def test_protocol_splits_are_disjoint_and_valid(self) -> None:
        protocol = json.loads(PROTOCOL_PATH.read_text())
        heldout = set(protocol["heldout_eval"]["parents"].keys())
        train = set(protocol["distill_train"]["parents"].keys())
        self.assertGreaterEqual(len(heldout), 4)
        self.assertGreaterEqual(len(train), 2)
        assert_disjoint_parents(train, heldout)
        self.assertTrue(protocol["heldout_eval"]["forbid_training"])
        self.assertFalse(protocol["distill_train"]["forbid_training"])

    def test_public_only_guard_rejects_privileged_keys(self) -> None:
        assert_public_only({"case_id": "CASE_01", "nested": {"gripper": 0.1}})
        for forbidden in ("seed", "condition", "contacts", "part_pose", "ground_truth", "score"):
            with self.assertRaises(ValueError):
                assert_public_only({"ok": 1, "nested": {forbidden: 123}})

    def test_allowed_skills_respect_checkpoints_and_budgets(self) -> None:
        self.assertEqual(
            allowed_skills_for("pre_grasp", retry_count=0, reobserve_count=0),
            ("continue", "safe_hold"),
        )
        self.assertEqual(
            allowed_skills_for("post_lift", retry_count=0, reobserve_count=0),
            ("continue", "reobserve", "retry", "safe_hold"),
        )
        self.assertEqual(
            allowed_skills_for("post_reobserve", retry_count=0, reobserve_count=1),
            ("continue", "retry", "safe_hold"),
        )
        self.assertEqual(
            allowed_skills_for("post_retry_lift", retry_count=1, reobserve_count=1),
            ("continue", "safe_hold"),
        )

    def test_packet_and_decision_store_roundtrip(self) -> None:
        obs = _sample_obs(step=96, gripper=0.073, ee_z=0.103)
        pkt = ObservationPacket.from_wire(
            case_id="CASE_01",
            decision_index=1,
            checkpoint="post_lift",
            obs=obs,
            start_images={"wrist": "w0", "left": "l0", "right": "r0"},
            palm_rise_m=0.155,
            retry_count=0,
            reobserve_count=0,
            allowed_skills=("continue", "reobserve", "retry", "safe_hold"),
        )
        dec = PlannerDecision(
            case_id="CASE_01",
            decision_index=1,
            checkpoint="post_lift",
            skill="reobserve",
            confidence="high",
            observed_evidence="right camera blank grey; gripper 0.073 suggests empty jaws",
            rationale="Move to clean vantage to verify table via wrist and left views before retrying.",
            packet_sha256=pkt.packet_sha256,
            tool_checks={"right_blank": True},
        )
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "decisions.json"
            store = DecisionStore(store_path)
            store.put(dec)
            digest = store.save({"pilot": "test"})
            self.assertEqual(len(digest), 64)
            reloaded = DecisionStore(store_path)
            loaded = reloaded.get(pkt)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.skill, "reobserve")

        bad_skill = PlannerDecision(
            case_id="CASE_01",
            decision_index=1,
            checkpoint="post_lift",
            skill="retry",
            confidence="high",
            observed_evidence="x",
            rationale="y",
            packet_sha256="wrong_hash",
        )
        with self.assertRaises(ValueError):
            bad_skill.validate_against(pkt)

    def test_distillation_blocks_heldout_leakage(self) -> None:
        obs = _sample_obs(step=0)
        pkt = ObservationPacket.from_wire(
            case_id="CASE_01",
            decision_index=0,
            checkpoint="pre_grasp",
            obs=obs,
            start_images=obs["images"],
            palm_rise_m=None,
            retry_count=0,
            reobserve_count=0,
            allowed_skills=("continue", "safe_hold"),
        )
        dec = PlannerDecision(
            case_id="CASE_01",
            decision_index=0,
            checkpoint="pre_grasp",
            skill="continue",
            confidence="high",
            observed_evidence="bolt visible on table, absent in tray",
            rationale="Start geometric pickup.",
            packet_sha256=pkt.packet_sha256,
        )
        ep = {
            "seed": 984100,
            "room": "office",
            "condition": "clean",
            "success": True,
            "end": "done",
            "score": 98.5,
            "steps": 240,
            "wrong_parts_touched": [],
            "wrong_parts_moved": [],
            "protective_stop": None,
            "final_planner_skill": "continue",
            "planner_trace": [{"packet": pkt.to_dict(), "decision": dec.to_dict()}],
        }
        with self.assertRaises(ValueError):
            build_decision_records(
                [ep],
                split="heldout_eval",
                allow_for_training=True,
                heldout_parent_ids=["984100"],
                protocol_sha256="p",
                decisions_sha256="d",
            )
        with self.assertRaises(ValueError):
            build_decision_records(
                [ep],
                split="distill_train",
                allow_for_training=True,
                heldout_parent_ids=["984100"],
                protocol_sha256="p",
                decisions_sha256="d",
            )
        eval_recs = build_decision_records(
            [ep],
            split="heldout_eval",
            allow_for_training=False,
            heldout_parent_ids=["984100"],
            protocol_sha256="p",
            decisions_sha256="d",
        )
        self.assertEqual(len(eval_recs), 1)
        self.assertFalse(eval_recs[0]["allow_for_training"])
        self.assertEqual(eval_recs[0]["parent_id"], "bolt_to_tray:984100")
        self.assertTrue(eval_recs[0]["verified_for_distillation"])

        train_ep = dict(ep, seed=984504)
        train_recs = build_decision_records(
            [train_ep],
            split="distill_train",
            allow_for_training=True,
            heldout_parent_ids=["984100"],
            protocol_sha256="p",
            decisions_sha256="d",
        )
        self.assertTrue(train_recs[0]["allow_for_training"])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "train.jsonl"
            sha = write_jsonl(train_recs, out)
            self.assertEqual(len(sha), 64)
            lines = out.read_text().strip().splitlines()
            self.assertEqual(len(lines), 1)
            loaded = json.loads(lines[0])
            assert_public_only(loaded["student_input"])


if __name__ == "__main__":
    unittest.main()
