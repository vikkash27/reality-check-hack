import json
from pathlib import Path
import re
from unittest import TestCase
from unittest.mock import Mock

from evaluation.challengers.hybrid.planner import parse_plan, plan_instruction
from evaluation.challengers.hybrid.policy import HybridPolicy, hold


ROOT = Path(__file__).resolve().parents[1]


class PlannerTests(TestCase):
    def test_each_public_phrasing(self):
        rules = (ROOT / "docs/competition/contestants/RULES.md").read_text()
        pool = rules.split("## Public instruction pools")[1]
        phrases = re.findall(r"^- (.+)$", pool, re.MULTILINE)
        self.assertEqual(len(phrases), 25)
        for instruction in phrases:
            with self.subTest(instruction=instruction):
                skills = plan_instruction(instruction).as_dict()["skills"]
                if "hole" in instruction:
                    self.assertEqual(set(skills), {"smaller_bolt_to_hole", "nut_to_pocket"})
                    self.assertEqual(skills[0] == "nut_to_pocket", instruction.index("nut") < instruction.index("bolt"))
                else:
                    self.assertEqual(skills, ["washer_to_tray" if "washer" in instruction else "bolt_to_tray"])

    def test_ambiguous_and_negative_cases(self):
        for text in ("Do not put the bolt in the tray.", "Put the bolt in the tray and pick up the nut.",
                     "Put the part nearest the tray into its hole.", "Move the part on the left into the tray.",
                     "Transfer the bolt from the tray.", "Put the shorter bolt in the tray."):
            self.assertEqual(plan_instruction(text).skills, ())

    def test_schema_rejects_unknown_fields_and_compositions(self):
        for bad in ({"skills": [], "code": "move()"}, {"skills": "bolt_to_tray"}, {"skills": [1]},
                    {"skills": ["bolt_to_tray", "washer_to_tray"]}, {"skills": ["joint_delta"]}):
            with self.assertRaises(ValueError):
                parse_plan(bad)
        self.assertEqual(parse_plan({"skills": []}).as_dict(), {"skills": []})


class PolicyTests(TestCase):
    def setUp(self):
        self.policy = HybridPolicy()
        self.policy.episode = None
        self.policy.executor = Mock(stage="approach")
        self.policy.executor.act.return_value = hold(0.3)
        self.policy.replay = None
        self.obs = dict(episode_id="one", step=0, instruction="Put the washer in the tray.",
                        goal={k: k for k in ("wrist", "left", "right")}, images={}, proprio={"gripper": 1.},
                        task_id="opaque", seed="private", simulator_state={"private": True})

    def test_only_public_data_and_exact_action_on_duplicate(self):
        self.policy.replay = {self.obs["instruction"]: {"skills": ["washer_to_tray"]}}
        with self.subTest():
            first = self.policy.act(self.obs)
            self.policy.act(self.obs | {"step": 16})
            self.assertEqual(first, self.policy.act(self.obs))
            self.assertEqual(self.policy.executor.act.call_count, 2)
            public, = self.policy.executor.act.call_args.args
            self.assertEqual(set(public), {"episode_id", "step", "instruction", "goal", "images", "proprio"})

    def test_changed_goal_holds_preserving_gripper_and_new_episode_resets(self):
        self.policy.act(self.obs)
        new_goal = self.obs["goal"] | {"left": "changed"}
        action = self.policy.act(self.obs | {"step": 16, "goal": new_goal})
        self.assertEqual(action, hold(.3))
        self.assertEqual(self.policy.diagnostics()["reason"], "episode_context_changed")
        self.policy.act(self.obs | {"step": 32})
        self.assertEqual(self.policy.executor.act.call_count, 1)
        self.policy.act(self.obs | {"episode_id": "two"})
        self.assertEqual(self.policy.executor.act.call_count, 2)

    def test_replay_does_not_guess_and_rejects_object_substitution(self):
        for replay, reason in (({}, "missing_replay_instruction"),
                               ({self.obs["instruction"]: {"skills": ["bolt_to_tray"]}}, "instruction_plan_mismatch"),
                               ({self.obs["instruction"]: {"skills": []}}, "planner_abstained"),
                               ({self.obs["instruction"]: {"joint_delta": []}}, "invalid_replay_plan")):
            self.policy.replay = replay
            self.policy.act(self.obs | {"episode_id": reason})
            self.assertEqual(self.policy.reason, reason)
        self.policy.executor.act.assert_not_called()

    def test_fixture_never_partially_executes(self):
        self.policy.act(self.obs | {"instruction": "Seat the smaller bolt in its matching hole and the nut in its matching hex pocket."})
        self.assertEqual(self.policy.reason, "executor_unavailable")
        self.policy.executor.act.assert_not_called()

    def test_terminal_executor_still_opens_gripper(self):
        self.policy.executor.stage = "missing"
        self.policy.act(self.obs)
        self.policy.executor.act.return_value = hold(1.)
        self.assertEqual(self.policy.act(self.obs | {"step": 16}), hold(1.))
        self.assertEqual(self.policy.diagnostics()["reason"], "target_missing_or_retries_exhausted")

    def test_unconfirmed_release_is_not_reported_as_task_completion(self):
        self.policy.executor.stage = "finished"
        self.policy.act(self.obs)
        self.assertFalse(self.policy.diagnostics()["release_observed"])
        self.assertEqual(self.policy.diagnostics()["reason"], "placement_unverified")
