"""Evaluator-only train-split adapter for the seven-value demonstration recorder."""

import os
from collections import deque
from pathlib import Path
from unittest.mock import patch

from .coverage import file_hashes, object_hash, sha, verify_pack
from .exact_pose_diagnostic import ExactObservationController, ExactScene, setup


def teacher_identity(source):
    identity = {
        "source_sha256": file_hashes(Path(source), "*.py"),
        "adapter_sha256": {
            name: sha(Path(__file__).with_name(name))
            for name in ("training_exact_teacher.py", "exact_pose_diagnostic.py")
        },
    }
    return {**identity, "fingerprint_sha256": object_hash(identity)}


class ExactTrainingTeacher:
    """Flatten the real generic controller's guarded chunks for F's train recorder."""

    def __init__(self, env, parent, *, bundle, pack, source, source_sha256):
        from data_pipeline.modular_coverage.selection import training_parents

        if os.environ.get("RC_SAFETY_STOP") != "enforce":
            raise ValueError(
                "Enable organiser protective stops before demonstration collection"
            )
        bundle, pack, source = (
            Path(value).resolve() for value in (bundle, pack, source)
        )
        engine = pack / "engine"
        if (
            parent["split"] != "train_v1"
            or parent["pack_relative_path"] != "packs/train_v1"
        ):
            raise ValueError(
                "Exact demonstration teacher requires an authored train_v1 parent"
            )
        expected = training_parents(
            bundle,
            engine,
            parent["task_id"],
            parent["profile"],
            1,
            parent["raw_seed_offset"],
        )[0]
        if parent != expected:
            raise ValueError(
                "Training parent differs from the immutable selector result"
            )
        if (env.task.task_id, env.episode.seed, env.episode.room) != (
            parent["task_id"],
            parent["seed"],
            parent["room"],
        ):
            raise ValueError("Simulation reset is not the selected train_v1 parent")
        import json

        pack_data = json.loads(
            (bundle / "packs/train_v1/ours_coverage.json").read_text()
        )
        specification = next(
            row for row in pack_data["tasks"] if row["task_id"] == parent["task_id"]
        )
        if env.spec.sentence() not in specification["instructions"]:
            raise ValueError(
                "Simulation instruction falls outside the train_v1 phrase bank"
            )
        verify_pack(engine, bundle)
        self.identity = teacher_identity(source)
        if self.identity["source_sha256"] != source_sha256:
            raise ValueError("Teacher runtime source does not match the frozen handoff")
        setup(source, pack)
        from evaluation.challengers.modular_scripted import (
            generic_policy,
            generic_skills,
            goal_assignment,
        )
        from rc_engine import schema
        from rc_runner import motion

        if not Path(generic_policy.__file__).resolve().is_relative_to(source):
            raise ValueError("Use a fresh process for each distinct teacher source")

        self.env, self.parent, self.schema, self.motion = env, parent, schema, motion
        self.module, self.skills = generic_policy, generic_skills
        self.scene = ExactScene(env, generic_skills, goal_assignment)
        self.driver = ExactObservationController(generic_policy)
        self.plan = self.scene.plan()
        self.pending = deque()
        self.expected_step = env.step_count
        self.phase = "observe"

    def _refresh(self, step):
        scene, driver, skills = self.scene, self.driver, self.skills
        skill = getattr(driver.policy, "skill", None)
        scene.stage = skill.stage if skill else "observe"
        scene.current_active = getattr(driver.policy, "active", None)
        raw = self.env._obs()
        observation = {
            "episode_id": self.parent["parent_id"],
            "step": step,
            "instruction": self.env.spec.sentence(),
            "proprio": self.schema.encode_proprio(raw),
        }
        views = scene.views()
        with (
            patch.object(
                skills,
                "_observe",
                side_effect=lambda _v, _r, _p, name, _prior: scene.pose(name),
            ),
            patch.object(skills, "_camera", side_effect=scene.camera),
            patch.object(skills, "_find", side_effect=scene.find),
            patch.object(
                skills,
                "_bolt_pose",
                side_effect=lambda name, _prior, _matches: scene.pose(name),
            ),
            patch.object(
                self.module,
                "_standing",
                side_effect=lambda part, name: (
                    name.startswith("bolt") and part.axis[2] < -0.90
                ),
            ),
        ):
            packet = driver.act(
                observation,
                current_views=views,
                goal_views=views,
                current_parts=scene.part_map(self.env.data),
                goal_parts=scene.goal_parts,
                fixture_to_base=(scene.rotation, scene.translation),
                exact_plan=self.plan,
            )
        try:
            packet, _, _ = self.motion.clamp_action(packet, self.env.target.tolist())
        except self.motion.MotionViolation:
            packet = {
                "type": "joint_delta",
                "values": [0.0] * 6,
                "gripper": float(raw.gripper),
            }
        self.pending.extend(self.schema.parse_action(packet))
        self.phase = driver.diagnostics()["phase"]

    def act(self, step):
        """Return exactly one finite six-joint increment and gripper opening."""
        if step != self.expected_step or step != self.env.step_count:
            raise ValueError(
                "Teacher requires each requested physics step to be applied exactly once"
            )
        if not self.pending:
            self._refresh(step)
        action = self.pending.popleft()
        self.expected_step += 1
        return (*action.values, float(action.gripper)), self.phase
