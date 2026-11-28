"""Catalog tests need only Python. Native regressions use the supplied practice engine."""

import importlib.util
import os
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from data_pipeline.transfer_world.catalog import FAMILIES, cases, layout

from data_pipeline.sim.engine import DEFAULT_ENGINE_DIR

ENGINE = Path(os.environ.get("RC_ENGINE_DIR", DEFAULT_ENGINE_DIR))
NATIVE = (ENGINE / "rc_engine/tasks/tabletop.py").exists() and importlib.util.find_spec(
    "mujoco"
) is not None


def pick(family, feasible=True, variant=0):
    return [c for c in cases() if c.family == family and c.feasible == feasible][variant]


class CatalogTests(unittest.TestCase):
    def test_whole_family_and_shape_holdouts(self):
        bank = cases()
        self.assertEqual(len(bank), 312)
        self.assertEqual(len(bank), len({c.seed for c in bank}))
        self.assertEqual(len(bank), len({c.case_id for c in bank}))
        seen = {}
        for split, families in FAMILIES.items():
            for family, shapes in families.items():
                for key in (family, *shapes):
                    self.assertEqual(seen.setdefault(key, split), split)
        self.assertEqual(sum(not c.feasible for c in bank), 12)
        self.assertTrue(all(c.source == "team" for c in bank if c.split != "development"))

    def test_populated_distinct_layouts(self):
        c = pick("wrong_bin_recovery")
        self.assertEqual(asdict(layout(c)), asdict(layout(c)))
        self.assertNotEqual(asdict(layout(c)), asdict(layout(pick("wrong_bin_recovery", variant=1))))
        self.assertEqual(layout(c).fixtures[-1].xy, layout(c).items[0].position[:2])


@unittest.skipUnless(NATIVE, "requires installed participant engine and MuJoCo")
class NativeTests(unittest.TestCase):
    def world(self, family, feasible=True):
        from data_pipeline.transfer_world import TransferWorld

        w = TransferWorld(pick(family, feasible), ENGINE, width=160, height=90)
        self.addCleanup(w.close)
        w.reset()
        return w

    def test_action_reproducibility_and_atomic_rejection(self):
        import numpy as np

        w = self.world("bin_drop")
        start = w.target.copy()
        bad = [0.0, 0.0, 0.0, 0.0, 0.0, float("nan"), 0.5]
        with self.assertRaises(ValueError):
            w.step(bad)
        self.assertEqual(w.steps, 0)
        self.assertEqual(w.applied_rows, [])
        np.testing.assert_array_equal(w.target, start)
        delta = [0.019, 0, 0, 0, 0, 0, 0.3]
        for _ in range(2):
            w.step(delta)
        self.assertAlmostEqual(w.target[0] - start[0], 0.038)
        state = w.data.qpos.copy()
        w.reset()
        for _ in range(2):
            w.step(delta)
        np.testing.assert_array_equal(state, w.data.qpos)

    def test_protective_stop_finishes_one_row_and_rejects_the_tail(self):
        import numpy as np

        # These commands are exercised exclusively in the two native MuJoCo scenes.
        for family in ("bin_drop", "bolt_to_tray"):
            with self.subTest(family=family):
                w = self.world(family)
                start_time = w.data.time
                command = [0.08, 0.05, -0.05, 0.05, 0, 0, 1.2]
                for _ in range(60):
                    before = w.target.copy()
                    score = w.step(command)
                    np.testing.assert_array_equal(w.applied_rows[-1], [*(w.target - before), 1.0])
                    if score["done"]:
                        break
                self.assertTrue(score["done"])
                self.assertFalse(score["success"])
                self.assertEqual(score["end_reason"], "protective_stop")
                self.assertEqual(score["protective_stop"]["step"], w.steps)
                self.assertEqual(len(w.applied_rows), w.steps)
                self.assertAlmostEqual(w.data.time - start_time, w.steps * 0.05)
                if w._pack:
                    self.assertEqual(score["protective_stop"], w._pack.protective_stop)
                self.assertIn(score["protective_stop"]["limit"], {"plane:right", "joint:J3"})
                arrays = (w.data.qpos, w.data.qvel, w.data.ctrl, w.target)
                snapshot = [a.copy() for a in arrays]
                rows, stopped_at = w.applied_rows.copy(), w.data.time
                with self.assertRaisesRegex(RuntimeError, "reset"):
                    w.step(command)
                for a, previous in zip(arrays, snapshot):
                    np.testing.assert_array_equal(a, previous)
                self.assertEqual((w.applied_rows, w.data.time, w.score()), (rows, stopped_at, score))
                w.reset()
                self.assertEqual(w.applied_rows, [])
                self.assertFalse(w.step([0] * 6 + [1])["done"])

    def test_capture_retains_protective_stop_as_failed_demonstration(self):
        from unittest.mock import patch

        import numpy as np
        from data_pipeline.transfer_teacher.capture import trial

        world = self.world("bin_drop")
        command = np.array([0.05, 0.05, -0.05, 0.05, 0, 0, 1.0])
        with patch("data_pipeline.transfer_teacher.capture.Sequence") as teacher:
            teacher.return_value.action.return_value = (command, "item0.approach")
            outcome, trace = trial(world, world.mj, 60)
        self.assertFalse(outcome["accepted"])
        self.assertEqual(outcome["world_score"]["end_reason"], "protective_stop")
        self.assertEqual(len(trace["action"]), outcome["world_score"]["protective_stop"]["step"])
        np.testing.assert_array_equal(trace["action"], world.applied_rows)

    def test_team_checks_transient_and_refreshed_violations(self):
        w = self.world("bin_drop")
        for sample in (3, 11):  # ten physics substeps, then the refreshed end state
            with self.subTest(sample=sample):
                w.reset()
                t = w.data.time
                responses = [None] * (sample - 1) + [("speed:tcp", 0.6126)]
                with patch.object(w._box, "check", side_effect=responses) as check:
                    score = w.step([0] * 6 + [1])
                self.assertEqual(check.call_count, sample)
                self.assertEqual(score["protective_stop"], {"limit": "speed:tcp", "value": 0.613, "step": 1})
                self.assertAlmostEqual(w.data.time - t, 0.05)

    def test_pack_honors_shorter_engine_horizon(self):
        w = self.world("bolt_to_tray")
        w._pack.max_steps = 1
        score = w.step([0] * 6 + [1])
        self.assertEqual(score["end_reason"], "step_limit")
        self.assertTrue(score["done"])
        self.assertNotIn("protective_stop", score)
        with self.assertRaisesRegex(RuntimeError, "reset"):
            w.step([0] * 6 + [1])

    def test_policy_observations_export_and_cached_goal(self):
        import numpy as np
        from PIL import Image

        w = self.world("platform_place")
        obs = w.observe()
        self.assertEqual(set(obs), {"images", "goal", "instruction", "proprio"})
        self.assertEqual(set(obs["proprio"]), {"joint_pos", "joint_vel", "gripper", "ee_pos", "ee_quat"})
        self.assertEqual(list(obs["images"]), ["wrist", "left", "right"])
        goal = obs["goal"]["wrist"].copy()
        obs["goal"]["wrist"][:] = 0
        w.step([0.014, 0, 0, 0, 0, 0, 1])
        np.testing.assert_array_equal(w.observe()["goal"]["wrist"], goal)
        with TemporaryDirectory() as directory:
            w.export_views(directory)
            self.assertEqual(len(list(Path(directory).glob("*.jpg"))), 6)
            with Image.open(Path(directory) / "wrist.jpg") as im:
                self.assertEqual(im.size, (160, 90))

    def test_ordered_second_must_leave_and_return(self):
        import numpy as np

        w = self.world("ordered_pair")
        a, b = w.teacher_scene()["goals"]

        def move(g, pose):
            j = w.data.joint(g["object"] + "_free")
            j.qpos[:] = pose
            j.qvel[:] = 0.0
            for _ in range(10):
                if w.step([0] * 6 + [1])["done"]:
                    break

        def reference(g):
            return w.goal_data.joint(g["object"] + "_free").qpos.copy()

        initial = w.data.joint(b["object"] + "_free").qpos.copy()
        move(b, reference(b))
        move(a, reference(a))
        self.assertFalse(w.score()["success"])
        move(b, initial)
        move(b, reference(b))
        self.assertTrue(w.score()["success"])
        np.testing.assert_allclose(w.target, w._home)

    def test_wrong_part_and_anchored_target(self):
        w = self.world("size_selection")
        goal = w.teacher_scene()["goals"][0]
        decoy = w.data.joint("item1_free")
        decoy.qpos[:3] = goal["target"]
        decoy.qvel[:] = 0
        for _ in range(15):
            w.step([0] * 6 + [1])
        self.assertFalse(w.score()["success"])
        self.assertFalse(w.score()["decoys_clear"])
        anchored = self.world("bin_drop", False)
        self.assertGreaterEqual(int(anchored.model.body("item0").mocapid[0]), 0)
        self.assertGreater(
            abs(anchored.data.body("item0").xpos[1] - anchored.goal_data.body("item0").xpos[1]), 0.1
        )

    def test_public_engine_delegation(self):
        w = self.world("bolt_to_tray")
        w.step([0] * 6 + [1])
        self.assertEqual(w.data.time, w._pack.data.time)
        self.assertEqual(w.score()["placed"], w._pack.evaluate().counted)
        self.assertTrue(w.teacher_scene()["goals"])
        self.assertEqual(w.render()["wrist"].shape, (90, 160, 3))
