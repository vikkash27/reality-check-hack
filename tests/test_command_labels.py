"""Proxy event-command labels (DATA-01); standard library only."""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import unittest

from data_pipeline import command_labels as cl

ROOT = Path(__file__).resolve().parents[1]


def walk(n: int, step: float, seed: int = 0, gripper: float = 0.8) -> list[list[float]]:
    rng = random.Random(seed)
    q, rows = list(cl.HOME_Q), []
    for _ in range(n):
        q = [v + rng.uniform(-step, step) for v in q]
        rows.append(q + [gripper])
    return rows


class ProxyIncrementTests(unittest.TestCase):
    def test_unclamped_increments_replay_to_the_absolute_rows(self):
        actions = walk(200, 0.03)
        increments = cl.proxy_increments(actions)
        targets, limits = cl.replay_from_home(increments)
        self.assertFalse(any(any(x.values()) for x in limits))
        for target, action in zip(targets, actions):
            self.assertLess(max(abs(a - b) for a, b in zip(target, action[:6])), 1e-9)
        self.assertEqual([r[6] for r in increments], [a[6] for a in actions])

    def test_first_row_is_relative_to_home(self):
        action = [h + 0.01 for h in cl.HOME_Q] + [1.0]
        row = cl.proxy_increments([action])[0]
        self.assertTrue(all(abs(v - 0.01) < 1e-12 for v in row[:6]))
        self.assertEqual(row[6], 1.0)

    def test_oversized_row_is_flagged_not_rewritten_and_replay_drifts(self):
        actions = [list(cl.HOME_Q) + [0.8] for _ in range(5)]
        for t in range(2, 5):
            actions[t][0] += 0.08
        increments = cl.proxy_increments(actions)
        self.assertAlmostEqual(increments[2][0], 0.08)
        flags = cl.transition_flags(actions, actions[0])
        self.assertEqual([sorted(f) for f in flags], [[], [], [cl.FLAG_JOINT_STEP_CLAMP], [], []])
        targets, limits = cl.replay_from_home(increments)
        self.assertTrue(limits[2][cl.FLAG_JOINT_STEP_CLAMP])
        self.assertAlmostEqual(targets[-1][0] - actions[-1][0], -0.03)

    def test_target_limit_is_flagged(self):
        near = list(cl.HOME_Q)
        near[2] = cl.JOINT_TARGET_LIMITS[2][1] - 0.01
        over = list(near)
        over[2] += 0.03
        new, applied, limited = cl.apply_event_boundary(near, [0, 0, 0.03, 0, 0, 0])
        self.assertTrue(limited[cl.FLAG_TARGET_LIMIT])
        self.assertAlmostEqual(new[2], cl.JOINT_TARGET_LIMITS[2][1])
        self.assertAlmostEqual(applied[2], 0.01)

    def test_speed_scale_flags_and_scales_whole_step(self):
        def half(start, dq):
            return 0.5

        new, applied, limited = cl.apply_event_boundary(cl.HOME_Q, [0.04, -0.02, 0, 0, 0, 0], half)
        self.assertTrue(limited[cl.FLAG_SPEED_SCALED])
        self.assertAlmostEqual(applied[0], 0.02)
        self.assertAlmostEqual(applied[1], -0.01)
        actions = walk(10, 0.01)
        flags = cl.transition_flags(actions, actions[0], speed_scale=half)
        self.assertTrue(all(cl.FLAG_SPEED_SCALED in f for f in flags))

    def test_off_home_start_flags_only_the_first_row(self):
        actions = walk(20, 0.01)
        offset = [[a + 0.3 for a in row[:6]] + [row[6]] for row in actions]
        state0 = offset[0]
        flags = cl.transition_flags(offset, state0)
        self.assertIn(cl.FLAG_UNDEFINED_INITIAL_TARGET, flags[0])
        self.assertTrue(all(not f for f in flags[1:]))
        self.assertFalse(cl.starts_at_home(state0))
        self.assertTrue(cl.starts_at_home(list(cl.HOME_Q) + [0.8]))

    def test_gripper_nonfinite_and_timestamp_flags(self):
        actions = walk(4, 0.01)
        actions[1][6] = 1.2
        actions[2][3] = math.nan
        stamps = [0.0, 0.05, 0.10, 0.20]
        flags = cl.transition_flags(actions, actions[0], stamps)
        self.assertIn(cl.FLAG_GRIPPER_RANGE, flags[1])
        self.assertIn(cl.FLAG_NONFINITE, flags[2])
        self.assertIn(cl.FLAG_TIMESTAMP_GAP, flags[3])

    def test_idle_rows(self):
        self.assertTrue(cl.is_idle([0, 0, 0, 0, 0, 0, 0.8], 0.8))
        self.assertFalse(cl.is_idle([0, 0, 0, 0, 0, 0, 0.0], 0.8))
        self.assertFalse(cl.is_idle([0.001, 0, 0, 0, 0, 0, 0.8], 0.8))

    def test_chunk_starts_skip_windows_with_excluded_rows_but_allow_tail_padding(self):
        usable = [True, True, False, True, True, True]
        self.assertEqual(cl.chunk_starts(usable, 2), [0, 3, 4, 5])
        self.assertEqual(cl.chunk_starts(usable, 1), [0, 1, 3, 4, 5])
        with self.assertRaises(ValueError):
            cl.chunk_starts(usable, 0)


class ContractConfigTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "configs/data/command_labels_v1.json").read_text())

    def test_config_matches_module(self):
        self.assertEqual(self.config["contract_id"], cl.CONTRACT_ID)
        self.assertEqual(tuple(self.config["label_row"]["home_q"]), cl.HOME_Q)
        self.assertEqual(self.config["label_row"]["control_dt_s"], cl.CONTROL_DT)
        listed = {item.split(":")[0] for item in self.config["usable_row_rule"]["exclude_row_if"]}
        self.assertEqual(listed, set(cl.EXCLUDING_FLAGS))

    def test_constants_match_participant_api(self):
        api = (ROOT / "docs/competition/docs/api.md").read_text()
        self.assertIn("[-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307]", api)
        self.assertIn("±0.05 rad per 50 ms", api)
        self.assertIn("±2.792526803190927 radians", api)
        self.assertIn("±6.28319 radians", api)


if __name__ == "__main__":
    unittest.main()
