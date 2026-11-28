import copy
import json
import unittest

from evaluation.skill_matrix import MATRIX_CONFIG, compare, groups


class SkillMatrixTests(unittest.TestCase):
    def setUp(self):
        self.matrix = json.loads(MATRIX_CONFIG.read_text())["composition_suite"]
        self.episodes = [
            {"task": task, "room": room, "seed": seed, "success": False, "score": 0.0}
            for room, tasks, seeds in groups(self.matrix, "screen") for task in tasks for seed in seeds
        ]
        self.run = dict(protocol="team-composition-v1", mode="screen", max_steps=None, status="finished",
                        pack_revision="pack", task_pack_sha256="digest", engine={"scorer": "engine-v2"},
                        weights_revision="baseline", episodes=self.episodes)

    def test_full_matrix_has_distinct_protected_cases(self):
        cases = {(task, room, seed) for room, tasks, seeds in groups(self.matrix, "full")
                 for task in tasks for seed in seeds}
        self.assertEqual(len(cases), self.matrix["target_episodes"])
        self.assertTrue(all(30000 <= seed < 40000 for _, _, seed in cases))

    def test_pairs_by_case_and_reports_lost_and_gained_completions(self):
        self.episodes[0].update(success=True, score=80.0)
        candidate = copy.deepcopy(self.run)
        candidate["episodes"].reverse()
        candidate["episodes"][0].update(success=True, score=77.0)
        candidate["episodes"][-1].update(success=False, score=1.0)
        changes = compare(self.run, candidate)["tasks"]
        self.assertEqual(changes[self.episodes[0]["task"]]["mean_score_change"], -79.0)
        self.assertEqual(len(changes[self.episodes[0]["task"]]["lost"]), 1)
        self.assertEqual(len(changes[self.episodes[-1]["task"]]["gained"]), 1)

    def test_rejects_missing_case_or_smoke_protocol(self):
        candidate = copy.deepcopy(self.run)
        candidate["episodes"].pop()
        with self.assertRaises(ValueError):
            compare(self.run, candidate)
        with self.assertRaises(ValueError):
            compare(dict(self.run, mode="smoke", max_steps=16), self.run)
