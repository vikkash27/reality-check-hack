import copy
import json
import unittest
from pathlib import Path

from panel import specification
from score import exact_interval, paired_interval, validate

HERE = Path(__file__).resolve().parent


class ProxyTests(unittest.TestCase):
    def test_goal_siblings_change_only_destination(self):
        parent = {
            "family": "goal",
            "index": 2,
            "xy": [[0.7, -0.11], [0.8, -0.2], [0.65, -0.3]],
        }
        a, b = [specification(parent, v) for v in (0, 1)]
        self.assertNotEqual(a.pop("goals"), b.pop("goals"))
        self.assertEqual(a, b)

    def test_uncertainty_counts_parents(self):
        self.assertAlmostEqual(exact_interval(0, 4)[1], 1 - 0.025**0.25)
        self.assertEqual(paired_interval([0, 0, 0, 0]), [0, 0])
        self.assertEqual(paired_interval([1, 1, 1, 1]), [1, 1])

    def test_terminal_evidence(self):
        rows = [
            json.loads(s)
            for s in (HERE / "evidence/episodes.jsonl").read_text().splitlines()
        ]
        parents = json.loads((HERE / "commitments.json").read_text())["A"][
            "parent_commitments"
        ]
        validate(rows, parents)
        with self.assertRaises(ValueError):
            validate(rows[:-1], parents)
        with self.assertRaises(ValueError):
            validate(rows + [rows[0]], parents)
        broken = copy.deepcopy(rows)
        broken[0]["reset"]["images"]["left"] = "0" * 64
        with self.assertRaises(ValueError):
            validate(broken, parents)


if __name__ == "__main__":
    unittest.main()
