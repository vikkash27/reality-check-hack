import functools
import gzip
import json
import operator
import tempfile
import unittest
from pathlib import Path

from .common import PROTOCOL, acquired, cases, digest, encoded
from .dataset import pair_packets
from .model import fit, probability
from .student import Verify


class Fake:
    def advance(self, obs):
        self.stage = self.next_stage
        return "same chunk"


class Probe(Verify, Fake):
    pass


class PilotTests(unittest.TestCase):
    def test_splits(self):
        groups = list(PROTOCOL["parents"].values())
        self.assertEqual(
            len(set(functools.reduce(operator.iadd, groups, []))), sum(map(len, groups))
        )
        for split, seeds in PROTOCOL["parents"].items():
            self.assertEqual({c[0] for c in cases(split)}, set(seeds))
            self.assertEqual(len(list(cases(split))), 4 * len(seeds))

    def test_raised_requested_contact_required(self):
        self.assertFalse(acquired({"washer"}, "bolt", 0.12))
        self.assertFalse(acquired({"bolt"}, "bolt", 0.001))
        self.assertTrue(acquired({"bolt"}, "bolt", 0.05))

    def test_learning_and_serialization(self):
        model = fit([[0.07], [0.09], [0.26], [0.28]], [0, 0, 1, 1])
        model = json.loads(encoded(model))
        self.assertLess(probability(model, [0.08]), 0.5)
        self.assertGreater(probability(model, [0.27]), 0.5)

    def test_retry_cap_includes_native_paths(self):
        p = Probe()
        p.stage = "detect"
        p.next_stage = "retry"
        p.advance({})
        self.assertEqual(p.stage, "retry")
        p.stage = "descend"
        p.advance({})
        self.assertEqual(p.stage, "recovery_hold")
        self.assertTrue(
            all(action["values"] == [0.0] * 6 for action in p.advance({})["actions"])
        )

    def test_pair_integrity_and_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            base = {"goal": {}, "instruction": "tray", "episode_id": "episode"}
            wire = encoded({"pre": dict(base, step=5), "post": dict(base, step=10)})
            key = digest(wire)
            file = folder / (key + ".json.gz")
            file.write_bytes(gzip.compress(wire))
            record = {"pair_sha256": key, "pre_step": 5, "post_step": 10}
            self.assertEqual(pair_packets(folder, record)[1]["step"], 10)
            with self.assertRaisesRegex(ValueError, "ordered"):
                pair_packets(folder, dict(record, post_step=9))
            file.write_bytes(gzip.compress(b"{}"))
            with self.assertRaisesRegex(ValueError, "checksum"):
                pair_packets(folder, record)


if __name__ == "__main__":
    unittest.main()
