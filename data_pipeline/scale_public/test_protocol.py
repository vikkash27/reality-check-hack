"""Exercise identity boundaries without running a simulation or creating any labels."""

import unittest

from .protocol import FAMILIES, QUOTAS, case, hard_cases


class ProtocolTests(unittest.TestCase):
    def test_disjoint_train_and_development_and_cloud_ids(self):
        partitions = []
        for split, ordinals in (
            ("train", range(1280)),
            ("validation", range(50)),
            ("train", range(5000, 5066)),
        ):
            rows = [case(f, i, split) for f in FAMILIES for i in ordinals]
            seeds = {r["seed"] for r in rows}
            self.assertEqual(len(rows), len(seeds))
            self.assertTrue(all(seeds.isdisjoint(other) for other in partitions))
            partitions.append(seeds)
            self.assertTrue(all(r["parent"] == r["scene_group"] for r in rows))
            self.assertTrue(
                all(
                    r["seed"] % 2 == (r["family"] == "washer")
                    for r in rows
                    if r["family"] != "fixture"
                )
            )
        self.assertEqual(sum(QUOTAS.values()), 1000)

    def test_difficult_resets_are_preselected(self):
        available = hard_cases()
        for f in FAMILIES:
            for i, (seed, stress) in enumerate(available[f]):
                row = case(f, 32 + 8 * i)
                self.assertEqual((row["seed"], row["requested_stress"]), (seed, stress))
                self.assertNotIn("requested_stress", case(f, 33 + 8 * i))

    def test_sealed_partition_is_unavailable(self):
        with self.assertRaises(ValueError):
            case("washer", 0, "sealed")


if __name__ == "__main__":
    unittest.main()
