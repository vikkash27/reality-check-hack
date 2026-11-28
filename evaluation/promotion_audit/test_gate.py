import unittest

import numpy as np

from .gate import compare, gate, outcome


def arm(placed, scores, actions="a", resets=None):
    return [dict(case=i, reset=(resets or {}).get(i, f"r{i}"), placed=p, score=s, action=f"{actions}{i}", stop=None)
            for i, (p, s) in enumerate(zip(placed, scores))]


class Gate(unittest.TestCase):
    def setUp(self):
        # Published DEX-12 washer shape: RGB 12/12, FLUX 11/12, zero 11/12 missing a different case.
        self.rgb = arm([True] * 12, [97.0] * 12, "r")
        self.flux = arm([True] * 3 + [False] + [True] * 8, [100.0] * 3 + [3.8] + [96.0] * 8, "f")
        self.zero = arm([True] * 8 + [False] + [True] * 3, [95.0] * 8 + [3.9] + [95.0] * 3, "z")
        self.stock = arm([True, False] * 6, [95.0, 4.0] * 6, "s")

    def test_rgb_12_flux_11_zero_11(self):
        r = gate(self.flux, self.stock, {"rgb": self.rgb}, {"zero": self.zero})
        self.assertFalse(r["promote"])
        self.assertEqual(r["vs"]["rgb"]["outcome"], -1)
        self.assertEqual(r["vs"]["zero"]["outcome"], 0)
        self.assertEqual((r["vs"]["zero"]["placement_wins"], r["vs"]["zero"]["placement_losses"]), (1, 1))
        self.assertEqual(r["vs"]["incumbent"]["outcome"], 1)

    def test_ceiling_still_separates_by_within_case_score(self):
        better = arm([True] * 12, [100.0] * 12, "b")
        c = compare(better, self.rgb)
        self.assertEqual(c["placed"], (12, 12))
        self.assertEqual(outcome(c), 1)
        self.assertEqual(outcome(compare(self.rgb, better)), -1)

    def test_identical_actions_are_not_causal_evidence(self):
        same = [dict(r) for r in self.flux]
        r = gate(self.flux, self.stock, causal={"zero": same})
        self.assertIn("zero: identical executed actions, no causal evidence", r["reasons"])

    def test_one_case_count_gain_is_not_promotable(self):
        c = compare(self.rgb, self.flux)
        self.assertEqual(c["placed"], (12, 11))
        self.assertEqual(outcome(c), 0)

    def test_unpaired_resets_rejected(self):
        with self.assertRaises(ValueError):
            compare(self.flux, arm([True] * 12, [97.0] * 12, "x", resets={3: "other"}))


class WasherControlRepro(unittest.TestCase):
    """public_washer_correction/head.py standardizes inside predict(), so mode='zero' feeds
    (0 - mean)/scale, not the training-mean point. With non-zero-mean features the zero
    control is an off-distribution extrapolation, not 'no visual information'."""

    def test_raw_zero_differs_from_train_mean_feature(self):
        rng = np.random.default_rng(0)
        n, d = 34, 1440
        feats = rng.normal(2.0, 0.3, (n, d))
        x = np.c_[feats, rng.normal(0, 1, (n, 3))]
        mean, scale = x.mean(0), x.std(0)
        scale[:d] = np.maximum(scale[:d], np.median(scale[:d]) * .1 + 1e-6) * np.sqrt(d)
        scale[d:] = np.maximum(scale[d:], .02) * 5
        z = (x - mean) / scale
        labels = rng.normal(0, .01, (n, 2))
        bias = labels.mean(0)
        coef = z.T @ np.linalg.solve(z @ z.T + .12 * np.eye(n), labels - bias)
        state = x[0, d:]
        predict = lambda f: ((np.r_[f, state] - mean) / scale) @ coef + bias
        at_mean, at_zero = predict(mean[:d]), predict(np.zeros(d))
        self.assertGreater(np.linalg.norm(at_zero - at_mean), 0.001)


if __name__ == "__main__":
    unittest.main()
