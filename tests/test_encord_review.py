import json
from pathlib import Path
import unittest

from evaluation.encord_review.pack import intervals

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "evaluation/encord_review"


class EncordPacketTests(unittest.TestCase):
    def test_observation_display_intervals(self):
        packets = [{"step": 0}, {"step": 6}, {"step": 14}]
        self.assertEqual([(p["step"],end) for p,end in intervals(packets,17)], [(0,6),(6,14),(14,17)])
        for bad in ([], [{"step": 1}], [{"step": 0},{"step": 0}], [{"step": 0},{"step": 17}]):
            with self.assertRaises(ValueError):
                list(intervals(bad,17))

    def test_clips_link_to_frozen_episodes_and_comparisons(self):
        clips = {c["clip_id"]:c for c in json.loads((PACKET / "clips.json").read_text())["clips"]}
        self.assertEqual({c["seed"] for c in clips.values()}, {2,3,69,71})
        for identity,c in clips.items():
            peer = clips[c["companion"]]
            self.assertEqual(peer["companion"], identity)
            self.assertEqual(peer["split"], c["split"])
            self.assertNotEqual(peer["success"], c["success"])
            self.assertFalse(c["training_eligible"])
            self.assertEqual(c["review_status"], "pending_human_review")
            archive = ROOT / "evaluation/challengers/fixture/evidence" / c["archived_benchmark"]
            episode = next(e for e in json.loads(archive.read_text())["episodes"] if e["seed"] == c["seed"])
            self.assertEqual(c["action_sha256"], episode["action_sha256"])
            self.assertEqual(c["stream"]["nb_frames"], episode["steps"])
            self.assertTrue(all(c["source_match"].values()))
            for w in c["suggested_windows"]:
                self.assertTrue(0 <= w["start_frame"] <= w["end_frame"] < episode["steps"])

    def test_measured_events_fall_between_actual_observations(self):
        results = json.loads((PACKET / "verification.json").read_text())
        for seed, expected in [("3", [129,484,686]), ("71", [235,473])]:
            row = results[seed]
            self.assertTrue(all(row["score_replay_match"].values()))
            self.assertEqual([x["video_frame"] for x in row["decoded_source_checks"]],expected)
            for x in row["decoded_source_checks"]:
                self.assertLessEqual(x["displayed_source_step"],x["video_frame"])
                self.assertGreater(x["next_packet_step"],x["video_frame"])
                self.assertLess(max(x["decoded_rgb_mae_0_to_255"].values()),6)


if __name__ == "__main__":
    unittest.main()
