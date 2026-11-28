"""Focused unit tests for UR12e training contract, exporter, and configs (stdlib only)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from policy.backends.flux import HOME_Q, STEP_LIMIT_RAD, parse_flux_config
from tests.test_flux_backend import create_test_snapshot
from tools.model_check import require_model_config
from training.export_snapshot import verify_snapshot
from training.modal_pilot import check_pilot_prerequisites
from training.ur12e_contract import (
    abs_achieved_to_proxy_increments,
    build_event_action_rows,
    compute_train_only_normalization,
    denormalize_range,
    filter_episode_for_training,
    normalize_range,
    verify_no_double_differencing,
)
from training.ur12e_dataset_plug import load_filtered_manifest

ROOT = Path(__file__).resolve().parents[1]


class UR12eContractTests(unittest.TestCase):
    def test_proxy_increment_conversion_marks_proxy_and_recovers_clipped_steps(self):
        # Jump 0.09 rad on joint 0, then hold -> step 0 clips to 0.05, step 1 catches up +0.04
        actions_abs = [
            [HOME_Q[0] + 0.09, *HOME_Q[1:]],
            [HOME_Q[0] + 0.09, *HOME_Q[1:]],
        ]
        res = abs_achieved_to_proxy_increments(actions_abs, recover=True)
        self.assertTrue(res.is_proxy)
        self.assertEqual(res.label_provenance, "real_achieved_proxy_increments")
        self.assertEqual(res.clipped_steps, 1)
        self.assertEqual(res.clipped_mask, [True, False])
        self.assertAlmostEqual(res.applied_increments[0][0], STEP_LIMIT_RAD, places=6)
        self.assertAlmostEqual(res.applied_increments[1][0], 0.04, places=6)
        self.assertAlmostEqual(res.max_final_target_error_rad, 0.0, places=6)

    def test_build_event_action_rows_preserves_raw_gripper_by_default(self):
        rows_7d, _ = build_event_action_rows([
            [*HOME_Q, 0.8],
            [HOME_Q[0] + 0.01, *HOME_Q[1:], 0.0],
        ])
        self.assertAlmostEqual(rows_7d[0][6], 0.8)  # No silent 1/0.8 scaling
        self.assertAlmostEqual(rows_7d[1][6], 0.0)
        self.assertAlmostEqual(rows_7d[1][0], 0.01, places=6)

    def test_filter_episode_rejects_off_home_val_short_and_infeasible(self):
        good = {
            "episode_index": 0,
            "split": "train",
            "observed_outcome": "task_success",
            "frames": 100,
            "starts_at_home": True,
            "state0_max_dev_from_home_rad": 0.001,
            "clipped_frac": 0.02,
            "max_final_target_error_rad": 0.0,
        }
        self.assertTrue(filter_episode_for_training(good).accepted)

        off_home = dict(good, starts_at_home=False, state0_max_dev_from_home_rad=0.45, steps_until_target_matches_demo=12)
        d_strict = filter_episode_for_training(off_home, require_home_start=True)
        self.assertFalse(d_strict.accepted)
        self.assertTrue(any("off_home_start" in r for r in d_strict.reasons))

        d_trim = filter_episode_for_training(off_home, require_home_start=False, allow_off_home_trim=True)
        self.assertTrue(d_trim.accepted)
        self.assertEqual(d_trim.start_frame, 12)

        val_ep = dict(good, split="val")
        self.assertFalse(filter_episode_for_training(val_ep, require_split="train").accepted)

        failed = dict(good, observed_outcome="task_failure")
        self.assertFalse(filter_episode_for_training(failed).accepted)

        short = dict(good, frames=10)
        self.assertFalse(filter_episode_for_training(short, min_frames=17).accepted)

    def test_train_only_normalization_roundtrip_and_degenerate_span(self):
        states = [[float(i) * 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8] for i in range(11)]
        actions = [[(i - 5) * 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8] for i in range(11)]
        stats = compute_train_only_normalization(states, actions, clip=6.0)
        self.assertEqual(stats["split_scope"], "train_only")
        norm = normalize_range(actions[7], stats["action"])
        restored = denormalize_range(norm, stats["action"])
        for a, b in zip(actions[7], restored, strict=True):
            self.assertAlmostEqual(a, b, places=5)

    def test_no_double_differencing_guard(self):
        verify_no_double_differencing(
            action_semantics="event_increments", runtime="flux_action", upstream_action_param="absolute"
        )
        verify_no_double_differencing(
            action_semantics="event_increments", runtime="lerobot_flux3", upstream_action_param="absolute"
        )
        with self.assertRaisesRegex(ValueError, "Double-differencing"):
            verify_no_double_differencing(
                action_semantics="event_increments", runtime="flux_action", upstream_action_param="joint_delta"
            )
        with self.assertRaisesRegex(ValueError, "Double-differencing"):
            verify_no_double_differencing(
                action_semantics="event_increments", runtime="lerobot_flux3", upstream_action_param="delta"
            )


class SnapshotExporterAndConfigTests(unittest.TestCase):
    def test_immutable_snapshot_export_verify_and_model_check_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap = create_test_snapshot(Path(tmp), runtime="lerobot_flux3")
            # Passes tools/model_check.py precondition gate (rejects hold/smoke)
            cfg = require_model_config(snap)
            self.assertEqual(cfg["backend"], "flux")

            summary = verify_snapshot(snap)
            self.assertEqual(summary["embodiment"], "ur12e_robotiq_2f140")
            self.assertEqual(summary["action_semantics"], "event_increments")
            self.assertGreaterEqual(summary["verified_files"], 4)

            # Refuses to overwrite existing immutable export
            with self.assertRaises(FileExistsError):
                create_test_snapshot(Path(tmp), runtime="lerobot_flux3")

    def test_checked_in_ur12e_configs_match_backend_schema(self):
        for rel in ("configs/flux_ur12e_baseline.json", "configs/flux_ur12e_sixview_goal.json"):
            data = json.loads((ROOT / rel).read_text(encoding="utf-8"))
            template = data["policy_config_template"]
            with self.subTest(config=rel), tempfile.TemporaryDirectory() as tmp:
                snap = Path(tmp)
                (snap / "model").mkdir()
                (snap / "encoders/text_encoder").mkdir(parents=True)
                (snap / "encoders/video_vae.safetensors").write_bytes(b"v")
                parsed = parse_flux_config(snap, template)
                self.assertEqual(parsed.embodiment, "ur12e_robotiq_2f140")
                self.assertEqual(parsed.action_dim, 7)
                self.assertEqual(parsed.fps, 20)
                self.assertEqual(parsed.gripper_calibration.mode, "identity")

    def test_modal_pilot_prerequisite_check_reports_exact_blockers(self):
        blockers = check_pilot_prerequisites(
            local_weights_dir=None,
            hf_token_present=False,
            audited_videos_dir=None,
        )
        self.assertEqual(len(blockers), 2)
        self.assertTrue(any("gated=auto" in b for b in blockers))
        self.assertTrue(any("video streams" in b for b in blockers))

    def test_real_data01_manifest_filtering_when_present(self):
        manifest_path = Path("/private/tmp/rc-vikkash/data/out/episode_manifest.json")
        if not manifest_path.is_file():
            self.skipTest("DATA-01 local manifest not present in this environment")
        filtered = load_filtered_manifest(manifest_path, chunk_size=16, split="train", require_home_start=True)
        self.assertEqual(filtered["revision"], "39a058fa0a71ab0ae60dbdc14a83bab9e4964551")
        self.assertGreater(filtered["accepted_count"], 50)
        # All accepted episodes must be train split and start at home
        self.assertTrue(all(ep["split"] == "train" and ep["starts_at_home"] for ep in filtered["accepted"]))


if __name__ == "__main__":
    unittest.main()
