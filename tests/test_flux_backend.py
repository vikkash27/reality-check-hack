"""Focused unit tests for the offline UR12e FLUX backend (stdlib only)."""
from __future__ import annotations

import base64
import contextlib
import copy
from functools import lru_cache
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from policy.backends.flux import (
    ELBOW_LIMIT_RAD,
    HOME_Q,
    JOINT_LIMIT_RAD,
    STEP_LIMIT_RAD,
    CommandTargetTracker,
    FluxBackend,
    parse_flux_config,
    sha256_file,
    validate_upstream_checkpoint_config,
)
from policy.entrypoint import TeamPolicy
from training.export_snapshot import SnapshotProvenance, build_policy_config, export_immutable_snapshot


@lru_cache(maxsize=1)
def _sample_obs() -> dict:
    samples = Path(__file__).resolve().parents[1] / "scripts/sample_obs"

    def jpeg(name: str) -> str:
        return base64.b64encode((samples / f"{name}.jpg").read_bytes()).decode("ascii")

    views = ("wrist", "left", "right")
    return {
        "schema_version": 3,
        "episode_id": "ep-flux-01",
        "step": 0,
        "task_id": "bolt_to_tray",
        "instruction": "Pick up the bolt and place it in the tray.",
        "images": {v: jpeg(v) for v in views},
        "goal": {v: jpeg(f"goal-{v}") for v in views},
        "proprio": {
            "joint_pos": list(HOME_Q),
            "joint_vel": [0.0] * 6,
            "gripper": 0.85,
            "ee_pos": [0.5254, -0.0664, 0.3974],
            "ee_quat": [-0.00399741, 0.00645401, 0.99997064, -0.0010422],
        },
    }


def make_obs(episode: str = "ep-flux-01", step: int = 0) -> dict:
    obs = copy.deepcopy(_sample_obs())
    obs["episode_id"] = episode
    obs["step"] = step
    return obs


def make_upstream_model_config(
    *,
    runtime: str = "lerobot_flux3",
    action_dim: int = 7,
    camera_layout: str = "droid",
    camera_keys: list[str] | None = None,
    chunk_size: int = 16,
    fps: int = 20,
    action_modality: str = "action_prediction_ur12e",
    action_param: str = "absolute",
    gripper_flip_dims: list[int] | None = None,
    attn_mode: str = "torch",
    use_relative_actions: bool = False,
) -> dict:
    if runtime == "flux_action":
        cams = camera_keys or ["images.wrist", "images.left", "images.right"]
        return {
            "action_dim": action_dim,
            "action_modality": action_modality,
            "camera_layout": camera_layout,
            "camera_keys": cams,
            "canvas_hw": [544, 736] if camera_layout == "droid" else [512, 768],
            "chunk_size": chunk_size,
            "n_action_steps": chunk_size,
            "fps": fps,
            "gripper_flip_dims": list(gripper_flip_dims or []),
            "action_parameterization": action_param,
            "absolute_action_dims": [] if action_param == "absolute" else [action_dim - 1],
            "attn_mode": attn_mode,
            "torch_dtype": "bfloat16",
            "video_vae_id": "../encoders/video_vae.safetensors",
            "text_encoder_id": "../encoders/text_encoder",
        }
    cams = camera_keys or [
        "observation.images.wrist",
        "observation.images.left",
        "observation.images.right",
    ]
    return {
        "type": "flux3",
        "conditioning": "frame",
        "action_modality": action_modality,
        "camera_layout": camera_layout,
        "camera_keys": cams,
        "canvas_hw": [544, 736] if camera_layout == "droid" else [512, 768],
        "chunk_size": chunk_size,
        "n_action_steps": chunk_size,
        "fps": fps,
        "gripper_flip_dims": list(gripper_flip_dims or []),
        "action_representation": action_param,
        "delta_absolute_dims": [] if action_param == "absolute" else [action_dim - 1],
        "use_relative_actions": use_relative_actions,
        "attn_mode": attn_mode,
        "dtype": "bfloat16",
        "video_vae_id": "../encoders/video_vae.safetensors",
        "text_encoder_id": "../encoders/text_encoder",
        "input_features": {
            "observation.state": {"type": "STATE", "shape": [action_dim]},
            **{k: {"type": "VISUAL", "shape": [3, 360, 640]} for k in cams},
        },
        "output_features": {
            "action": {"type": "ACTION", "shape": [action_dim]},
        },
    }


def create_test_snapshot(
    root: Path,
    *,
    runtime: str = "lerobot_flux3",
    action_semantics: str = "event_increments",
    camera_layout: str = "droid",
    goal_mode: str = "none",
    chunk_size: int = 16,
    upstream_overrides: dict | None = None,
    gripper_calibration: dict | None = None,
) -> Path:
    src = root / "src_assets"
    model_src = src / "model"
    text_src = src / "text_encoder"
    model_src.mkdir(parents=True)
    text_src.mkdir(parents=True)

    cam_keys_short = (
        ("wrist", "left", "right")
        if goal_mode == "none"
        else ("wrist", "left", "right", "goal_wrist", "goal_left", "goal_right")
    )
    prefix = "images." if runtime == "flux_action" else "observation.images."
    up_cfg = make_upstream_model_config(
        runtime=runtime,
        camera_layout=camera_layout,
        camera_keys=[prefix + k for k in cam_keys_short],
        chunk_size=max(16, chunk_size),
    )
    if upstream_overrides:
        up_cfg.update(upstream_overrides)

    (model_src / "config.json").write_text(json.dumps(up_cfg, indent=2), encoding="utf-8")
    (model_src / "model.safetensors").write_bytes(b"fake-safetensors-payload")
    if runtime == "flux_action":
        bfl_manifest = {
            "format_version": 1,
            "kind": "policy_export",
            "weight_profile": "model",
            "sha256": {
                "config.json": sha256_file(model_src / "config.json"),
                "model.safetensors": sha256_file(model_src / "model.safetensors"),
            },
        }
        (model_src / "manifest.json").write_text(json.dumps(bfl_manifest, indent=2), encoding="utf-8")

    vae_src = src / "video_vae.safetensors"
    vae_src.write_bytes(b"fake-vae-payload")
    (text_src / "config.json").write_text(json.dumps({"model_type": "qwen3_vl"}), encoding="utf-8")

    policy_cfg = build_policy_config(
        runtime=runtime,
        action_semantics=action_semantics,
        label_provenance="real_achieved_proxy_increments",
        chunk_size=chunk_size,
        camera_layout=camera_layout,
        camera_keys=cam_keys_short,
        goal_mode=goal_mode,
        gripper_calibration=gripper_calibration,
    )
    provenance = SnapshotProvenance(
        code_revision="5ce09465ea03ff63e1bbb6c5e1d580d0e5564f11",
        dataset_repo="w3joe/reality-check-dataset",
        dataset_revision="39a058fa0a71ab0ae60dbdc14a83bab9e4964551",
        parent_split="train",
        label_provenance="real_achieved_proxy_increments",
        base_model_repo="black-forest-labs/flux-3-action-base",
        base_model_revision="d540a6a8034004c43eb81758d2ca6ab645882126",
        upstream_code_repo="https://github.com/black-forest-labs/flux-action",
        upstream_code_revision="aea7863",
        training_step=0,
        weight_profile="model",
    )
    return export_immutable_snapshot(
        output_dir=root / "snapshot",
        model_src=model_src,
        video_vae_src=vae_src,
        text_encoder_src=text_src,
        policy_config=policy_cfg,
        provenance=provenance,
    )


class FakeFluxRunner:
    """Deterministic stand-in for GPU FLUX runtime to verify backend logic without torch."""

    def __init__(self, rows_factory):
        self.rows_factory = rows_factory
        self.resets: list[str] = []
        self.calls: list[tuple[str, int, list[float]]] = []

    def reset(self, episode_id: str) -> None:
        self.resets.append(episode_id)

    def predict_raw_chunk(self, obs, state_vec: list[float]) -> list[list[float]]:
        self.calls.append((obs["episode_id"], obs["step"], list(state_vec)))
        return self.rows_factory(obs, state_vec)


class FluxConfigAndEmbodimentTests(unittest.TestCase):
    def test_rejects_so101_and_droid_checkpoints_as_ur12e(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap = create_test_snapshot(Path(tmp), runtime="flux_action")
            cfg = json.loads((snap / "policy_config.json").read_text())
            flux_cfg = parse_flux_config(snap, cfg)

            so101_cfg = make_upstream_model_config(
                runtime="flux_action",
                action_dim=6,
                camera_layout="side_by_side",
                camera_keys=["images.scene", "images.wrist"],
                fps=30,
                action_modality="action",
                action_param="joint_delta",
            )
            with self.assertRaisesRegex(ValueError, "SO-101|non-UR12e|action_dim"):
                validate_upstream_checkpoint_config(flux_cfg, so101_cfg)

            droid_cfg = make_upstream_model_config(
                runtime="flux_action",
                action_dim=8,
                camera_layout="droid",
                camera_keys=["images.wrist", "images.left", "images.right"],
                fps=15,
                action_modality="action_prediction_droid",
                gripper_flip_dims=[-1],
            )
            with self.assertRaisesRegex(ValueError, "foreign embodiment|DROID|action_prediction_droid"):
                validate_upstream_checkpoint_config(flux_cfg, droid_cfg)

    def test_rejects_double_differencing_for_both_runtimes(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            snap_fa = create_test_snapshot(base / "fa", runtime="flux_action", action_semantics="event_increments")
            flux_fa = parse_flux_config(snap_fa, json.loads((snap_fa / "policy_config.json").read_text()))
            for bad_param in ("joint_delta", "joint_relative"):
                bad_up = make_upstream_model_config(runtime="flux_action", action_param=bad_param)
                with self.subTest(runtime="flux_action", param=bad_param):
                    with self.assertRaisesRegex(ValueError, "Double-differencing"):
                        validate_upstream_checkpoint_config(flux_fa, bad_up)

            snap_lr = create_test_snapshot(base / "lr", runtime="lerobot_flux3", action_semantics="event_increments")
            flux_lr = parse_flux_config(snap_lr, json.loads((snap_lr / "policy_config.json").read_text()))
            with self.assertRaisesRegex(ValueError, "Double-differencing"):
                validate_upstream_checkpoint_config(
                    flux_lr,
                    make_upstream_model_config(runtime="lerobot_flux3", action_param="delta"),
                )
            with self.assertRaisesRegex(ValueError, "Double-differencing"):
                validate_upstream_checkpoint_config(
                    flux_lr,
                    make_upstream_model_config(runtime="lerobot_flux3", action_param="absolute", use_relative_actions=True),
                )

    def test_rejects_hub_ids_path_traversal_and_flash_attention(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap = create_test_snapshot(Path(tmp), runtime="lerobot_flux3")
            cfg = json.loads((snap / "policy_config.json").read_text())

            hub_cfg = copy.deepcopy(cfg)
            hub_cfg["flux"]["video_vae_path"] = "black-forest-labs/flux-3-action-base:video_vae.safetensors"
            with self.assertRaisesRegex(ValueError, "Hub/URL"):
                parse_flux_config(snap, hub_cfg)

            esc_cfg = copy.deepcopy(cfg)
            esc_cfg["flux"]["model_subdir"] = "../outside"
            with self.assertRaisesRegex(ValueError, "without '\\.\\.'"):
                parse_flux_config(snap, esc_cfg)

            flash_cfg = copy.deepcopy(cfg)
            flash_cfg["flux"]["attn_mode"] = "flash"
            with self.assertRaisesRegex(ValueError, "flash-attn"):
                parse_flux_config(snap, flash_cfg)

            so101_layout = copy.deepcopy(cfg)
            so101_layout["flux"]["camera_layout"] = "side_by_side"
            with self.assertRaisesRegex(ValueError, "side_by_side"):
                parse_flux_config(snap, so101_layout)

    def test_rejects_tampered_snapshot_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap = create_test_snapshot(Path(tmp), runtime="lerobot_flux3")
            (snap / "model/model.safetensors").write_bytes(b"corrupted-weights")
            backend = FluxBackend(runtime_loader=lambda cfg, up: FakeFluxRunner(lambda o, s: [[0.0] * 7]))
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                backend.load(snap, json.loads((snap / "policy_config.json").read_text()))


class TargetTrackingAndInferenceTests(unittest.TestCase):
    def test_command_target_tracker_clamps_step_and_elbow_limits(self):
        tracker = CommandTargetTracker()
        tracker.reset("ep-1")
        self.assertEqual(tracker.target, HOME_Q)
        # Step larger than 0.05 rad is clamped per step; catches up on subsequent step.
        d1 = tracker.target_to_increment([HOME_Q[0] + 0.08, *HOME_Q[1:]])
        self.assertAlmostEqual(d1[0], STEP_LIMIT_RAD)
        d2 = tracker.target_to_increment([HOME_Q[0] + 0.08, *HOME_Q[1:]])
        self.assertAlmostEqual(d2[0], 0.03, places=6)
        self.assertAlmostEqual(tracker.target[0], HOME_Q[0] + 0.08, places=6)

        # Elbow target cannot exceed ±ELBOW_LIMIT_RAD even if increments keep pushing negative.
        for _ in range(30):
            tracker.apply_increment([0.0, 0.0, -0.05, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(tracker.target[2], -ELBOW_LIMIT_RAD, places=6)
        self.assertLessEqual(abs(tracker.target[0]), JOINT_LIMIT_RAD)

        tracker.reset("ep-2")
        self.assertEqual(tracker.target, HOME_Q)
        self.assertEqual(tracker.steps_applied, 0)

    def test_event_increments_mode_does_not_double_difference_or_auto_rescale_gripper(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap = create_test_snapshot(Path(tmp), runtime="lerobot_flux3", action_semantics="event_increments", chunk_size=2)
            cfg = json.loads((snap / "policy_config.json").read_text())
            # Raw dataset gripper value 0.8 must remain 0.8 under default identity calibration!
            runner = FakeFluxRunner(lambda obs, s: [
                [0.01, -0.02, 0.0, 0.0, 0.0, 0.0, 0.8],
                [0.01, -0.02, 0.0, 0.0, 0.0, 0.0, 0.0],
            ])
            backend = FluxBackend(runtime_loader=lambda fcfg, up: runner)
            backend.load(snap, cfg)

            rows = backend.predict_actions(make_obs("ep-a", 0))
            self.assertEqual(len(rows), 2)
            self.assertAlmostEqual(rows[0][0], 0.01)
            self.assertAlmostEqual(rows[0][1], -0.02)
            self.assertAlmostEqual(rows[0][6], 0.8)  # NOT rescaled to 1.0!
            self.assertAlmostEqual(rows[1][0], 0.01)  # NOT differenced to 0.0!
            self.assertAlmostEqual(rows[1][6], 0.0)
            # Tracked target advanced by 0.02 on joint 0
            self.assertAlmostEqual(backend.tracker.target[0], HOME_Q[0] + 0.02, places=6)

    def test_absolute_joint_targets_mode_tracks_commanded_target_not_measured_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap = create_test_snapshot(
                Path(tmp),
                runtime="flux_action",
                action_semantics="absolute_joint_targets",
                chunk_size=2,
            )
            cfg = json.loads((snap / "policy_config.json").read_text())
            desired_1 = [HOME_Q[0] + 0.03, *HOME_Q[1:], 0.5]
            desired_2 = [HOME_Q[0] + 0.07, *HOME_Q[1:], 0.2]
            runner = FakeFluxRunner(lambda obs, s: [desired_1, desired_2])
            backend = FluxBackend(runtime_loader=lambda fcfg, up: runner)
            backend.load(snap, cfg)

            # Even if measured proprio.joint_pos lags HOME_Q by 0.2 rad, increments are relative to HOME_Q!
            lagged_obs = make_obs("ep-lag", 0)
            lagged_obs["proprio"]["joint_pos"][0] = HOME_Q[0] - 0.2
            rows = backend.predict_actions(lagged_obs)
            self.assertAlmostEqual(rows[0][0], 0.03, places=6)
            self.assertAlmostEqual(rows[1][0], 0.04, places=6)
            self.assertAlmostEqual(rows[0][6], 0.5)
            self.assertAlmostEqual(rows[1][6], 0.2)

    def test_team_policy_integration_six_view_reset_and_duplicate_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap = create_test_snapshot(
                Path(tmp),
                runtime="lerobot_flux3",
                action_semantics="event_increments",
                camera_layout="grid",
                goal_mode="six_view_grid",
                chunk_size=4,
            )
            runner = FakeFluxRunner(lambda obs, s: [[0.005, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9]] * 4)

            def make_backend():
                return FluxBackend(runtime_loader=lambda fcfg, up: runner)

            with patch.dict(os.environ, {"RC_WEIGHTS_DIR": str(snap)}):
                with patch("policy.entrypoint.FluxBackend", side_effect=make_backend):
                    policy = TeamPolicy()
                    with contextlib.redirect_stdout(io.StringIO()):
                        policy.load()
                    first = policy.act(make_obs("ep-six-1", 0))
                    dup = policy.act(make_obs("ep-six-1", 0))
                    self.assertEqual(first, dup)
                    self.assertEqual(first["type"], "action_chunk")
                    self.assertEqual(first["chunk_len"], 4)
                    self.assertEqual(len(runner.calls), 1)
                    # New episode resets both runner and tracker
                    policy.act(make_obs("ep-six-2", 0))
                    self.assertEqual(runner.resets, ["ep-six-1", "ep-six-2"])
                    self.assertEqual(len(runner.calls), 2)

    def test_explicit_affine_gripper_calibration_requires_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap = create_test_snapshot(Path(tmp), runtime="lerobot_flux3")
            cfg = json.loads((snap / "policy_config.json").read_text())
            cfg["flux"]["gripper_calibration"] = {"mode": "explicit_affine", "scale": 1.25, "offset": 0.0}
            with self.assertRaisesRegex(ValueError, "calibration_source"):
                parse_flux_config(snap, cfg)

            cfg["flux"]["gripper_calibration"]["calibration_source"] = "physical-bench-measurement-2026-11-28"
            parsed = parse_flux_config(snap, cfg)
            self.assertAlmostEqual(parsed.gripper_calibration.apply_action(0.8), 1.0)


if __name__ == "__main__":
    unittest.main()
