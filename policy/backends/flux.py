"""Offline FLUX.3 Action backend for the UR12e / Robotiq 2F-140 competition contract.

Implements ``ActionBackend`` against both verified upstream runtimes:
  - ``lerobot_flux3``: ``lerobot.policies.flux3.Flux3Policy`` (preinstalled in
    ``rc-policy-v13`` via ``lerobot==0.7.0`` with ``natten==0.21.7`` ``flex-fna``).
  - ``flux_action``: standalone ``black-forest-labs/flux-action`` ``FluxActionPolicy``
    (Apache-2.0 pure-Python reference package).

Design invariants:
  1. Strictly offline: every model, adapter, video VAE, and text encoder must
     resolve to local files/directories inside ``weights_dir`` (``/weights``).
     Hub IDs, symlinks, path traversal, and missing files fail ``load()`` cleanly.
  2. Strict UR12e embodiment validation: 7 channels (6 arm joints in radians +
     absolute gripper opening in [0, 1], 0=closed, 1=open), 20 Hz, no gripper
     flip, and explicit camera order. Never silently treats SO-101 (6-dim,
     degrees, side_by_side) or DROID (8-dim, Franka, flipped gripper) as UR12e.
  3. No double-differencing: when ``action_semantics == "event_increments"``,
     the upstream FLUX checkpoint must use ``absolute`` parameterization/representation
     so event increments are neither differenced twice nor integrated onto measured
     state. When ``action_semantics == "absolute_joint_targets"``, predicted
     absolute joint targets are converted to commanded-target increments using
     ``CommandTargetTracker`` initialized to ``HOME_Q`` at step 0.
  4. No silent gripper rescaling: gripper calibration defaults to identity
     (``scale=1.0, offset=0.0``). Never infers physical calibration from dataset
     open maxima alone.
  5. Never falls back to ``HoldBackend`` on any error.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
import hashlib
import io
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

# Event contract constants from docs/competition/docs/api.md
UR12E_EMBODIMENT = "ur12e_robotiq_2f140"
UR12E_ACTION_DIM = 7
UR12E_STATE_DIM = 7
UR12E_FPS = 20
HOME_Q: tuple[float, ...] = (
    -2.932028,
    -1.278959,
    -2.076159,
    -1.365526,
    1.570474,
    0.615173307,
)
JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
STEP_LIMIT_RAD = 0.05
JOINT_LIMIT_RAD = 6.28319
ELBOW_LIMIT_RAD = 2.792526803190927
ELBOW_JOINT_INDEX = 2

CANONICAL_CURRENT_VIEWS: tuple[str, ...] = ("wrist", "left", "right")
CANONICAL_GOAL_VIEWS: tuple[str, ...] = ("goal_wrist", "goal_left", "goal_right")
ALL_VALID_VIEWS: tuple[str, ...] = CANONICAL_CURRENT_VIEWS + CANONICAL_GOAL_VIEWS
EXPECTED_IMAGE_HW: tuple[int, int] = (360, 640)

SUPPORTED_RUNTIMES: tuple[str, ...] = ("lerobot_flux3", "flux_action")
SUPPORTED_ACTION_SEMANTICS: tuple[str, ...] = ("event_increments", "absolute_joint_targets")
SUPPORTED_GOAL_MODES: tuple[str, ...] = ("none", "six_view_grid")
SUPPORTED_CAMERA_LAYOUTS: tuple[str, ...] = ("droid", "grid")
SUPPORTED_NATTEN_BACKENDS: tuple[str, ...] = ("flex-fna", "cutlass-fna", "hopper-fna", "blackwell-fna")
SUPPORTED_ATTN_MODES: tuple[str, ...] = ("torch", "cudnn")
SUPPORTED_DTYPES: tuple[str, ...] = ("bfloat16", "float32")
SUPPORTED_SAMPLERS: tuple[str, ...] = ("cosmos_unipc", "euler")
SUPPORTED_LABEL_PROVENANCES: tuple[str, ...] = (
    "real_achieved_proxy_increments",
    "sim_commanded_increments",
    "mixed_sim_and_real_proxy",
    "real_achieved_absolute_targets",
    "sim_commanded_absolute_targets",
)

DISALLOWED_EMBODIMENT_SUBSTRINGS: tuple[str, ...] = ("so101", "so-101", "so_101", "droid", "franka")
FORBIDDEN_SNAPSHOT_SUFFIXES: frozenset[str] = frozenset({
    ".zip", ".tar", ".tgz", ".gz", ".bz2", ".xz", ".7z", ".rar",
    ".so", ".pyd", ".dylib", ".dll", ".exe", ".o", ".a", ".whl",
    ".ptx", ".cubin", ".fatbin", ".engine", ".plan", ".trt",
})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_finite_real(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _looks_like_hub_id(spec: str) -> bool:
    if not isinstance(spec, str) or not spec.strip():
        return False
    text = spec.strip()
    if text.startswith(("http://", "https://", "hf://")):
        return True
    if ":" in text or "@" in text:
        return True
    # Common Hugging Face hub repo patterns like "org/repo" when not a local path
    parts = text.split("/")
    if len(parts) == 2 and parts[0] in {"black-forest-labs", "lerobot", "HuggingFaceTB", "Qwen"}:
        return True
    return False


def resolve_local_snapshot_path(weights_dir: Path, raw_path: Any, *, field_name: str, expect_dir: bool) -> Path:
    """Resolve a required local path strictly inside ``weights_dir`` without symlinks or traversal."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"flux.{field_name} must be a non-empty relative path inside the snapshot")
    text = raw_path.strip()
    if _looks_like_hub_id(text):
        raise ValueError(f"flux.{field_name} must be a local snapshot path, not a Hub/URL reference: {text!r}")
    rel = Path(text)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"flux.{field_name} must be a relative path inside the snapshot without '..': {text!r}")
    root = weights_dir.resolve()
    candidate = weights_dir / rel
    # Reject symlinks anywhere along the path inside weights_dir.
    probe = weights_dir
    for part in rel.parts:
        probe = probe / part
        if probe.is_symlink():
            raise ValueError(f"flux.{field_name} cannot traverse or point to a symlink: {probe}")
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"flux.{field_name} escapes snapshot directory: {text!r}") from exc
    if expect_dir:
        if not resolved.is_dir():
            raise FileNotFoundError(f"Required local directory for flux.{field_name} is missing: {resolved}")
    else:
        if not resolved.is_file():
            raise FileNotFoundError(f"Required local file for flux.{field_name} is missing: {resolved}")
    return resolved


def clamp_event_step(delta: Sequence[float], current_target: Sequence[float]) -> list[float]:
    """Apply the runner's exact per-step and joint-target clamps (api.md).

    Returns the 6 applied joint increments in radians. Does NOT reproduce the
    simulator's MuJoCo Jacobian-based 1.5 m/s TCP/elbow speed scaling.
    """
    if len(delta) != 6 or len(current_target) != 6:
        raise ValueError("clamp_event_step expects 6 joint deltas and 6 current target positions")
    applied: list[float] = []
    for idx in range(6):
        d_raw = float(delta[idx])
        t_cur = float(current_target[idx])
        if not (math.isfinite(d_raw) and math.isfinite(t_cur)):
            raise ValueError("Joint delta and target must be finite")
        d_step = max(-STEP_LIMIT_RAD, min(STEP_LIMIT_RAD, d_raw))
        lim = ELBOW_LIMIT_RAD if idx == ELBOW_JOINT_INDEX else JOINT_LIMIT_RAD
        new_target = max(-lim, min(lim, t_cur + d_step))
        applied.append(new_target - t_cur)
    return applied


class CommandTargetTracker:
    """Tracks the competition runner's commanded joint target across an episode.

    Starts at ``HOME_Q`` at step 0 and accumulates each applied increment after
    per-step and joint-target clamping. Reset explicitly at each episode boundary.
    """

    def __init__(self, home_q: Sequence[float] = HOME_Q) -> None:
        if len(home_q) != 6 or not all(_is_finite_real(v) for v in home_q):
            raise ValueError("home_q must contain 6 finite radian values")
        self._home_q = tuple(float(v) for v in home_q)
        self._target: list[float] = list(self._home_q)
        self._steps_applied: int = 0
        self._episode_id: str | None = None

    @property
    def target(self) -> tuple[float, ...]:
        return tuple(self._target)

    @property
    def steps_applied(self) -> int:
        return self._steps_applied

    @property
    def episode_id(self) -> str | None:
        return self._episode_id

    def reset(self, episode_id: str | None = None) -> None:
        self._target = list(self._home_q)
        self._steps_applied = 0
        self._episode_id = episode_id

    def apply_increment(self, delta: Sequence[float]) -> list[float]:
        """Clamp one 6-joint increment against limits, advance target, return applied delta."""
        applied = clamp_event_step(delta, self._target)
        for idx in range(6):
            self._target[idx] += applied[idx]
        self._steps_applied += 1
        return applied

    def target_to_increment(self, desired_target: Sequence[float]) -> list[float]:
        """Convert one desired 6-joint absolute target into a clamped event increment."""
        if len(desired_target) != 6 or not all(_is_finite_real(v) for v in desired_target):
            raise ValueError("desired_target must contain 6 finite joint values")
        raw_delta = [float(desired_target[idx]) - self._target[idx] for idx in range(6)]
        return self.apply_increment(raw_delta)


@dataclass(frozen=True)
class GripperCalibration:
    """Explicit gripper affine mapping. Defaults to identity; never inferred from data maxima."""

    mode: str = "identity"
    scale: float = 1.0
    offset: float = 0.0
    calibration_source: str | None = None

    def apply_action(self, value: float) -> float:
        if not _is_finite_real(value):
            raise ValueError("Predicted gripper opening must be finite")
        calibrated = float(value) * self.scale + self.offset
        return max(0.0, min(1.0, calibrated))

    def apply_state(self, value: float) -> float:
        if not _is_finite_real(value):
            raise ValueError("Observed gripper opening must be finite")
        if self.mode == "identity":
            return float(value)
        # Inverse mapping from event [0, 1] into training observation scale if explicit affine is used.
        return max(0.0, min(1.0, (float(value) - self.offset) / self.scale))


@dataclass(frozen=True)
class SamplerSettings:
    name: str = "cosmos_unipc"
    num_inference_steps: int = 4
    sampler_shift: float = 5.0
    guidance_scale: float = 4.0
    guidance_scale_action: float | None = 1.0
    inference_seed: int = 0


@dataclass(frozen=True)
class FluxBackendConfig:
    runtime: str
    embodiment: str
    action_semantics: str
    label_provenance: str
    model_dir: Path
    video_vae_path: Path
    text_encoder_dir: Path
    adapter_dir: Path | None
    camera_layout: str
    camera_keys: tuple[str, ...]
    goal_mode: str
    chunk_size: int
    fps: int = UR12E_FPS
    action_dim: int = UR12E_ACTION_DIM
    state_dim: int = UR12E_STATE_DIM
    joint_names: tuple[str, ...] = JOINT_NAMES
    gripper_calibration: GripperCalibration = field(default_factory=GripperCalibration)
    natten_backend: str = "flex-fna"
    attn_mode: str = "torch"
    dtype: str = "bfloat16"
    device: str = "auto"
    prepare_inference: bool = False
    compile_dit: bool = False
    offload_text_encoder: bool = False
    sampler: SamplerSettings = field(default_factory=SamplerSettings)
    verify_checksums: bool = True
    verify_image_hw: bool = True


def _parse_gripper_calibration(raw: Any) -> GripperCalibration:
    if raw is None:
        return GripperCalibration()
    if not isinstance(raw, Mapping):
        raise ValueError("flux.gripper_calibration must be a JSON object")
    mode = raw.get("mode", "identity")
    if mode == "identity":
        scale = raw.get("scale", 1.0)
        offset = raw.get("offset", 0.0)
        if not (_is_finite_real(scale) and _is_finite_real(offset)):
            raise ValueError("flux.gripper_calibration scale/offset must be finite")
        if float(scale) != 1.0 or float(offset) != 0.0:
            raise ValueError("flux.gripper_calibration mode='identity' requires scale=1.0 and offset=0.0")
        return GripperCalibration(mode="identity", scale=1.0, offset=0.0)
    if mode == "explicit_affine":
        scale = raw.get("scale")
        offset = raw.get("offset", 0.0)
        source = raw.get("calibration_source")
        if not (_is_finite_real(scale) and float(scale) > 0.0 and _is_finite_real(offset)):
            raise ValueError("flux.gripper_calibration explicit_affine requires finite scale > 0 and finite offset")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(
                "flux.gripper_calibration explicit_affine requires non-empty calibration_source; "
                "do not infer calibration from dataset open maxima alone"
            )
        return GripperCalibration(
            mode="explicit_affine",
            scale=float(scale),
            offset=float(offset),
            calibration_source=source.strip(),
        )
    raise ValueError(f"Unsupported flux.gripper_calibration mode: {mode!r}")


def _parse_sampler(raw: Any) -> SamplerSettings:
    if raw is None:
        return SamplerSettings()
    if not isinstance(raw, Mapping):
        raise ValueError("flux.sampler must be a JSON object")
    name = raw.get("name", "cosmos_unipc")
    if name not in SUPPORTED_SAMPLERS:
        raise ValueError(f"flux.sampler.name must be one of {SUPPORTED_SAMPLERS}, got {name!r}")
    steps = raw.get("num_inference_steps", 4)
    if type(steps) is not int or not 1 <= steps <= 64:
        raise ValueError("flux.sampler.num_inference_steps must be an integer in [1, 64]")
    shift = raw.get("sampler_shift", 5.0)
    if not _is_finite_real(shift) or float(shift) <= 0.0:
        raise ValueError("flux.sampler.sampler_shift must be finite and > 0")
    guidance = raw.get("guidance_scale", 4.0)
    if not _is_finite_real(guidance):
        raise ValueError("flux.sampler.guidance_scale must be finite")
    guidance_action = raw.get("guidance_scale_action", 1.0)
    if guidance_action is not None and not _is_finite_real(guidance_action):
        raise ValueError("flux.sampler.guidance_scale_action must be finite or null")
    seed = raw.get("inference_seed", 0)
    if type(seed) is not int:
        raise ValueError("flux.sampler.inference_seed must be an integer")
    return SamplerSettings(
        name=name,
        num_inference_steps=steps,
        sampler_shift=float(shift),
        guidance_scale=float(guidance),
        guidance_scale_action=None if guidance_action is None else float(guidance_action),
        inference_seed=seed,
    )


def parse_flux_config(weights_dir: Path, config: Mapping[str, Any]) -> FluxBackendConfig:
    """Validate ``policy_config.json`` for the offline UR12e FLUX backend."""
    if not isinstance(weights_dir, Path):
        weights_dir = Path(weights_dir)
    if not weights_dir.is_dir():
        raise FileNotFoundError(f"Weights directory does not exist: {weights_dir}")
    if "smoke" in str(config.get("purpose", "")).lower():
        raise ValueError("Refusing to load a smoke-labelled configuration into FluxBackend")
    chunk_size = config.get("chunk_size")
    if type(chunk_size) is not int or not 1 <= chunk_size <= 16:
        raise ValueError("chunk_size must be an integer from 1 to 16")

    flux_raw = config.get("flux")
    if not isinstance(flux_raw, Mapping):
        raise ValueError(
            "FLUX backend requires a 'flux' configuration object in policy_config.json "
            "pointing to local UR12e model assets under /weights. No fallback was selected."
        )
    if type(flux_raw.get("schema_version")) is not int or flux_raw["schema_version"] != 1:
        raise ValueError("flux.schema_version must be integer 1")

    runtime = flux_raw.get("runtime")
    if runtime not in SUPPORTED_RUNTIMES:
        raise ValueError(f"flux.runtime must be one of {SUPPORTED_RUNTIMES}, got {runtime!r}")

    embodiment = flux_raw.get("embodiment")
    if not isinstance(embodiment, str) or embodiment != UR12E_EMBODIMENT:
        raise ValueError(
            f"flux.embodiment must be {UR12E_EMBODIMENT!r}; refusing to run foreign embodiment {embodiment!r}"
        )

    action_semantics = flux_raw.get("action_semantics")
    if action_semantics not in SUPPORTED_ACTION_SEMANTICS:
        raise ValueError(
            f"flux.action_semantics must be one of {SUPPORTED_ACTION_SEMANTICS}, got {action_semantics!r}"
        )

    label_provenance = flux_raw.get("label_provenance")
    if label_provenance not in SUPPORTED_LABEL_PROVENANCES:
        raise ValueError(
            f"flux.label_provenance must be one of {SUPPORTED_LABEL_PROVENANCES}, got {label_provenance!r}"
        )

    action_dim = flux_raw.get("action_dim", UR12E_ACTION_DIM)
    state_dim = flux_raw.get("state_dim", UR12E_STATE_DIM)
    if type(action_dim) is not int or action_dim != UR12E_ACTION_DIM:
        raise ValueError(
            f"UR12e FLUX backend requires action_dim={UR12E_ACTION_DIM} (6 joints + gripper), got {action_dim!r}"
        )
    if type(state_dim) is not int or state_dim != UR12E_STATE_DIM:
        raise ValueError(
            f"UR12e FLUX backend requires state_dim={UR12E_STATE_DIM} (6 joints + gripper), got {state_dim!r}"
        )

    fps = flux_raw.get("fps", UR12E_FPS)
    if type(fps) is not int or fps != UR12E_FPS:
        raise ValueError(f"UR12e FLUX backend requires fps={UR12E_FPS}, got {fps!r}")

    joint_names_raw = flux_raw.get("joint_names", list(JOINT_NAMES))
    if not isinstance(joint_names_raw, list) or tuple(joint_names_raw) != JOINT_NAMES:
        raise ValueError(f"flux.joint_names must match competition UR12e order {list(JOINT_NAMES)}")

    camera_layout = flux_raw.get("camera_layout")
    if camera_layout not in SUPPORTED_CAMERA_LAYOUTS:
        raise ValueError(
            f"UR12e FLUX backend requires camera_layout in {SUPPORTED_CAMERA_LAYOUTS} "
            f"(refusing SO-101 'side_by_side' or 'single'), got {camera_layout!r}"
        )

    goal_mode = flux_raw.get("goal_mode", "none")
    if goal_mode not in SUPPORTED_GOAL_MODES:
        raise ValueError(f"flux.goal_mode must be one of {SUPPORTED_GOAL_MODES}, got {goal_mode!r}")

    camera_keys_raw = flux_raw.get("camera_keys")
    if not isinstance(camera_keys_raw, list) or not all(isinstance(k, str) for k in camera_keys_raw):
        raise ValueError("flux.camera_keys must be a list of canonical view names")
    camera_keys = tuple(camera_keys_raw)
    if len(set(camera_keys)) != len(camera_keys):
        raise ValueError("flux.camera_keys must not contain duplicates")
    unknown_views = [k for k in camera_keys if k not in ALL_VALID_VIEWS]
    if unknown_views:
        raise ValueError(f"flux.camera_keys contains unsupported views: {unknown_views}")

    if goal_mode == "none":
        if camera_keys != CANONICAL_CURRENT_VIEWS:
            raise ValueError(
                f"goal_mode='none' requires camera_keys={list(CANONICAL_CURRENT_VIEWS)}, got {list(camera_keys)}"
            )
    elif goal_mode == "six_view_grid":
        if camera_layout != "grid":
            raise ValueError("goal_mode='six_view_grid' requires camera_layout='grid'")
        if camera_keys != ALL_VALID_VIEWS:
            raise ValueError(
                f"goal_mode='six_view_grid' requires camera_keys={list(ALL_VALID_VIEWS)}, got {list(camera_keys)}"
            )

    natten_backend = flux_raw.get("natten_backend", "flex-fna")
    if natten_backend not in SUPPORTED_NATTEN_BACKENDS:
        raise ValueError(f"flux.natten_backend must be one of {SUPPORTED_NATTEN_BACKENDS}, got {natten_backend!r}")

    attn_mode = flux_raw.get("attn_mode", "torch")
    if attn_mode not in SUPPORTED_ATTN_MODES:
        raise ValueError(
            f"flux.attn_mode must be one of {SUPPORTED_ATTN_MODES} (flash-attn is absent in rc-policy-v13), "
            f"got {attn_mode!r}"
        )

    dtype = flux_raw.get("dtype", "bfloat16")
    if dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"flux.dtype must be one of {SUPPORTED_DTYPES}, got {dtype!r}")

    device = flux_raw.get("device", "auto")
    if not isinstance(device, str) or not (
        device in {"auto", "cpu", "cuda"} or device.startswith("cuda:")
    ):
        raise ValueError(f"flux.device must be 'auto', 'cpu', 'cuda', or 'cuda:<idx>', got {device!r}")

    for flag in ("prepare_inference", "compile_dit", "offload_text_encoder", "verify_checksums", "verify_image_hw"):
        val = flux_raw.get(flag)
        if val is not None and type(val) is not bool:
            raise ValueError(f"flux.{flag} must be a boolean")

    model_dir = resolve_local_snapshot_path(
        weights_dir, flux_raw.get("model_subdir"), field_name="model_subdir", expect_dir=True
    )
    video_vae_path = resolve_local_snapshot_path(
        weights_dir, flux_raw.get("video_vae_path"), field_name="video_vae_path", expect_dir=False
    )
    text_encoder_dir = resolve_local_snapshot_path(
        weights_dir, flux_raw.get("text_encoder_dir"), field_name="text_encoder_dir", expect_dir=True
    )
    adapter_raw = flux_raw.get("adapter_subdir")
    adapter_dir = None
    if adapter_raw is not None:
        if runtime != "lerobot_flux3":
            raise ValueError("flux.adapter_subdir is only supported with runtime='lerobot_flux3'")
        adapter_dir = resolve_local_snapshot_path(
            weights_dir, adapter_raw, field_name="adapter_subdir", expect_dir=True
        )

    return FluxBackendConfig(
        runtime=runtime,
        embodiment=embodiment,
        action_semantics=action_semantics,
        label_provenance=label_provenance,
        model_dir=model_dir,
        video_vae_path=video_vae_path,
        text_encoder_dir=text_encoder_dir,
        adapter_dir=adapter_dir,
        camera_layout=camera_layout,
        camera_keys=camera_keys,
        goal_mode=goal_mode,
        chunk_size=chunk_size,
        fps=fps,
        action_dim=action_dim,
        state_dim=state_dim,
        joint_names=JOINT_NAMES,
        gripper_calibration=_parse_gripper_calibration(flux_raw.get("gripper_calibration")),
        natten_backend=natten_backend,
        attn_mode=attn_mode,
        dtype=dtype,
        device=device,
        prepare_inference=bool(flux_raw.get("prepare_inference", False)),
        compile_dit=bool(flux_raw.get("compile_dit", False)),
        offload_text_encoder=bool(flux_raw.get("offload_text_encoder", False)),
        sampler=_parse_sampler(flux_raw.get("sampler")),
        verify_checksums=bool(flux_raw.get("verify_checksums", True)),
        verify_image_hw=bool(flux_raw.get("verify_image_hw", True)),
    )


def _canonical_camera_short_name(key: str) -> str:
    for prefix in ("observation.images.", "images."):
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


def validate_upstream_checkpoint_config(
    flux_cfg: FluxBackendConfig,
    upstream_cfg: Mapping[str, Any],
) -> None:
    """Validate that the exported FLUX checkpoint agrees with the UR12e contract.

    Prevents:
      - silently loading SO-101 (6-dim, side_by_side, degrees) or DROID (8-dim,
        action_prediction_droid, flipped gripper) weights as UR12e;
      - double-differencing (event_increments paired with delta/relative upstream);
      - FlashAttention selection in rc-policy-v13 (KSI-003).
    """
    if not isinstance(upstream_cfg, Mapping):
        raise ValueError("Upstream model config.json must be a JSON object")

    modality = str(upstream_cfg.get("action_modality", "")).strip()
    if any(token in modality.lower() for token in DISALLOWED_EMBODIMENT_SUBSTRINGS):
        raise ValueError(
            f"Refusing foreign embodiment action_modality {modality!r} in UR12e FLUX backend"
        )

    # Check action and state dimensions across both flux_action and lerobot_flux3 schemas.
    if flux_cfg.runtime == "flux_action":
        action_dim = upstream_cfg.get("action_dim")
        if action_dim != UR12E_ACTION_DIM:
            raise ValueError(
                f"flux_action checkpoint action_dim={action_dim!r} != {UR12E_ACTION_DIM}; "
                "refusing non-UR12e checkpoint (e.g. SO-101=6, DROID=8)"
            )
    else:
        out_action = (
            upstream_cfg.get("output_features", {}).get("action", {}).get("shape")
            if isinstance(upstream_cfg.get("output_features"), Mapping)
            else None
        )
        in_state = (
            upstream_cfg.get("input_features", {}).get("observation.state", {}).get("shape")
            if isinstance(upstream_cfg.get("input_features"), Mapping)
            else None
        )
        if out_action != [UR12E_ACTION_DIM]:
            raise ValueError(
                f"lerobot_flux3 checkpoint output_features.action.shape={out_action!r} != [{UR12E_ACTION_DIM}]; "
                "refusing non-UR12e checkpoint"
            )
        if in_state != [UR12E_STATE_DIM]:
            raise ValueError(
                f"lerobot_flux3 checkpoint input_features['observation.state'].shape={in_state!r} "
                f"!= [{UR12E_STATE_DIM}]"
            )

    # Check camera layout & view order.
    up_layout = upstream_cfg.get("camera_layout")
    if up_layout != flux_cfg.camera_layout:
        raise ValueError(
            f"Checkpoint camera_layout={up_layout!r} disagrees with flux.camera_layout={flux_cfg.camera_layout!r}"
        )
    up_cams = upstream_cfg.get("camera_keys")
    if not isinstance(up_cams, list) or not all(isinstance(k, str) for k in up_cams):
        raise ValueError("Checkpoint config.json must explicitly declare camera_keys")
    short_cams = tuple(_canonical_camera_short_name(k) for k in up_cams)
    if short_cams != flux_cfg.camera_keys:
        raise ValueError(
            f"Checkpoint camera_keys {list(up_cams)} (canonical {list(short_cams)}) disagree with "
            f"flux.camera_keys {list(flux_cfg.camera_keys)}"
        )

    # Check chunk_size, fps, gripper flip, attention mode.
    up_chunk = upstream_cfg.get("chunk_size")
    if type(up_chunk) is not int or up_chunk < flux_cfg.chunk_size:
        raise ValueError(
            f"Checkpoint chunk_size={up_chunk!r} is smaller than policy chunk_size={flux_cfg.chunk_size}"
        )
    up_fps = upstream_cfg.get("fps")
    if not _is_finite_real(up_fps) or not math.isclose(float(up_fps), float(flux_cfg.fps), rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"Checkpoint fps={up_fps!r} disagrees with UR12e fps={flux_cfg.fps}")

    flip_dims = upstream_cfg.get("gripper_flip_dims") or []
    if list(flip_dims):
        raise ValueError(
            f"UR12e gripper convention is 0=closed/1=open with no flip; checkpoint has gripper_flip_dims={flip_dims!r}"
        )

    up_attn = upstream_cfg.get("attn_mode", "torch")
    if up_attn == "flash":
        raise ValueError("Checkpoint requests attn_mode='flash', which is unavailable in rc-policy-v13 (KSI-003)")

    # CRITICAL NO-DOUBLE-DIFFERENCING INVARIANT.
    if flux_cfg.runtime == "flux_action":
        up_param = upstream_cfg.get("action_parameterization", "absolute")
        if flux_cfg.action_semantics == "event_increments":
            if up_param != "absolute":
                raise ValueError(
                    f"Double-differencing guard: action_semantics='event_increments' requires upstream "
                    f"action_parameterization='absolute', got {up_param!r}"
                )
            if upstream_cfg.get("absolute_action_dims"):
                raise ValueError(
                    "Double-differencing guard: action_parameterization='absolute' must have empty absolute_action_dims"
                )
        elif flux_cfg.action_semantics == "absolute_joint_targets":
            if up_param == "joint_delta":
                raise ValueError(
                    "action_semantics='absolute_joint_targets' cannot safely pair with flux_action "
                    "action_parameterization='joint_delta' because FluxActionPolicy.predict_action_chunk "
                    "integrates deltas onto measured joint_pos rather than the tracked commanded target"
                )
            if up_param not in ("absolute", "joint_relative"):
                raise ValueError(f"Unsupported flux_action action_parameterization={up_param!r}")
    else:
        up_repr = upstream_cfg.get("action_representation", "absolute")
        use_rel = bool(upstream_cfg.get("use_relative_actions", False))
        if flux_cfg.action_semantics == "event_increments":
            if up_repr != "absolute" or use_rel:
                raise ValueError(
                    f"Double-differencing guard: action_semantics='event_increments' requires lerobot_flux3 "
                    f"action_representation='absolute' and use_relative_actions=False, "
                    f"got action_representation={up_repr!r}, use_relative_actions={use_rel!r}"
                )
            if upstream_cfg.get("delta_absolute_dims"):
                raise ValueError(
                    "Double-differencing guard: action_representation='absolute' must have empty delta_absolute_dims"
                )
        elif flux_cfg.action_semantics == "absolute_joint_targets":
            if up_repr not in ("absolute", "delta"):
                raise ValueError(f"Unsupported lerobot_flux3 action_representation={up_repr!r}")
            if up_repr == "delta":
                raise ValueError(
                    "action_semantics='absolute_joint_targets' cannot safely pair with lerobot_flux3 "
                    "action_representation='delta' unless an explicit commanded-target anchor is supplied; "
                    "use action_representation='absolute' or train directly on event_increments"
                )
            if use_rel:
                raise ValueError(
                    "lerobot_flux3 use_relative_actions=True is unsupported for closed-loop deployment upstream"
                )


def verify_export_manifest(weights_dir: Path, flux_cfg: FluxBackendConfig) -> dict[str, Any] | None:
    """Verify ``export_manifest.json`` SHA-256 checksums and provenance when enabled."""
    manifest_path = weights_dir / "export_manifest.json"
    if not manifest_path.is_file():
        if flux_cfg.verify_checksums:
            raise FileNotFoundError(
                f"Snapshot export_manifest.json is missing while verify_checksums=true: {manifest_path}"
            )
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("format_version") != 1:
        raise ValueError("export_manifest.json must be a JSON object with format_version=1")
    if manifest.get("kind") != "rc_flux_snapshot":
        raise ValueError(f"Unexpected export_manifest.json kind: {manifest.get('kind')!r}")
    if manifest.get("embodiment") != flux_cfg.embodiment:
        raise ValueError(
            f"export_manifest.json embodiment {manifest.get('embodiment')!r} != {flux_cfg.embodiment!r}"
        )
    if manifest.get("action_semantics") != flux_cfg.action_semantics:
        raise ValueError(
            f"export_manifest.json action_semantics {manifest.get('action_semantics')!r} "
            f"!= {flux_cfg.action_semantics!r}"
        )
    files = manifest.get("sha256")
    if not isinstance(files, dict) or not files:
        raise ValueError("export_manifest.json must contain a non-empty sha256 map")
    if flux_cfg.verify_checksums:
        for rel_name, expected_hash in files.items():
            target = resolve_local_snapshot_path(
                weights_dir, rel_name, field_name=f"export_manifest.sha256[{rel_name!r}]", expect_dir=False
            )
            actual_hash = sha256_file(target)
            if actual_hash != expected_hash:
                raise ValueError(
                    f"Snapshot checksum mismatch for {rel_name}: expected {expected_hash}, got {actual_hash}"
                )
    return manifest


def _load_upstream_config_dict(model_dir: Path, runtime: str) -> tuple[Path, dict[str, Any]]:
    if runtime == "flux_action" and (model_dir / "config.native.json").is_file():
        cfg_path = model_dir / "config.native.json"
    else:
        cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Checkpoint configuration file is missing: {cfg_path}")
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Checkpoint configuration must be a JSON object: {cfg_path}")
    return cfg_path, data


def _extract_state_vector(obs: Mapping[str, Any], gripper_cal: GripperCalibration) -> list[float]:
    proprio = obs["proprio"]
    joints = proprio["joint_pos"]
    gripper = proprio["gripper"]
    if len(joints) != 6 or not all(_is_finite_real(v) for v in joints):
        raise ValueError("Observation proprio.joint_pos must contain 6 finite values")
    if not _is_finite_real(gripper):
        raise ValueError("Observation proprio.gripper must be finite")
    return [float(v) for v in joints] + [gripper_cal.apply_state(float(gripper))]


def _decode_jpeg_to_chw_uint8(b64_jpeg: str, *, verify_hw: bool) -> Any:
    import numpy as np
    from PIL import Image
    import torch

    raw = base64.b64decode(b64_jpeg)
    with Image.open(io.BytesIO(raw)) as img:
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Decoded image must be HWC RGB, got shape {arr.shape}")
    if verify_hw and (arr.shape[0], arr.shape[1]) != EXPECTED_IMAGE_HW:
        raise ValueError(
            f"Expected {EXPECTED_IMAGE_HW[1]}x{EXPECTED_IMAGE_HW[0]} competition image, got {arr.shape[1]}x{arr.shape[0]}"
        )
    # Return CPU uint8 CHW (3, H, W) per BFL docs/setup.md numerical note.
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def _resolve_torch_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"flux.device={requested!r} requested CUDA, but torch.cuda.is_available() is False")
    return requested


class _FluxActionRuntimeRunner:
    """Offline runner for standalone ``black-forest-labs/flux-action`` exports."""

    def __init__(self, flux_cfg: FluxBackendConfig, upstream_cfg: Mapping[str, Any]) -> None:
        self._cfg = flux_cfg
        self._upstream_cfg = dict(upstream_cfg)
        self._device = _resolve_torch_device(flux_cfg.device)
        self._camera_batch_keys = tuple(upstream_cfg["camera_keys"])

        os.environ.setdefault("F3_NATTEN_BACKEND", flux_cfg.natten_backend)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        try:
            import torch
            from flux_action.models.text_encoder import load_text_encoder
            from flux_action.models.video_vae import load_video_vae
            from flux_action.policy import FluxActionPolicy
        except ImportError as exc:
            raise RuntimeError(
                "flux.runtime='flux_action' requires the standalone 'flux_action' package "
                "(not preinstalled in rc-policy-v13; use runtime='lerobot_flux3' for judged runs "
                "or vendor/install flux_action explicitly)."
            ) from exc

        vae = load_video_vae(str(flux_cfg.video_vae_path), device="cpu", compile_model=False)
        text_encoder = load_text_encoder(str(flux_cfg.text_encoder_dir), device="cpu", compile_model=False)
        policy = FluxActionPolicy.from_pretrained(
            str(flux_cfg.model_dir),
            video_vae=vae,
            text_encoder=text_encoder,
            device=self._device,
        )
        # Apply explicit sampler settings if not baked into the export (training exports omit them).
        policy.config.sampler = flux_cfg.sampler.name
        policy.config.num_inference_steps = flux_cfg.sampler.num_inference_steps
        policy.config.sampler_shift = flux_cfg.sampler.sampler_shift
        policy.config.guidance_scale = flux_cfg.sampler.guidance_scale
        policy.config.guidance_scale_action = flux_cfg.sampler.guidance_scale_action
        policy.config.inference_seed = flux_cfg.sampler.inference_seed
        policy.config.attn_mode = flux_cfg.attn_mode
        policy.config.validate_inference()

        if flux_cfg.offload_text_encoder:
            policy.set_text_encoder_offload(True)
        if flux_cfg.prepare_inference and self._device.startswith("cuda"):
            policy.prepare_inference(compile=flux_cfg.compile_dit)

        self._torch = torch
        self._policy = policy.eval()

    def reset(self, episode_id: str) -> None:
        del episode_id
        self._policy.reset()

    def predict_raw_chunk(self, obs: Mapping[str, Any], state_vec: list[float]) -> list[list[float]]:
        torch = self._torch
        batch: dict[str, Any] = {
            "state": torch.tensor([state_vec], dtype=torch.float32, device=self._device),
            "task": [str(obs["instruction"])],
        }
        for canonical_view, batch_key in zip(self._cfg.camera_keys, self._camera_batch_keys, strict=True):
            if canonical_view.startswith("goal_"):
                b64_img = obs["goal"][canonical_view.removeprefix("goal_")]
            else:
                b64_img = obs["images"][canonical_view]
            chw = _decode_jpeg_to_chw_uint8(b64_img, verify_hw=self._cfg.verify_image_hw)
            batch[batch_key] = chw.unsqueeze(0).to(self._device)

        with torch.inference_mode():
            chunk = self._policy.predict_action_chunk(batch)  # (1, K, 7) float32
        rows = chunk[0, : self._cfg.chunk_size].detach().cpu().float().tolist()
        return [[float(v) for v in row] for row in rows]


class _LeRobotFlux3RuntimeRunner:
    """Offline runner for ``lerobot.policies.flux3.Flux3Policy`` (built into ``rc-policy-v13``)."""

    def __init__(self, flux_cfg: FluxBackendConfig, upstream_cfg: Mapping[str, Any]) -> None:
        self._cfg = flux_cfg
        self._upstream_cfg = dict(upstream_cfg)
        self._device = _resolve_torch_device(flux_cfg.device)
        self._camera_batch_keys = tuple(upstream_cfg["camera_keys"])

        os.environ.setdefault("F3_NATTEN_BACKEND", flux_cfg.natten_backend)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        try:
            import torch
            from lerobot.policies.flux3.configuration_flux3 import Flux3Config
            from lerobot.policies.flux3.modeling_flux3 import Flux3Policy
            from lerobot.policies.flux3.processor_flux3 import make_flux3_pre_post_processors_from_pretrained
        except ImportError as exc:
            raise RuntimeError(
                "flux.runtime='lerobot_flux3' requires lerobot>=0.7.0 with flux3 support and torch "
                "(available in the judged rc-policy-v13 image)."
            ) from exc

        cfg = Flux3Config.from_pretrained(str(flux_cfg.model_dir), local_files_only=True)
        # Override external encoder references with strictly local snapshot paths (KSI-009).
        cfg.video_vae_id = str(flux_cfg.video_vae_path)
        cfg.text_encoder_id = str(flux_cfg.text_encoder_dir)
        cfg.attn_mode = flux_cfg.attn_mode
        cfg.compile_model = flux_cfg.compile_dit
        cfg.sampler = flux_cfg.sampler.name
        cfg.num_inference_steps = flux_cfg.sampler.num_inference_steps
        cfg.sampler_shift = flux_cfg.sampler.sampler_shift
        cfg.guidance_scale = flux_cfg.sampler.guidance_scale
        cfg.guidance_scale_action = flux_cfg.sampler.guidance_scale_action
        cfg.inference_seed = flux_cfg.sampler.inference_seed
        # Handle lerobot 0.7.0 (torch.dtype) vs earlier commit (str).
        if isinstance(cfg.dtype, torch.dtype):
            cfg.dtype = getattr(torch, flux_cfg.dtype)
        else:
            cfg.dtype = flux_cfg.dtype

        policy = Flux3Policy.from_pretrained(
            str(flux_cfg.model_dir),
            config=cfg,
            local_files_only=True,
        )

        if flux_cfg.adapter_dir is not None:
            adapter_cfg_path = flux_cfg.adapter_dir / "adapter_config.json"
            if not adapter_cfg_path.is_file():
                raise FileNotFoundError(f"PEFT adapter_config.json missing: {adapter_cfg_path}")
            from peft import PeftModel

            policy = PeftModel.from_pretrained(
                policy,
                str(flux_cfg.adapter_dir),
                local_files_only=True,
            )

        policy = policy.to(self._device).eval()

        # Load saved local pre/postprocessors if bundled (optional for raw frame-mode checkpoints).
        pre_path = flux_cfg.model_dir / "policy_preprocessor.json"
        post_path = flux_cfg.model_dir / "policy_postprocessor.json"
        if pre_path.is_file() and post_path.is_file():
            self._pre, self._post = make_flux3_pre_post_processors_from_pretrained(
                cfg,
                str(flux_cfg.model_dir),
                preprocessor_overrides={"device_processor": {"device": self._device}},
            )
        elif pre_path.is_file() or post_path.is_file():
            raise ValueError("Incomplete processor bundle: both policy_preprocessor.json and policy_postprocessor.json are required")
        else:
            self._pre = None
            self._post = None

        self._torch = torch
        self._policy = policy

    def reset(self, episode_id: str) -> None:
        del episode_id
        self._policy.reset()
        if self._pre is not None and hasattr(self._pre, "reset"):
            self._pre.reset()
        if self._post is not None and hasattr(self._post, "reset"):
            self._post.reset()

    def predict_raw_chunk(self, obs: Mapping[str, Any], state_vec: list[float]) -> list[list[float]]:
        torch = self._torch
        batch: dict[str, Any] = {
            "observation.state": torch.tensor([state_vec], dtype=torch.float32, device=self._device),
            "task": [str(obs["instruction"])],
        }
        for canonical_view, batch_key in zip(self._cfg.camera_keys, self._camera_batch_keys, strict=True):
            if canonical_view.startswith("goal_"):
                b64_img = obs["goal"][canonical_view.removeprefix("goal_")]
            else:
                b64_img = obs["images"][canonical_view]
            chw = _decode_jpeg_to_chw_uint8(b64_img, verify_hw=self._cfg.verify_image_hw)
            # CPU float32 / 255.0 per BFL numerical note for LeRobot float camera expectations.
            batch[batch_key] = (chw.float() / 255.0).unsqueeze(0).to(self._device)

        if self._pre is not None:
            batch = self._pre(batch)
        with torch.inference_mode():
            chunk = self._policy.predict_action_chunk(batch)  # (1, K, 7)
        if self._post is not None:
            chunk = self._post(chunk)
        rows = chunk[0, : self._cfg.chunk_size].detach().cpu().float().tolist()
        return [[float(v) for v in row] for row in rows]


def _default_runtime_loader(flux_cfg: FluxBackendConfig, upstream_cfg: Mapping[str, Any]) -> Any:
    if flux_cfg.runtime == "lerobot_flux3":
        return _LeRobotFlux3RuntimeRunner(flux_cfg, upstream_cfg)
    if flux_cfg.runtime == "flux_action":
        return _FluxActionRuntimeRunner(flux_cfg, upstream_cfg)
    raise ValueError(f"Unsupported flux.runtime: {flux_cfg.runtime!r}")


class FluxBackend:
    """Offline FLUX.3 Action backend implementing ``policy.backends.base.ActionBackend``."""

    def __init__(
        self,
        *,
        runtime_loader: Callable[[FluxBackendConfig, Mapping[str, Any]], Any] | None = None,
    ) -> None:
        self._runtime_loader = runtime_loader or _default_runtime_loader
        self._cfg: FluxBackendConfig | None = None
        self._upstream_cfg: dict[str, Any] | None = None
        self._manifest: dict[str, Any] | None = None
        self._runner: Any = None
        self._tracker = CommandTargetTracker(HOME_Q)
        self._episode_id: str | None = None

    @property
    def config(self) -> FluxBackendConfig | None:
        return self._cfg

    @property
    def tracker(self) -> CommandTargetTracker:
        return self._tracker

    def load(self, weights_dir: Path, config: Mapping[str, Any]) -> None:
        # Failed reloads must clear any previously loaded state.
        self._cfg = None
        self._upstream_cfg = None
        self._manifest = None
        self._runner = None
        self._episode_id = None
        self._tracker.reset(None)

        flux_cfg = parse_flux_config(weights_dir, config)
        _, upstream_cfg = _load_upstream_config_dict(flux_cfg.model_dir, flux_cfg.runtime)
        validate_upstream_checkpoint_config(flux_cfg, upstream_cfg)
        manifest = verify_export_manifest(weights_dir, flux_cfg)

        runner = self._runtime_loader(flux_cfg, upstream_cfg)

        self._cfg = flux_cfg
        self._upstream_cfg = upstream_cfg
        self._manifest = manifest
        self._runner = runner
        self._tracker.reset(None)

    def reset(self, episode_id: str) -> None:
        if self._runner is None or self._cfg is None:
            raise RuntimeError("FluxBackend has not been loaded")
        self._episode_id = episode_id
        self._tracker.reset(episode_id)
        self._runner.reset(episode_id)

    def _decode_predicted_rows(self, raw_rows: Sequence[Sequence[float]]) -> list[list[float]]:
        assert self._cfg is not None
        if not raw_rows or len(raw_rows) > self._cfg.chunk_size:
            raise ValueError(
                f"FLUX runner returned {len(raw_rows)} rows; expected 1..{self._cfg.chunk_size}"
            )
        decoded: list[list[float]] = []
        for row_idx, row in enumerate(raw_rows):
            if len(row) != UR12E_ACTION_DIM:
                raise ValueError(
                    f"FLUX runner row {row_idx} has length {len(row)}, expected {UR12E_ACTION_DIM}"
                )
            if not all(_is_finite_real(v) for v in row):
                raise ValueError(f"FLUX runner produced non-finite values at row {row_idx}")
            joints = [float(v) for v in row[:6]]
            gripper = self._cfg.gripper_calibration.apply_action(float(row[6]))
            if self._cfg.action_semantics == "event_increments":
                # Direct event increments: track applied target without double-differencing.
                applied_deltas = self._tracker.apply_increment(joints)
                decoded.append(applied_deltas + [gripper])
            elif self._cfg.action_semantics == "absolute_joint_targets":
                # Convert predicted absolute targets against tracked commanded target (starting from HOME_Q).
                applied_deltas = self._tracker.target_to_increment(joints)
                decoded.append(applied_deltas + [gripper])
            else:
                raise ValueError(f"Unsupported action_semantics: {self._cfg.action_semantics!r}")
        return decoded

    def predict_actions(self, obs: Mapping[str, Any]) -> list[list[float]]:
        if self._runner is None or self._cfg is None:
            raise RuntimeError("FluxBackend has not been loaded")
        episode_id = obs.get("episode_id")
        if self._episode_id != episode_id:
            self.reset(str(episode_id))
        state_vec = _extract_state_vector(obs, self._cfg.gripper_calibration)
        raw_rows = self._runner.predict_raw_chunk(obs, state_vec)
        return self._decode_predicted_rows(raw_rows)
