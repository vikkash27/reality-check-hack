"""UR12e training data contract, proxy-increment conversion, and train-only normalization.

Aligned with DATA-01 audit (w3joe/reality-check-dataset @ 39a058fa0a71ab0ae60dbdc14a83bab9e4964551):
  - Real dataset ``action[t, :6] == observation.state[t+1, :6]`` (achieved next
    measured joint positions, NOT captured historical controller targets).
  - Differences between successive achieved targets are explicitly marked as
    ``real_achieved_proxy_increments``, not ground-truth historical commands.
  - 14 of 90 episodes (all autonomous rollouts) do not start at ``HOME_Q``;
    filtered out by default unless explicit trimming is opted in.
  - Real gripper open maximum (~0.8) differs from simulator open (1.0), but we
    do NOT infer physical gripper calibration from open maxima alone.
  - Normalization statistics are fit strictly on ``split == "train"`` episodes.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from policy.backends.flux import (
    ELBOW_JOINT_INDEX,
    ELBOW_LIMIT_RAD,
    HOME_Q,
    JOINT_LIMIT_RAD,
    JOINT_NAMES,
    STEP_LIMIT_RAD,
    UR12E_ACTION_DIM,
    UR12E_EMBODIMENT,
    UR12E_FPS,
    UR12E_STATE_DIM,
    clamp_event_step,
)

DEFAULT_HOME_TOL_RAD = 0.01
DEGENERATE_SPAN = 1e-6
DEFAULT_NORMALIZATION_CLIP = 6.0


@dataclass(frozen=True)
class ProxyConversionResult:
    """Result of converting achieved absolute joint targets to event-increment proxies."""

    raw_increments: list[list[float]]
    applied_increments: list[list[float]]
    clipped_mask: list[bool]
    target_after: list[list[float]]
    max_final_target_error_rad: float
    clipped_steps: int
    label_provenance: str = "real_achieved_proxy_increments"
    is_proxy: bool = True


def abs_achieved_to_proxy_increments(
    actions_abs: Sequence[Sequence[float]],
    *,
    start_target: Sequence[float] = HOME_Q,
    recover: bool = True,
) -> ProxyConversionResult:
    """Convert achieved next absolute joint positions ``(T, 6)`` into proxy event increments.

    Explicitly marked as proxy labels because ``w3joe/reality-check-dataset`` stores
    achieved next states (``action[t, :6] == state[t+1, :6]``), so true historical
    commanded increments and servo-lag compensation cannot be recovered from rows alone.

    ``recover=True`` computes ``raw[t] = desired[t] - target_before[t]`` and clamps to
    ``±0.05 rad`` / joint limits so clipped motion catches up on later steps.
    ``recover=False`` computes raw successive differences ``desired[t] - desired[t-1]``.
    """
    if len(start_target) != 6 or not all(math.isfinite(float(v)) for v in start_target):
        raise ValueError("start_target must contain 6 finite joint values")
    if not actions_abs:
        raise ValueError("actions_abs must contain at least one step")

    target = [float(v) for v in start_target]
    prev_desired = [float(v) for v in start_target]
    raw_list: list[list[float]] = []
    applied_list: list[list[float]] = []
    clipped_mask: list[bool] = []
    after_list: list[list[float]] = []
    clipped_steps = 0

    for step_idx, row in enumerate(actions_abs):
        if len(row) != 6 or not all(math.isfinite(float(v)) for v in row):
            raise ValueError(f"actions_abs[{step_idx}] must contain 6 finite radian values")
        desired = [float(v) for v in row]
        raw = [
            desired[j] - (target[j] if recover else prev_desired[j])
            for j in range(6)
        ]
        applied = clamp_event_step(raw, target)
        target = [target[j] + applied[j] for j in range(6)]
        was_clipped = any(abs(applied[j] - raw[j]) > 1e-9 for j in range(6))
        if was_clipped:
            clipped_steps += 1
        raw_list.append(raw)
        applied_list.append(applied)
        clipped_mask.append(was_clipped)
        after_list.append(list(target))
        prev_desired = desired

    last_desired = [float(v) for v in actions_abs[-1]]
    max_final_err = max(abs(after_list[-1][j] - last_desired[j]) for j in range(6))
    return ProxyConversionResult(
        raw_increments=raw_list,
        applied_increments=applied_list,
        clipped_mask=clipped_mask,
        target_after=after_list,
        max_final_target_error_rad=max_final_err,
        clipped_steps=clipped_steps,
    )


def build_event_action_rows(
    actions_abs_7d: Sequence[Sequence[float]],
    *,
    start_target: Sequence[float] = HOME_Q,
    recover: bool = True,
    gripper_scale: float = 1.0,
    gripper_offset: float = 0.0,
) -> tuple[list[list[float]], ProxyConversionResult]:
    """Build 7-channel event rows: 6 proxy joint increments + absolute gripper.

    Default ``gripper_scale=1.0, gripper_offset=0.0`` preserves recorded gripper
    values without inferring physical calibration from open maxima alone.
    """
    if not (math.isfinite(gripper_scale) and gripper_scale > 0.0 and math.isfinite(gripper_offset)):
        raise ValueError("gripper_scale must be finite > 0 and gripper_offset finite")
    joint_rows = []
    grippers = []
    for idx, row in enumerate(actions_abs_7d):
        if len(row) != UR12E_ACTION_DIM or not all(math.isfinite(float(v)) for v in row):
            raise ValueError(f"actions_abs_7d[{idx}] must contain 7 finite values")
        joint_rows.append([float(v) for v in row[:6]])
        g = max(0.0, min(1.0, float(row[6]) * gripper_scale + gripper_offset))
        grippers.append(g)

    conv = abs_achieved_to_proxy_increments(joint_rows, start_target=start_target, recover=recover)
    rows_7d = [conv.applied_increments[i] + [grippers[i]] for i in range(len(grippers))]
    return rows_7d, conv


@dataclass(frozen=True)
class EpisodeFilterDecision:
    accepted: bool
    reasons: tuple[str, ...]
    start_frame: int = 0


def filter_episode_for_training(
    episode_meta: Mapping[str, Any],
    *,
    min_frames: int = 17,
    require_split: str | None = "train",
    require_home_start: bool = True,
    home_tol_rad: float = DEFAULT_HOME_TOL_RAD,
    allow_off_home_trim: bool = False,
    reject_human_in_workspace: bool = False,
    max_clipped_frac: float = 0.25,
    max_final_target_error_rad: float = 1e-3,
    allowed_outcomes: tuple[str, ...] = ("task_success",),
) -> EpisodeFilterDecision:
    """Filter an audited DATA-01 episode manifest row for infeasible/reset/off-home cases."""
    reasons: list[str] = []
    split = episode_meta.get("split")
    if require_split is not None and split != require_split:
        reasons.append(f"split={split!r}!=required({require_split!r})")

    outcome = episode_meta.get("observed_outcome")
    if outcome not in allowed_outcomes:
        reasons.append(f"outcome={outcome!r}_not_allowed")

    if reject_human_in_workspace and episode_meta.get("human_in_workspace") is True:
        reasons.append("human_in_workspace")

    frames = episode_meta.get("frames")
    if type(frames) is not int or frames < min_frames:
        reasons.append(f"too_short({frames}<{min_frames})")

    final_err = episode_meta.get("max_final_target_error_rad", 0.0)
    if not isinstance(final_err, (int, float)) or not math.isfinite(final_err) or final_err > max_final_target_error_rad:
        reasons.append(f"infeasible_final_target_error({final_err})")

    clipped_frac = episode_meta.get("clipped_frac", 0.0)
    if not isinstance(clipped_frac, (int, float)) or not math.isfinite(clipped_frac) or clipped_frac > max_clipped_frac:
        reasons.append(f"excessive_clipping({clipped_frac}>{max_clipped_frac})")

    dev0 = episode_meta.get("state0_max_dev_from_home_rad")
    starts_at_home = episode_meta.get("starts_at_home")
    if starts_at_home is None and isinstance(dev0, (int, float)):
        starts_at_home = dev0 <= home_tol_rad
    start_frame = 0
    if not starts_at_home:
        if require_home_start and not allow_off_home_trim:
            reasons.append(f"off_home_start(dev={dev0})")
        elif allow_off_home_trim:
            caught = episode_meta.get("steps_until_target_matches_demo")
            if type(caught) is not int or caught < 0:
                reasons.append("off_home_never_converged")
            elif type(frames) is int and frames - caught < min_frames:
                reasons.append(f"off_home_trimmed_too_short({frames - caught}<{min_frames})")
            else:
                start_frame = caught

    return EpisodeFilterDecision(
        accepted=not reasons,
        reasons=tuple(reasons),
        start_frame=start_frame,
    )


def _linear_percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Linear-interpolation percentile matching ``numpy.percentile`` on sorted float values."""
    if not sorted_values:
        raise ValueError("Cannot compute percentile of empty sequence")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (pct / 100.0) * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo]) * (1.0 - frac) + float(sorted_values[hi]) * frac


def compute_train_only_normalization(
    train_states: Sequence[Sequence[float]],
    train_actions: Sequence[Sequence[float]],
    *,
    clip: float = DEFAULT_NORMALIZATION_CLIP,
    label_provenance: str = "real_achieved_proxy_increments",
) -> dict[str, Any]:
    """Fit q01/q99 and mean/std normalization statistics strictly on training rows.

    Unlike upstream ``flux-action index-lerobot`` (which pools train+val), this
    computes statistics strictly from training-split frames to prevent split leakage.
    """
    if not train_states or not train_actions:
        raise ValueError("train_states and train_actions must be non-empty")
    if len(train_states) != len(train_actions):
        raise ValueError("train_states and train_actions must have the same number of rows")
    if not math.isfinite(clip) or clip <= 0.0:
        raise ValueError("clip must be finite and positive")

    def summarize(rows: Sequence[Sequence[float]], expected_dim: int, name: str) -> dict[str, list[float]]:
        cols: list[list[float]] = [[] for _ in range(expected_dim)]
        for r_idx, row in enumerate(rows):
            if len(row) != expected_dim:
                raise ValueError(f"{name}[{r_idx}] expected width {expected_dim}, got {len(row)}")
            for c_idx, raw_val in enumerate(row):
                val = float(raw_val)
                if not math.isfinite(val):
                    raise ValueError(f"{name}[{r_idx}][{c_idx}] is non-finite")
                cols[c_idx].append(val)
        q01, q99, mean, std = [], [], [], []
        for col in cols:
            s = sorted(col)
            lo = _linear_percentile(s, 1.0)
            hi = _linear_percentile(s, 99.0)
            m = sum(col) / len(col)
            var = sum((x - m) ** 2 for x in col) / len(col)
            q01.append(lo)
            q99.append(hi)
            mean.append(m)
            std.append(math.sqrt(var))
        return {"q01": q01, "q99": q99, "mean": mean, "std": std}

    return {
        "format_version": 1,
        "split_scope": "train_only",
        "embodiment": UR12E_EMBODIMENT,
        "fps": UR12E_FPS,
        "joint_names": list(JOINT_NAMES),
        "label_provenance": label_provenance,
        "clip": float(clip),
        "degenerate_span": DEGENERATE_SPAN,
        "n_frames": len(train_states),
        "state": summarize(train_states, UR12E_STATE_DIM, "train_states"),
        "action": summarize(train_actions, UR12E_ACTION_DIM, "train_actions"),
    }


def normalize_range(values: Sequence[float], stats: Mapping[str, Sequence[float]], clip: float = DEFAULT_NORMALIZATION_CLIP) -> list[float]:
    """Match upstream FLUX ``processing.normalization.normalize`` formula."""
    q01 = stats["q01"]
    q99 = stats["q99"]
    if len(values) != len(q01) or len(values) != len(q99):
        raise ValueError("Normalization width mismatch")
    out: list[float] = []
    for x, lo, hi in zip(values, q01, q99, strict=True):
        span = hi - lo if (hi - lo) > DEGENERATE_SPAN else 1.0
        norm = 2.0 * (float(x) - float(lo)) / span - 1.0
        out.append(max(-clip, min(clip, norm)))
    return out


def denormalize_range(values: Sequence[float], stats: Mapping[str, Sequence[float]]) -> list[float]:
    """Inverse of ``normalize_range`` inside the clip range."""
    q01 = stats["q01"]
    q99 = stats["q99"]
    if len(values) != len(q01) or len(values) != len(q99):
        raise ValueError("Denormalization width mismatch")
    out: list[float] = []
    for x, lo, hi in zip(values, q01, q99, strict=True):
        span = hi - lo if (hi - lo) > DEGENERATE_SPAN else 1.0
        out.append((float(x) + 1.0) * span / 2.0 + float(lo))
    return out


def verify_no_double_differencing(
    *,
    action_semantics: str,
    runtime: str,
    upstream_action_param: str,
    use_relative_actions: bool = False,
) -> None:
    """Shared training/export/inference guard against double-differencing UR12e actions."""
    if action_semantics == "event_increments":
        if runtime == "flux_action" and upstream_action_param != "absolute":
            raise ValueError(
                f"Double-differencing rejected: event_increments with flux_action requires "
                f"action_parameterization='absolute', got {upstream_action_param!r}"
            )
        if runtime == "lerobot_flux3" and (upstream_action_param != "absolute" or use_relative_actions):
            raise ValueError(
                f"Double-differencing rejected: event_increments with lerobot_flux3 requires "
                f"action_representation='absolute' and use_relative_actions=False, "
                f"got {upstream_action_param!r} / {use_relative_actions!r}"
            )
    elif action_semantics == "absolute_joint_targets":
        if runtime == "flux_action" and upstream_action_param == "joint_delta":
            raise ValueError(
                "absolute_joint_targets must not pair with flux_action joint_delta "
                "(inference integrates onto measured state instead of commanded target)"
            )
        if runtime == "lerobot_flux3" and (upstream_action_param == "delta" or use_relative_actions):
            raise ValueError(
                "absolute_joint_targets must not pair with lerobot_flux3 delta/relative mode"
            )
    else:
        raise ValueError(f"Unsupported action_semantics: {action_semantics!r}")
