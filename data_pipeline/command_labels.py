"""Event-command labels from absolute joint rows; standard library only.

Contract `rc-proxy-increment-v1` (configs/data/command_labels_v1.json):

- A label row is seven floats: six commanded-target increments in radians, then an
  absolute gripper target. Row t moves the commanded target from target[t-1] to the
  dataset's absolute row action[t]; target[-1] is HOME_Q.
- For `w3joe/reality-check-dataset` v3.0 the absolute rows are the next *measured*
  joint positions (action[t] == state[t+1]), so increments are achieved-motion
  proxies, not recovered controller commands.
- A row is usable only when the event boundary would apply it unchanged: no per-joint
  clamp, no joint-target clamp, no TCP/elbow speed scaling and a finite gripper value
  in [0, 1]. Unusable rows are excluded, never clipped and kept.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

CONTRACT_ID = "rc-proxy-increment-v1"
FPS = 20
CONTROL_DT = 1.0 / FPS
HOME_Q = (-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307)
JOINT_STEP_LIMIT = 0.05
JOINT_TARGET_LIMITS = ((-6.28319, 6.28319), (-6.28319, 6.28319), (-2.792526803190927, 2.792526803190927),
                       (-6.28319, 6.28319), (-6.28319, 6.28319), (-6.28319, 6.28319))
HOME_START_TOLERANCE = 0.01
TIMESTAMP_TOLERANCE = 1e-4
IDLE_TOLERANCE = 1e-4

FLAG_NONFINITE = "nonfinite"
FLAG_UNDEFINED_INITIAL_TARGET = "undefined_initial_target"
FLAG_JOINT_STEP_CLAMP = "joint_step_clamp"
FLAG_TARGET_LIMIT = "target_limit"
FLAG_SPEED_SCALED = "speed_scaled"
FLAG_GRIPPER_RANGE = "gripper_out_of_range"
FLAG_TIMESTAMP_GAP = "timestamp_gap"
EXCLUDING_FLAGS = (FLAG_NONFINITE, FLAG_UNDEFINED_INITIAL_TARGET, FLAG_JOINT_STEP_CLAMP, FLAG_TARGET_LIMIT,
                   FLAG_SPEED_SCALED, FLAG_GRIPPER_RANGE, FLAG_TIMESTAMP_GAP)

Row = Sequence[float]
# (target before step, joint increment) -> scale in (0, 1]; the engine's SpeedScaler.scale_step.
SpeedScale = Callable[[Sequence[float], Sequence[float]], float]


def _finite(values: Row) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


def starts_at_home(state0: Row, tolerance: float = HOME_START_TOLERANCE) -> bool:
    return max(abs(float(s) - h) for s, h in zip(state0[:6], HOME_Q)) <= tolerance


def proxy_increments(actions: Sequence[Row], initial_target: Row = HOME_Q) -> list[list[float]]:
    """Seven-channel rows: action[t][:6] - action[t-1][:6] (action[-1] = initial_target), action[t][6]."""
    rows, previous = [], [float(v) for v in initial_target[:6]]
    for action in actions:
        current = [float(v) for v in action[:6]]
        rows.append([c - p for c, p in zip(current, previous)] + [float(action[6])])
        previous = current
    return rows


def apply_event_boundary(target: Row, increment: Row,
                         speed_scale: SpeedScale | None = None) -> tuple[list[float], list[float], dict[str, bool]]:
    """Apply one joint increment exactly as api.md describes: per-joint clamp, joint-target clamp, then one
    TCP/elbow speed factor. Returns (new target, applied increment, which limits acted)."""
    start = [float(v) for v in target[:6]]
    clamped = [min(JOINT_STEP_LIMIT, max(-JOINT_STEP_LIMIT, float(v))) for v in increment[:6]]
    proposed = [min(hi, max(lo, s + c)) for s, c, (lo, hi) in zip(start, clamped, JOINT_TARGET_LIMITS)]
    applied = [p - s for p, s in zip(proposed, start)]
    limited = {
        FLAG_JOINT_STEP_CLAMP: any(c != float(v) for c, v in zip(clamped, increment[:6])),
        FLAG_TARGET_LIMIT: any(abs(a - c) > 1e-12 for a, c in zip(applied, clamped)),
        FLAG_SPEED_SCALED: False,
    }
    if speed_scale is not None:
        scale = float(speed_scale(start, applied))
        if scale < 1.0:
            limited[FLAG_SPEED_SCALED] = True
            applied = [scale * a for a in applied]
    return [s + a for s, a in zip(start, applied)], applied, limited


def transition_flags(actions: Sequence[Row], state0: Row, timestamps: Sequence[float] | None = None,
                     speed_scale: SpeedScale | None = None) -> list[set[str]]:
    """Per-row reasons a proxy label is not an exact, unmodified event command.

    Each row is judged against the proxy target the data implies (the previous absolute row, or HOME_Q at
    t = 0), so one bad row does not invalidate every later row of the episode."""
    flags: list[set[str]] = []
    home = starts_at_home(state0)
    previous: list[float] = list(HOME_Q)
    for t, action in enumerate(actions):
        reasons: set[str] = set()
        if not _finite(action) or len(action) != 7:
            reasons.add(FLAG_NONFINITE)
            flags.append(reasons)
            continue
        if t == 0 and not home:
            reasons.add(FLAG_UNDEFINED_INITIAL_TARGET)
        increment = [float(a) - p for a, p in zip(action[:6], previous)]
        _, _, limited = apply_event_boundary(previous, increment, speed_scale)
        reasons.update(k for k, v in limited.items() if v)
        if not 0.0 <= float(action[6]) <= 1.0:
            reasons.add(FLAG_GRIPPER_RANGE)
        if timestamps is not None and t > 0 and abs(timestamps[t] - timestamps[t - 1] - CONTROL_DT) > TIMESTAMP_TOLERANCE:
            reasons.add(FLAG_TIMESTAMP_GAP)
        flags.append(reasons)
        previous = [float(a) for a in action[:6]]
    return flags


def replay_from_home(increments: Sequence[Row],
                     speed_scale: SpeedScale | None = None) -> tuple[list[list[float]], list[dict[str, bool]]]:
    """Accumulate increments from HOME_Q through the event boundary; targets[t] is the target after row t."""
    target, targets, limits = list(HOME_Q), [], []
    for row in increments:
        target, _, limited = apply_event_boundary(target, row, speed_scale)
        targets.append(target)
        limits.append(limited)
    return targets, limits


def is_idle(row: Row, previous_gripper: float | None) -> bool:
    return (max(abs(float(v)) for v in row[:6]) < IDLE_TOLERANCE
            and (previous_gripper is None or abs(float(row[6]) - previous_gripper) < IDLE_TOLERANCE))


def chunk_starts(usable: Sequence[bool], horizon: int) -> list[int]:
    """Frames t whose rows t..t+horizon-1 that exist in the episode are all usable.

    Rows past the episode end are padding (masked by the consumer), not excluded rows."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    n, bad_after, starts = len(usable), [0] * (len(usable) + 1), []
    for t in range(n - 1, -1, -1):
        bad_after[t] = bad_after[t + 1] + (0 if usable[t] else 1)
    for t in range(n):
        end = min(n, t + horizon)
        if bad_after[t] - bad_after[end] == 0:
            starts.append(t)
    return starts
