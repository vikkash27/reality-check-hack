"""Convert backend command rows to the schema-v3 wire action.

This clamps per-step joint increments and gripper range only. It does NOT
reproduce joint-target clipping or the simulator's Jacobian-based speed scaling,
and it does not infer or track the commanded joint target.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from numbers import Real
from typing import Any

from rc_sdk.contract import MAX_JOINT_DELTA


def _finite_number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Backend commands must contain finite numbers, not booleans or strings")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError("Backend commands must contain finite numbers") from exc
    if not math.isfinite(result):
        raise ValueError("Backend commands must contain finite numbers")
    return result


def format_actions(
    rows: Sequence[Sequence[float]],
    max_actions: int = 16,
    *,
    on_clip: Callable[[int, int, float, float], None] | None = None,
) -> dict[str, Any]:
    """Validate every row before returning an action and reporting clips.

    ``on_clip(row_index, channel_index, original, applied)`` runs only after the
    whole chunk validates. Channel 6 is the gripper. Diagnostics stay out of the
    wire action so the runner sees no unsupported action fields.
    """
    if type(max_actions) is not int or not 1 <= max_actions <= 16:
        raise ValueError("max_actions must be an integer from 1 to 16")
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise ValueError("Backend must return a sequence of command rows")
    if not 1 <= len(rows) <= max_actions <= 16:
        raise ValueError(f"Backend must return 1..{max_actions} command rows")
    actions = []
    clips = []
    for row_index, row in enumerate(rows):
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence) or len(row) != 7:
            raise ValueError("Every backend row must contain six joint increments and one gripper value")
        values = [_finite_number(value) for value in row]
        applied = [max(-MAX_JOINT_DELTA, min(MAX_JOINT_DELTA, v)) for v in values[:6]]
        applied.append(max(0.0, min(1.0, values[6])))
        clips.extend((row_index, channel, old, new)
                     for channel, (old, new) in enumerate(zip(values, applied)) if old != new)
        actions.append({
            "type": "joint_delta",
            "values": applied[:6],
            "gripper": applied[6],
        })
    if on_clip is not None:
        for event in clips:
            on_clip(*event)
    if len(actions) == 1:
        return actions[0]
    return {"type": "action_chunk", "actions": actions, "chunk_len": len(actions)}
