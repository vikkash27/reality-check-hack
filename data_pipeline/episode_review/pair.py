"""Read paired post-step physics journals from training.action_corrections.v3.diagnose."""

import itertools
import json
import math
import re
import struct
from hashlib import sha256
from pathlib import Path


def _label(value=None, provenance="unknown", source=None):
    if value is None:
        return {
            "value": None,
            "provenance": "unknown",
            "confidence": "unknown",
            "source": source,
        }
    return {
        "value": value,
        "provenance": provenance,
        "confidence": "high" if provenance == "measured" else "medium",
        "source": source,
    }


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _vector(value, length):
    return (
        isinstance(value, list)
        and len(value) == length
        and all(_number(v) for v in value)
    )


def _digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode()).hexdigest()


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def _commands(rows):
    """Match the native applied-row digest (seven little-endian float64 values per step)."""
    digest = sha256()
    previous = None
    complete = bool(rows)
    for row in rows:
        action, command = row.get("applied"), row.get("command")
        if not _vector(action, 7) or not 0 <= action[6] <= 1:
            return None, False
        if any(abs(delta) > 0.050001 for delta in action[:6]):
            complete = False
        digest.update(struct.pack("<7d", *action))
        if not _vector(command, 6) or not _vector(row.get("q"), 6):
            complete = False
        elif previous is not None:
            complete &= all(
                math.isclose(before + delta, after, rel_tol=0, abs_tol=1e-10)
                for before, delta, after in zip(previous, action[:6], command)
            )
        previous = command if _vector(command, 6) else None
    return (digest.hexdigest() if rows else None), complete


def _bodies(row):
    contacts = row.get("contacts")
    if not isinstance(contacts, list):
        return None
    external = set()
    for pair in contacts:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(isinstance(b, str) for b in pair)
        ):
            return None
        a, b = pair
        arm_a = a.startswith("gripper/") or "finger" in a
        arm_b = b.startswith("gripper/") or "finger" in b
        if arm_a != arm_b:
            external.add(b if arm_a else a)
    return sorted(external)


def _events(rows, one_target):
    events = {
        key: _label()
        for key in (
            "pre_close_xy_error_mm",
            "first_contacted_body",
            "first_target_contact_step",
            "max_target_lift_mm",
            "verified_lift",
            "release",
            "slip",
            "settled_placement",
            "unintended_disturbance",
        )
    }
    for row in rows:
        bodies = _bodies(row)
        if bodies is None:
            break
        if bodies:
            events["first_contacted_body"] = _label(
                {"step": row["step"], "bodies": bodies},
                "measured",
                "first sampled gripper/external contact in rows[].contacts; ties retained",
            )
            break
    # This producer journals the body named 'part', even in multi-object scenes.
    if not one_target:
        return events
    for prev, row in itertools.pairwise(rows):
        if (row.get("phase") or {}).get("stage") == "close" and (
            prev.get("phase") or {}
        ).get("stage") != "close":
            if _vector(prev.get("ee"), 3) and _vector(prev.get("part"), 3):
                error = 1000 * math.dist(prev["ee"][:2], prev["part"][:2])
                events["pre_close_xy_error_mm"] = _label(
                    {"step": prev["step"], "xy_mm": error},
                    "inferred",
                    "TCP-to-part-origin planar error at last sample before policy close phase",
                )
            break
    if not rows or not all(
        type(row.get("part_contact")) is bool and _number(row.get("lift_mm"))
        for row in rows
    ):
        return events
    contact = [r for r in rows if r["part_contact"]]
    if contact:
        events["first_target_contact_step"] = _label(
            contact[0]["step"], "measured", "native _contact_parts()"
        )
    events["max_target_lift_mm"] = _label(
        max(0, max(r["lift_mm"] for r in rows)),
        "measured",
        "native target body z relative to reset",
    )
    # 20 mm matches the contact-lift criterion used in nut_pose_scale/compare.py.
    lift = next((r for r in contact if r["lift_mm"] > 20), None)
    events["verified_lift"] = _label(
        {"observed": lift is not None, "first_step": lift["step"] if lift else None},
        "inferred",
        "target contact and native target rise above 20 mm in the same sample",
    )
    if lift:
        for prev, row in itertools.pairwise(rows):
            if (
                prev["step"] >= lift["step"]
                and prev["part_contact"]
                and not row["part_contact"]
                and _vector(row.get("applied"), 7)
                and row["applied"][-1] >= 0.9
            ):
                events["release"] = _label(
                    {"step": row["step"]},
                    "inferred",
                    "target contact ended with gripper commanded open after lift",
                )
                break
    return events


def _review(trace, role, matched, source_sha, blocked):
    case = trace.get("case") or {}
    spec = case.get("spec")
    spec = spec if isinstance(spec, dict) else {}
    rows = trace.get("rows") or []
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError(f"{role} trace must have an array of post-step rows")
    success = trace.get("success")
    success = success if type(success) is bool else None
    steps = trace.get("steps")
    contiguous = (
        bool(rows)
        and steps == len(rows)
        and all(
            type(row.get("step")) is int and row["step"] == n
            for n, row in enumerate(rows, 1)
        )
    )
    actions, commands_valid = _commands(rows)
    parts, goals = spec.get("parts") or [], spec.get("goals") or []
    one_target = (
        len(parts) == len(goals) == 1
        and parts[0].get("id") == goals[0].get("part") == "part"
    )
    evidence = _events(rows if contiguous else [], one_target)
    stop = trace.get("stop")
    known_stop = "stop" in trace and (
        stop is None or isinstance(stop, dict) and bool(stop.get("limit"))
    )
    force_stop = (
        stop if isinstance(stop, dict) and stop.get("limit") == "tcp_force_n" else False
    )
    evidence.update(
        {
            "force_stop": _label(
                force_stop if known_stop else None,
                "measured",
                "native protective_stop.limit",
            ),
            "protective_stop": _label(
                (stop or False) if known_stop else None,
                "measured",
                "native protective_stop",
            ),
            "native_score": _label(
                trace.get("score") if _number(trace.get("score")) else None,
                "measured",
                "native TabletopEnv terminal result.score",
            ),
            "native_success": _label(
                success, "measured", "native TabletopEnv terminal result.success"
            ),
            "target_object": _label(
                parts[0].get("part") if one_target else None,
                "measured",
                "case.spec.parts",
            ),
            "destination": _label(
                goals[0].get("seat") if one_target else None,
                "measured",
                "case.spec.goals",
            ),
            "goals": _label(
                goals or None, "measured", "case.spec.goals in source order"
            ),
            "instruction": _label(
                spec["instructions"][0]
                if len(spec.get("instructions") or []) == 1
                else None,
                "inferred",
                "single instruction in native case.spec.instructions",
            ),
            "reset_time": _label(),
            "camera_times": _label(),
            "goal_images": _label(),
            "camera_streams": {
                camera: _label() for camera in ("wrist", "left", "right")
            },
        }
    )
    # Unknown or unseen partitions may never become learning examples by default.
    reasons = []
    split = case.get("split")
    if blocked or split not in ("train", "dev") or spec.get("visibility") != "public":
        reasons.append("not_public_team_practice_train_or_dev")
    if not matched:
        reasons.append("teacher_learner_reset_or_case_mismatch")
    if (
        not contiguous
        or not commands_valid
        or not all(_sha(row.get("physics")) for row in rows)
    ):
        reasons.append("incomplete_or_inconsistent_physics_or_actions")
    if success is None or evidence["native_score"]["value"] is None:
        reasons.append("missing_native_terminal_result")
    if not known_stop:
        reasons.append("unknown_terminal_stop")
    if "not_public_team_practice_train_or_dev" in reasons:
        gate = "excluded"
    elif reasons or success:
        gate = "manual_review"
    else:
        gate = "critic_recovery"
    reasons.append("camera_frames_goals_and_timestamps_unrecorded")
    if split == "dev":
        reasons.append("development_parent_diagnosis_only")
    if success is False:
        reasons.append("failed_actions_masked_from_imitation")
    target_observed = any(r.get("part_contact") is True for r in rows)
    known_contacts = contiguous and all(
        type(r.get("part_contact")) is bool for r in rows
    )
    if success is True:
        stage = "completed"
    elif isinstance(stop, dict) and stop.get("limit") == "tcp_force_n":
        stage = (
            "force_stop_before_target_contact"
            if one_target and known_contacts and not target_observed
            else "force_stop"
        )
    else:
        stage = "unknown"
    return {
        "source_role": role,
        "source_kind": "matched_native_journal",
        "source_sha256": source_sha,
        "source_policy": (
            "transfer_dispatch.policy.TransferDispatchPolicy"
            if role == "teacher"
            else "training.action_corrections.v2.model.FeedbackPolicy"
        ),
        "source_privilege": "participant observations for policy; native privileged state for post-step review",
        "source_policy_revision": None,
        "review_method": "automatic_native_record_review",
        "peer_reviewed": False,
        "source_pointer": f"/{role}",
        "physics_source": "native_mujoco",
        "episode_hash": _digest(trace),
        "action_hash": actions,
        "action_hash_encoding": "7xf64le",
        "parent_reset_hash": trace.get("initial"),
        "parent_seed": case.get("seed"),
        "room": case.get("room"),
        "family": case.get("job") or "unknown",
        "split": split,
        "stage": stage,
        "gate": gate,
        "reasons": reasons,
        "success": success,
        "score": evidence["native_score"]["value"],
        "steps": steps,
        "evidence": evidence,
        "fit_imitation": False,
        "fit_critic": gate == "critic_recovery" and split == "train",
        "trajectory_fields": {
            "step": "rows[].step",
            "alignment": "post-step state and applied action ending at that step",
            "joint_target_increment_rad": "rows[].applied[0:6]",
            "absolute_gripper_command": "rows[].applied[6]",
            "absolute_joint_target_rad": "rows[].command",
            "measured_joints_rad": "rows[].q",
            "measured_tcp_xyz_m": "rows[].ee",
            "measured_gripper_opening": None,
            "recorded_frames": None,
        },
    }


def _restricted(meta):
    if not isinstance(meta, dict):
        return False
    if any(meta.get(k) is True for k in ("official", "hidden", "final", "held_out")):
        return True
    if any(
        k in meta
        for k in (
            "score_total",
            "evaluation_summary",
            "official_scorecard",
            "private_scorecard",
        )
    ):
        return True
    restricted = {"final", "official", "hidden", "scorecard"}
    fields = (
        "split",
        "visibility",
        "scope",
        "source_scope",
        "data_scope",
        "partition",
        "source_kind",
    )
    for key in fields:
        value = meta.get(key)
        if isinstance(value, str) and (
            value.lower() == "private"
            or restricted.intersection(re.split(r"[^a-z]+", value.lower()))
        ):
            return True
    return any(
        _restricted(meta.get(key))
        for key in ("case", "spec", "metadata", "provenance", "source")
    )


def review_pair(path: Path):
    """Read a private practice journal. A relocated byte-identical journal yields the same identities."""
    raw = Path(path).read_bytes()
    pair = json.loads(raw)
    teacher, learned = pair["teacher"], pair["learned"]
    matched = (
        _sha(teacher.get("initial"))
        and teacher["initial"] == learned.get("initial")
        and isinstance(teacher.get("case"), dict)
        and teacher["case"] == learned.get("case")
    )
    blocked = any(_restricted(meta) for meta in (pair, teacher, learned))
    source_sha = sha256(raw).hexdigest()
    return [
        _review(trace, role, matched, source_sha, blocked)
        for role, trace in (("teacher", teacher), ("learned", learned))
    ]
