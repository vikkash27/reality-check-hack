"""Independently replay v2 training shards and emit a digest-bound admission sidecar."""

import argparse
import base64
import io
import json
import math
import os
import struct
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image

from data_pipeline.sim import engine
from data_pipeline.sim.replay import wire_action
from training.playground_fit_data import frame_array, sha256

from . import assembly, leaning_bolt, ordered, thin_washer

PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
ROLES = ("wrist", "left", "right")
MAX_DERIVED_ULPS = 8


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _float_index(value):
    """Order binary64 encodings numerically, merging the two signed zeros."""
    (bits,) = struct.unpack(">q", struct.pack(">d", value))
    return -(bits + (1 << 63)) if bits < 0 else bits


def metric_differences(recorded, replay):
    """Exact discrepancies for derived scalars; do not relax any physical bound."""
    differences = {}
    for key in sorted(recorded.keys() | replay.keys()):
        left, right = recorded.get(key), replay.get(key)
        if key in recorded and key in replay and left == right:
            continue
        info = {"recorded": left, "replay": right}
        if (
            isinstance(left, float)
            and isinstance(right, float)
            and math.isfinite(left)
            and math.isfinite(right)
        ):
            info["delta"] = right - left
            info["ulp_distance"] = abs(_float_index(right) - _float_index(left))
        differences[key] = info
    return differences


def verify_derived_measurements(differences):
    """Allow CPU reduction rounding only for derived metrics; never for native limits."""
    outside = {
        name: {
            key: value
            for key, value in deltas.items()
            if value.get("ulp_distance", math.inf) > MAX_DERIVED_ULPS
        }
        for name, deltas in differences.items()
    }
    outside = {name: deltas for name, deltas in outside.items() if deltas}
    if outside:
        raise ValueError(
            "Derived measurements differ: " + json.dumps(outside, sort_keys=True)
        )


def make_env(eng, family, ep):
    """Construct only an explicitly reserved training scene from its declared recipe."""
    seed = ep["seed"]
    if family == "ordered":
        from rc_engine.tasks import tabletop

        size = ordered.size_for(seed)
        task = assembly.task_for(tabletop, size, "washer_then_bolt")
        env = eng.TabletopEnv(task)
        env.configure_episode("three_view", 1200, None)
    else:
        if family == "bolt_then_nut":
            from . import bolt_then_nut as curriculum
        else:
            curriculum = {"thin_washer": thin_washer, "leaning_bolt": leaning_bolt}[
                family
            ]
        _, forks, room = curriculum.plan(seed)
        require(ep["room"] == room, "wrong room for declared seed")
        (fork,) = [
            fork
            for fork in forks
            if fork == (ep["target"], ep["seat"], ep["instruction"], ep["family"])
        ]
        env = curriculum.environment(eng, seed, fork)
    return env


def bilateral_contacts(env, pads):
    """Read native target–pad contacts after the most recent dynamics step."""
    sides = defaultdict(set)
    for contact in env.data.contact[: env.data.ncon]:
        for pad, obj in (
            (contact.geom1, contact.geom2),
            (contact.geom2, contact.geom1),
        ):
            if pad in pads and obj in env._geom_part:
                sides[env._geom_part[obj]].add(pad)
    return {part for part, touching in sides.items() if len(touching) == 2}


def audit_window(folder, shard, row, journal, state, phase, instruction, packet):
    step = row["frame"]
    path = shard / row["file"]
    require(
        path.parent == shard and sha256(path) == row["sha256"], "window digest or path"
    )
    require(
        row["instruction"] == instruction and row["phase"] == phase,
        "window instruction or phase",
    )
    with np.load(path, allow_pickle=False) as window:
        require(
            np.array_equal(window["state"], state.astype(np.float32)),
            "window pre-action state",
        )
        require(
            np.array_equal(
                window["action"], journal["action"][step : step + 16].astype(np.float32)
            ),
            "16-step action labels",
        )
        for role in ROLES:
            for group, prefix, filename in (
                ("images", "images.", f"{step}-{role}.jpg"),
                ("goal", "images.goal_", f"goal-{role}.jpg"),
            ):
                image = (folder / filename).read_bytes()
                if packet is not None:
                    require(
                        base64.b64decode(packet[group][role], validate=True) == image,
                        "re-rendered camera differs",
                    )
                with Image.open(io.BytesIO(image)) as source:
                    require(
                        np.array_equal(
                            window[prefix + role], frame_array(source)[None]
                        ),
                        "window camera tensor",
                    )


def release_point(env, seat, stage, contact, requested, step):
    point = (
        env.bolt_points(stage)["tip"] if stage == "bolt" else env.part_pose(stage)[0]
    )
    require(
        stage in contact and float(requested[6]) == 1.0,
        f"{stage} missing bilateral contact before explicit opening",
    )
    return {
        "step": step,
        "bilateral_before_open": True,
        "reference": "bolt_tip" if stage == "bolt" else f"{stage}_centre",
        "height_above_fixture_m": float(point[2] - seat.top_z),
        "lateral_distance_to_bore_m": float(np.linalg.norm(point[:2] - seat.xy)),
    }


def nut_sequence_layout(env):
    """Verify the live world starts with two loose matching fasteners and one decoy."""
    parts = {name: env._parts[name].part for name in env.part_body}
    require(
        {name: part.shape for name, part in parts.items()}
        == {"bolt": "bolt", "nut": "nut", "other": "nut"},
        "no-washer task requires exactly one bolt and two nuts",
    )
    nut = parts["nut"].part_id
    size = nut.removeprefix("nut_")
    require(
        nut in ("nut_m24", "nut_m30")
        and parts["bolt"].part_id.startswith("bolt_" + size + "x")
        and parts["other"].part_id != nut,
        "matching bolt and nut or distinct decoy mismatch",
    )
    require(
        env.task.ordered
        and [(g.part, g.seat, g.on) for g in env.task.goals]
        == [("bolt", "bore_" + size, ""), ("nut", "hex_" + size, "")],
        "wrong native bolt/nut goal order or seats",
    )
    require(
        not any(g.pose_ok for g in env.evaluate().goals),
        "goal already occupied at reset",
    )


def audit_episode(eng, shard, family, ep, windows, render=False):
    from rc_engine.arm_limits import SAFETY_LIMITS

    path = shard / ep["trajectory"]
    require(
        path.resolve().is_relative_to(shard.resolve())
        and sha256(path) == ep["trajectory_sha256"],
        "raw trajectory digest",
    )
    with np.load(path, allow_pickle=False) as stored:
        journal = dict(stored)
    steps = ep["steps"]
    require(
        0 < steps <= 1200 and all(len(x) == steps for x in journal.values()),
        "journal lengths",
    )
    retry = ep["retry_start"] or 0
    samples = set(range(retry, steps - 15, 16)) | {steps - 16}
    rows = {row["frame"]: row for row in windows}
    require(
        len(rows) == len(windows) == ep["windows"] and set(rows) == samples,
        "window frames and count",
    )
    no_washer = family == "bolt_then_nut"
    stages = {"ordered": ("washer", "bolt"), "bolt_then_nut": ("bolt", "nut")}.get(
        family, (ep["target"],)
    )
    sequence = len(stages) == 2
    first_stage, last_stage = stages[0], stages[-1]
    with closing(make_env(eng, family, ep)) as env:
        require(env.enforce_safety_stop, "native protective stop disabled")
        env.render = render
        raw = env.reset(ep["seed"], {"profile": "public", "room": ep["room"]})
        require(
            env.state_hash() == ep["initial_hash"],
            "reset hash mismatch; replay on source platform",
        )
        require(
            env.spec.sentence() == ep["instruction"],
            "instruction differs from reset task",
        )
        seat = env.seats[ep["seat"]]
        if no_washer:
            nut_sequence_layout(env)
        if sequence:
            require(
                env.task.ordered
                and ep["seat"] == env.task.goals[0].seat
                and (no_washer or ep["room"] == "workshop"),
                "ordered goal metadata",
            )
        require(
            env.task.part(ep["target"]).part.part_id == ep["object_id"],
            "incorrect target asset",
        )
        initial = {name: env.part_pose(name)[0].copy() for name in env.part_body}
        for name, xyz in initial.items():
            require(
                np.array_equal(xyz, ep["initial_parts"][name]["xyz_m"])
                and np.array_equal(
                    env.part_pose(name)[1], ep["initial_parts"][name]["rot"]
                ),
                "initial part pose mismatch",
            )
        axis_z = float(env.bolt_points("bolt")["axis"][2])
        if family == "leaning_bolt":
            require(
                -0.90 < axis_z < -0.25 and ep["posture"] == "leaning",
                "bolt does not start leaning",
            )
        pads = {
            env.model.geom("gripper/" + side + "_pad1").id for side in ("left", "right")
        }
        peaks = np.zeros(len(SAFETY_LIMITS))
        safety_calls = 0
        native_measure = env._safety.measure

        def measure(data):
            nonlocal safety_calls
            values = native_measure(data)
            np.maximum(peaks, values, out=peaks)
            safety_calls += 1
            return values

        env._safety.measure = measure
        contact = bilateral_contacts(env, pads)
        grasp_steps, bilateral_steps, gap, longest_gap = (
            Counter(),
            Counter(),
            Counter(),
            Counter(),
        )
        lifts, drift, releases, holding = Counter(), Counter(), {}, set()
        measured_differences = {}
        placed = None
        handoff = None
        consecutive_first_holds = 0
        after_handoff_unmet = 0
        test_start = {stage: initial[stage][2] for stage in stages}
        for i, requested in enumerate(journal["requested"]):
            label = str(journal["phase"][i])
            stage, phase = label.split(".", 1) if sequence else (stages[0], label)
            require(stage in stages, "unknown task stage")
            if i == retry:
                test_start = {s: env.part_pose(s)[0][2] for s in stages}
            if sequence and stage == last_stage and handoff is None:
                require(
                    consecutive_first_holds >= 6 and first_stage in releases,
                    "second stage started before settled release",
                )
                handoff, placed = i, env.part_pose(first_stage)[0].copy()
            if sequence and handoff is not None:
                require(stage == last_stage, "first stage resumed after handoff")
            if i >= retry and phase == "lift":
                require(lifts[stage] >= 0.025, stage + " missing bilateral test lift")
                holding.add(stage)
            if i >= retry and phase == "release" and stage not in releases:
                require(stage in holding, "release before transport")
                destination = (
                    env.seats[env.task.goals[1].seat]
                    if no_washer and stage == "nut"
                    else seat
                )
                evidence = release_point(env, destination, stage, contact, requested, i)
                if no_washer:
                    evidence["explicit_open"] = True
                    evidence["lateral_distance_to_seat_m"] = evidence.pop(
                        "lateral_distance_to_bore_m"
                    )
                    del evidence["reference"]
                releases[stage] = evidence
                holding.remove(stage)
                if sequence:
                    delta = metric_differences(ep["release_geometry"][stage], evidence)
                    if delta:
                        measured_differences[
                            "recorded release geometry mismatch: " + stage
                        ] = delta
            if stage in holding:
                require(requested[6] < 1.0, stage + " opened during transport")
            state = np.r_[raw.joint_pos, raw.gripper]
            require(
                np.array_equal(state, journal["state"][i]), f"pre-action state at {i}"
            )
            if i in rows:
                packet = eng.schema.encode_obs(env.spec, i, raw, 90) if render else None
                audit_window(
                    path.parent,
                    shard,
                    rows[i],
                    journal,
                    state,
                    label,
                    env.spec.sentence(),
                    packet,
                )
            env.render = render and i + 1 in rows
            before = env.target.copy()
            (command,) = eng.schema.parse_action(wire_action(requested))
            result = env.step(command)
            raw = result.obs
            require(
                np.array_equal(
                    np.r_[env.target - before, command.gripper], journal["action"][i]
                ),
                f"executed action at {i}",
            )
            require(
                env.state_hash() == journal["state_hash"][i],
                f"post-action dynamics hash at {i}",
            )
            require(
                result.done == (i == steps - 1) and not env.protective_stop,
                "termination or protective stop",
            )
            contact = bilateral_contacts(env, pads)
            if i >= retry and phase == "test_lift" and stage in contact:
                lifts[stage] = max(
                    lifts[stage], float(env.part_pose(stage)[0][2] - test_start[stage])
                )
                if no_washer and lifts[stage] >= 0.025:
                    holding.add(stage)
            if stage in holding:
                grasp_steps[stage] += 1
                bilateral_steps[stage] += int(stage in contact)
                gap[stage] = 0 if stage in contact else gap[stage] + 1
                longest_gap[stage] = max(longest_gap[stage], gap[stage])
                require(
                    longest_gap[stage] <= 2,
                    stage + " lost bilateral hold during transport",
                )
            if sequence:
                tracked = ("bolt", "nut", "other") if no_washer else ("washer",)
                geometry = {name + "_xyz": env.part_pose(name)[0] for name in tracked}
                geometry.update(
                    bolt_tip_xyz=env.bolt_points("bolt")["tip"],
                    bilateral=[s in contact for s in stages],
                    native_goal_met=[g.met for g in env.last_eval.goals],
                )
                for key, observed in geometry.items():
                    require(np.array_equal(journal[key][i], observed), f"{key} at {i}")
                require(env.last_eval.order_ok, "native order violated")
                if handoff is None:
                    consecutive_first_holds = (
                        consecutive_first_holds + 1 if env.last_eval.goals[0].met else 0
                    )
                    key = last_stage + "_before_handoff"
                    drift[key] = max(
                        drift[key],
                        float(
                            np.linalg.norm(
                                env.part_pose(last_stage)[0] - initial[last_stage]
                            )
                        ),
                    )
                else:
                    first_goal = env.last_eval.goals[0]
                    require(
                        first_goal.pose_ok and first_goal.wrong_seat is None,
                        "first placement left its native goal",
                    )
                    if no_washer:
                        require(
                            first_goal.met,
                            "seated bolt lost released rest before nut completion",
                        )
                    after_handoff_unmet += int(not first_goal.met)
                    key = first_stage + "_after_handoff"
                    drift[key] = max(
                        drift[key],
                        float(np.linalg.norm(env.part_pose(first_stage)[0] - placed)),
                    )
            for name in initial.keys() - set(stages):
                drift[name] = max(
                    drift[name],
                    float(np.linalg.norm(env.part_pose(name)[0] - initial[name])),
                )
        require(
            set(releases) == set(stages) and all(grasp_steps[s] > 0 for s in stages),
            "missing explicit release or transport",
        )
        require(
            result.success
            and result.score == ep["score"]
            and env.hold == ep["hold_steps"] >= 6
            and all(g.met and g.released and g.at_rest for g in env.last_eval.goals),
            "native settled hold or score",
        )
        require(
            all(
                value <= 0.004
                for value in (
                    *drift.values(),
                    *ep["max_distractor_displacement_m"].values(),
                )
            ),
            f"distractor or earlier placement exceeded 0.004 m: {dict(drift)}",
        )
        delta = metric_differences(ep["max_distractor_displacement_m"], dict(drift))
        if delta:
            measured_differences["max_distractor_displacement_m"] = delta
        require(
            safety_calls == 10 * steps
            and np.all(peaks <= list(SAFETY_LIMITS.values()))
            and all(
                observed[key] <= limit
                for key, limit in SAFETY_LIMITS.items()
                for observed in (
                    ep["substep_peaks"],
                    ep["safety_peaks"],
                    env.safety_peaks,
                )
            ),
            f"5 ms safety gates: {safety_calls} samples, peaks {peaks.tolist()}",
        )
        peak_record = dict(zip(SAFETY_LIMITS, peaks.tolist(), strict=True))
        for metric, observed in (
            ("substep_peaks", peak_record),
            ("safety_peaks", env.safety_peaks),
        ):
            delta = metric_differences(ep[metric], observed)
            if delta:
                measured_differences[metric] = delta
        recorded_lifts = (
            ep["verified_test_lift_m"]
            if sequence
            else {stages[0]: ep["verified_test_lift_m"]}
        )
        require(
            all(
                s in recorded_lifts and min(recorded_lifts[s], lifts[s]) >= 0.025
                for s in stages
            ),
            "insufficient reported or replayed bilateral test lift",
        )
        delta = metric_differences(recorded_lifts, dict(lifts))
        if delta:
            measured_differences["verified_test_lift_m"] = delta
        guided = None
        if "bolt" in releases and seat.kind == "hole_vertical":
            r = releases["bolt"]
            clearance = seat.radius - env.task.part("bolt").part.diameter / 2
            guided = (
                r["height_above_fixture_m"] < 0
                and r[
                    "lateral_distance_to_seat_m"
                    if no_washer
                    else "lateral_distance_to_bore_m"
                ]
                <= clearance
            )
        if sequence:
            require(
                ep["geometry_log_alignment"] == "post_action"
                and ep["geometry_part_order"] == list(stages),
                "geometry alignment metadata",
            )
            if no_washer:
                for s in stages:
                    require(
                        ep["transport_grasp"][s]
                        == {
                            "transport_steps": grasp_steps[s],
                            "bilateral_steps": bilateral_steps[s],
                            "maximum_consecutive_missed_contacts": longest_gap[s],
                        },
                        "reported transport contact history mismatch",
                    )
                require(
                    ep["safety_sample_count"] == safety_calls and ep["native_order_ok"],
                    "recorded orders or safety sample mismatch",
                )
            else:
                require(
                    np.array_equal(ep["fixture_bore_xyz_m"], [*seat.xy, seat.top_z]),
                    "recorded fixture bore mismatch",
                )
            recorded_bolt_release = ep["release_geometry"]["bolt"]
            lateral_key = (
                "lateral_distance_to_seat_m"
                if no_washer
                else "lateral_distance_to_bore_m"
            )
            require(
                guided
                and recorded_bolt_release["height_above_fixture_m"] < 0
                and recorded_bolt_release[lateral_key] <= clearance,
                "bolt not held in bore before opening",
            )
            require(
                handoff == ep[f"{first_stage}_to_{last_stage}_handoff_step"]
                and consecutive_first_holds == ep[f"{first_stage}_hold_before_handoff"],
                "recorded first placement handoff mismatch",
            )
        verify_derived_measurements(measured_differences)
        return {
            "derived_scalar_roundoff": measured_differences,
            "steps": steps,
            "windows": len(rows),
            "initial_bolt_axis_z": axis_z,
            "verified_bilateral_lift_m": dict(lifts),
            "transport_steps": dict(grasp_steps),
            "bilateral_transport_steps": dict(bilateral_steps),
            "longest_bilateral_gap": dict(longest_gap),
            "release_geometry": releases,
            "guided_bolt_at_release": guided,
            "post_action_geometry_independently_verified": sequence,
            **(
                {
                    "bolt_hold_before_handoff": consecutive_first_holds,
                    "bolt_to_nut_handoff_step": handoff,
                    "bolt_unmet_steps_after_handoff": after_handoff_unmet,
                }
                if no_washer
                else {
                    "washer_hold_before_handoff": consecutive_first_holds
                    if sequence
                    else None,
                    "washer_unmet_steps_after_handoff": after_handoff_unmet
                    if sequence
                    else None,
                }
            ),
            "max_displacement_m": dict(drift),
            "substep_peaks": peak_record,
            "native_hold_steps": env.hold,
            "native_score": result.score,
            "safety_sample_count": safety_calls,
        }


def audit_shard(eng, shard, render=False):
    report = json.loads((shard / "report.json").read_text())
    manifest = json.loads((shard / "manifest.json").read_text())
    digest = sha256(shard / "manifest.json")
    require(digest == report["manifest_sha256"], "report/manifest digest mismatch")
    source = manifest["source"]
    require(
        source["runtime"]["bundle_published_from"] == PACK
        and source["safety"] == "enforce",
        "source pack or safety identity",
    )
    family = source["family"]
    require(
        family in ("leaning_bolt", "ordered", "thin_washer", "bolt_then_nut"),
        "unsupported audit family",
    )
    episodes = [ep for ep in report["episodes"] if ep["accepted"]]
    rows = defaultdict(list)
    for w in manifest["windows"]:
        require(w["split"] == "train", "non-training window")
        rows[w["parent"]].append(w)
    require(
        set(rows) == set(source["episodes"]) == {ep["parent"] for ep in episodes}
        and len(rows) == len(episodes) == report["accepted"],
        "accepted episode membership",
    )
    admitted = {}
    for ep in episodes:
        parent = ep["parent"]
        record = {
            "trajectory_sha256": ep["trajectory_sha256"],
            "seed": ep["seed"],
            "scene_group": ep["scene_group"],
        }
        try:
            require(
                all(
                    w["scene_group"] == ep["scene_group"] and w["seed"] == ep["seed"]
                    for w in rows[parent]
                ),
                "scene group membership",
            )
            metrics = audit_episode(eng, shard, family, ep, rows[parent], render)
            record.update(accepted=True, rejection=None, **metrics)
        except (ValueError, KeyError, OSError, IndexError) as exc:
            record.update(accepted=False, rejection=f"{type(exc).__name__}: {exc}")
        admitted[parent] = record
    return digest, {
        "family": family,
        "episodes": admitted,
        "manifest_sha256": digest,
        "report_sha256": sha256(shard / "report.json"),
        "code_revision": source["code_revision"],
        "rendered": render,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--render",
        action="store_true",
        help="Re-render every six-camera training frame; default compares the archived JPEGs to training tensors.",
    )
    parser.add_argument("shards", nargs="+", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    require(os.environ.get("RC_SAFETY_STOP") == "enforce", "Set RC_SAFETY_STOP=enforce")
    eng = engine.load()
    runtime = engine.provenance(eng)
    require(runtime["bundle_published_from"] == PACK, "wrong native pack")
    output = {
        "schema": 1,
        "auditor_sha256": sha256(Path(__file__)),
        "runtime": runtime,
        "shards": {},
    }
    for shard in args.shards:
        digest, result = audit_shard(eng, shard, args.render)
        require(digest not in output["shards"], "duplicate shard")
        output["shards"][digest] = result
    verdicts = [
        ep for shard in output["shards"].values() for ep in shard["episodes"].values()
    ]
    output["accepted"] = sum(ep["accepted"] for ep in verdicts)
    output["rejected"] = len(verdicts) - output["accepted"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        f"{output['accepted']} passed, {output['rejected']} rejected; {sha256(args.out)}"
    )
    return int(bool(output["rejected"]))


if __name__ == "__main__":
    raise SystemExit(main())
