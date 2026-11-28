"""Review atomically published expanded-native practice shards without rerunning physics."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from data_pipeline.sim.seeds import check_seed
from training.flux_goals import ROLES
from training.playground_fit_data import HORIZON, frame_array, sha256
from training.transfer_fit_data import validate

_RESTRICTED = re.compile(
    r"(?:^|[^a-z])(final|official|hidden|private.scorecard|scorecard|held.?out|validation)(?:$|[^a-z])",
    re.IGNORECASE,
)


def _label(value=None, source=None):
    return {
        "value": value,
        "provenance": "measured" if source and value is not None else "unknown",
        "confidence": "high" if source and value is not None else "unknown",
        "source": source,
    }


def _digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _read(root, name):
    path = root / name
    if (
        Path(name).is_absolute()
        or path.resolve() != path
        or not path.is_relative_to(root)
    ):
        raise ValueError(f"Nonlocal artifact {name}")
    return path


def _align(shard, folder, ep, rows, trace, fps):
    """Compare every learner action, state and six-view array to the hashed native evidence."""
    fingerprint = ep["reset_views"]
    if (
        fingerprint["instruction"] != ep["instruction"]
        or not rows
        or len(rows) != ep["windows"]
    ):
        raise ValueError("instruction_or_window_count_mismatch")
    goals = {}
    for role in ROLES:
        goal = _read(folder, f"goal-{role}.jpg")
        if (
            sha256(goal) != fingerprint["goals"][role]
            or sha256(_read(folder, f"0-{role}.jpg")) != fingerprint["current"][role]
        ):
            raise ValueError("reset_or_goal_pixels_mismatch")
        with Image.open(goal) as image:
            goals[role] = frame_array(image)[None]
    refs, frames = [], set()
    for row in sorted(rows, key=lambda r: r["frame"]):
        frame, name = row["frame"], row["file"]
        if (
            not isinstance(frame, int)
            or frame in frames
            or not 0 <= frame <= ep["steps"] - HORIZON
            or name != f"{ep['parent']}-{frame:04}.npz"
            or row["panel"] != "expanded_native_train"
            or row["source"] != "sim_applied"
            or any(
                row[k] != ep[k]
                for k in (
                    "parent",
                    "instruction",
                    "split",
                    "catalog_split",
                    "seed",
                    "scene_group",
                    "family",
                    "object_id",
                )
            )
        ):
            raise ValueError("window_provenance_mismatch")
        frames.add(frame)
        path = _read(shard, name)
        if sha256(path) != row["sha256"]:
            raise ValueError("window_sha256_mismatch")
        with np.load(path, allow_pickle=False) as item:
            validate(item)
            if not np.array_equal(
                item["state"], trace["state"][frame].astype("f4")
            ) or not np.array_equal(
                item["action"], trace["action"][frame : frame + HORIZON].astype("f4")
            ):
                raise ValueError("window_state_or_actions_mismatch")
            for role in ROLES:
                with Image.open(_read(folder, f"{frame}-{role}.jpg")) as image:
                    if not np.array_equal(
                        item["images." + role], frame_array(image)[None]
                    ) or not np.array_equal(item["images.goal_" + role], goals[role]):
                        raise ValueError("window_camera_or_goal_mismatch")
        refs.append(
            {
                "frame": frame,
                "time_from_reset_s": frame / fps,
                "file": name,
                "sha256": row["sha256"],
            }
        )
    return refs


def _evidence(ep):
    goals = ep.get("goals") or []
    released = (
        all(g["released"] is True for g in goals)
        if goals and all(isinstance(g.get("released"), bool) for g in goals)
        else None
    )
    settled = (
        all(g.get("met") and g.get("at_rest") for g in goals)
        if goals
        and all(
            isinstance(g.get("met"), bool) and isinstance(g.get("at_rest"), bool)
            for g in goals
        )
        else None
    )
    return {
        "producer_rejection": _label(ep.get("rejection"), "episode.rejection"),
        "target_object": _label(ep.get("target"), "episode.target"),
        "destination": _label(ep.get("seat"), "episode.seat"),
        "ordered_goals": _label(
            [g.get("goal") for g in goals] or None, "episode.goals"
        ),
        "approach_pre_close_error_m": _label(),
        "first_contacted_body": _label(),
        "verified_lift_m": _label(
            ep.get("verified_test_lift_m"),
            "episode.verified_test_lift_m (bilateral pad contact)",
        ),
        "slip": _label(),
        "release": _label(released, "native terminal goal.released"),
        "settled_placement": _label(
            settled, "native terminal goal.met and goal.at_rest"
        ),
        "unintended_disturbance_m": _label(
            ep.get("max_distractor_displacement_m"),
            "episode.max_distractor_displacement_m",
        ),
        "protective_stop": _label(
            ep["protective_stop"] or False, "episode.protective_stop"
        )
        if "protective_stop" in ep
        else _label(),
        "substep_peaks": _label(ep.get("substep_peaks"), "episode.substep_peaks"),
        "native_score": _label(ep.get("score"), "episode.score"),
        "native_success": _label(ep.get("native_success"), "episode.native_success"),
        "hold_steps": _label(ep.get("hold_steps"), "episode.hold_steps"),
    }


def _asset_inventory(shard, ep):
    """Verify changed geometry and a compiled-MuJoCo collision witness bound to this replay."""
    parts = ep.get("scene_parts")
    if not isinstance(parts, list) or not parts:
        raise ValueError("missing_scene_asset_inventory")
    identifiers = {p.get("part", p.get("id")) for p in parts}
    if None in identifiers:
        raise ValueError("missing_scene_part_id")
    variants = {
        name
        for name in identifiers
        if not re.fullmatch(r"(?:nut|washer)_m\d+|bolt_m\d+x\d+", name)
    }
    declared = ep.get("asset_provenance")
    if declared is None:
        markers = " ".join(
            str(ep.get(k, ""))
            for k in ("variant", "asset_origin", "asset_generator", "scene_parts")
        ).lower()
        if variants or any(
            v in markers for v in ("projectsim", "project sim", "isaac")
        ):
            raise ValueError("missing_variant_generator_version_or_collision_witness")
        return None
    seen = set()
    for asset in declared["assets"]:
        asset_id = asset["part_id"]
        if (
            asset_id not in identifiers
            or asset_id in seen
            or not all(
                isinstance(asset.get(k), str) and asset[k].strip()
                for k in ("generator", "version", "upstream_revision")
            )
        ):
            raise ValueError("invalid_variant_generator_or_inventory")
        seen.add(asset_id)
        for key in ("mesh", "collision"):
            artifact = asset[key]
            if sha256(_read(shard, artifact["file"])) != artifact["sha256"]:
                raise ValueError(f"variant_{key}_sha256_mismatch")
        audit = json.loads(_read(shard, asset["collision"]["file"]).read_bytes())
        if (
            audit.get("physics") != "native_mujoco"
            or audit.get("reset_hash") != ep["initial_hash"]
            or audit.get("trajectory_sha256") != ep["trajectory_sha256"]
            or audit.get("part_id") != asset_id
            or audit.get("mesh_sha256") != asset["mesh"]["sha256"]
            or not audit.get("geoms")
        ):
            raise ValueError("collision_witness_not_bound_to_native_trajectory")
        for geom in audit["geoms"]:
            if (
                not geom.get("name")
                or geom.get("type")
                not in {"box", "sphere", "ellipsoid", "capsule", "cylinder", "mesh"}
                or not isinstance(geom.get("contype"), int)
                or not isinstance(geom.get("conaffinity"), int)
                or min(geom["contype"], geom["conaffinity"]) < 0
                or (geom["contype"] | geom["conaffinity"]) == 0
            ):
                raise ValueError("invalid_native_collision_geometry")
    if not seen or not variants <= seen:
        raise ValueError("variant_inventory_does_not_cover_scene")
    return declared


def _record(shard, root, path, ep, source, rows, report_entry, manifest_hash):
    parent, family = ep.get("parent", path.parent.name), ep.get("family", "unknown")
    # An excluded record contains identifiers only; its media and commands are never read.
    identity = [
        parent,
        ep.get("initial_hash"),
        ep.get("instruction"),
        ep.get("trajectory_sha256"),
    ]
    out = {
        "episode_hash": _digest(identity),
        "action_hash": None,
        "parent": parent,
        "family": family,
        "split": ep.get("split"),
        "stage": "unknown",
        "gate": "excluded",
        "reasons": [],
    }
    scope = [parent, family, ep.get("panel"), str(shard.relative_to(root)), shard.name]
    if (
        ep.get("catalog_split") != "development"
        or ep.get("split") != "train"
        or ep.get("panel") != "expanded_native_train"
        or not parent.startswith("expanded-native-")
        or any(_RESTRICTED.search(str(v)) for v in scope)
        or any(
            ep.get(k)
            for k in ("official", "private_scorecard", "hidden", "held_out", "final")
        )
    ):
        out["reasons"] = ["outside_team_development_practice"]
        return out
    try:
        check_seed(ep["seed"])
    except (ValueError, KeyError, TypeError):
        out["reasons"] = ["seed_outside_team_training_allocation"]
        return out
    out.update(
        gate="manual_review",
        instruction=ep.get("instruction"),
        source_role="teacher",
        source_privilege="privileged simulation state for scripted teacher planning and native physical verification",
        source_policy={
            "producer": "data_pipeline.expanded_native.collect",
            "family": source.get("family"),
            "code_revision": source.get("code_revision"),
            "source_sha256": source.get("source_sha256"),
        },
        review_method="automatic_native_record_review",
        peer_reviewed=False,
        evidence=_evidence(ep),
        seed=ep["seed"],
        reset_hash=ep.get("initial_hash"),
        scene_group=ep.get("scene_group"),
        source={
            "shard": str(shard.relative_to(root)),
            "manifest": "manifest.json",
            "manifest_sha256": manifest_hash,
            "episode": str(path.relative_to(shard)),
            "episode_sha256": sha256(path),
            "windows": [],
        },
    )
    ref = out["source"]
    try:
        if (
            report_entry != ep
            or ep["parent"] != path.parent.name
            or ep["trajectory"]
            != str((path.parent / "trajectory.npz").relative_to(shard))
        ):
            raise ValueError("journal_or_trajectory_locator_mismatch")
        trajectory = _read(shard, ep["trajectory"])
        if sha256(trajectory) != ep["trajectory_sha256"]:
            raise ValueError("trajectory_sha256_mismatch")
        with np.load(trajectory, allow_pickle=False) as saved:
            trace = {
                k: saved[k]
                for k in ("state", "action", "requested", "phase", "state_hash")
            }
        n = ep["steps"]
        if (
            n <= 0
            or any(
                trace[k].shape != (n, 7) or not np.isfinite(trace[k]).all()
                for k in ("state", "requested", "action")
            )
            or any(trace[k].shape != (n,) for k in ("phase", "state_hash"))
            or not all(re.fullmatch("[0-9a-f]{64}", h) for h in trace["state_hash"])
            or np.abs(trace["action"][:, :6]).max() > 0.050001
            or any(
                np.any((trace[k][:, 6] < 0) | (trace[k][:, 6] > 1))
                for k in ("state", "action")
            )
            or not np.array_equal(trace["action"][:, 6], trace["requested"][:, 6])
        ):
            raise ValueError("invalid_replayed_action_or_state")
        out["action_hash"] = hashlib.sha256(
            trace["action"].astype("<f8").tobytes()
        ).hexdigest()
        out["stage"] = str(trace["phase"][-1])
        ref.update(
            trajectory=ep["trajectory"],
            trajectory_sha256=ep["trajectory_sha256"],
            steps=n,
            arrays={
                "action": "six applied commanded-target increments in radians and absolute opening",
                "state": "pre-action measured joint positions and opening",
                "phase": "teacher action phase",
            },
        )
        if ep.get("replayed") is not True or ep.get("physical", {}).get(
            "accepted"
        ) is not ep.get("accepted"):
            raise ValueError("producer_replay_or_acceptance_unverified")
        runtime = source.get("runtime", {})
        out["asset_provenance"] = {
            "physics": "native MuJoCo",
            "mujoco_version": runtime.get("mujoco"),
            "generator": "expanded_native",
            "generator_revision": source.get("code_revision"),
            "source_sha256": source.get("source_sha256"),
            "scene_parts": ep.get("scene_parts"),
            "native_pack_revision": runtime.get("bundle_published_from"),
            "variant": ep.get("asset_provenance"),
        }
        out["asset_provenance"]["variant"] = _asset_inventory(shard, ep)
        if (
            ep.get("intervention")
            or ep.get("physically_executed_manipulation") is False
        ):
            raise ValueError("unverified_physical_manipulation")
        fps = source.get("fps")
        if (
            not re.fullmatch(r"[a-f0-9]{64}", str(ep.get("initial_hash")))
            or not re.fullmatch(r"[a-f0-9]{40}", str(source.get("code_revision")))
            or not runtime.get("mujoco")
            or not runtime.get("bundle_published_from")
            or not source.get("source_sha256")
            or not all(
                re.fullmatch(r"[a-f0-9]{64}", str(v))
                for v in source["source_sha256"].values()
            )
            or source.get("safety") != "enforce"
            or fps != 20
            or source.get("camera_order") != list(ROLES)
            or source.get("horizon") != HORIZON
        ):
            raise ValueError("missing_native_capture_provenance")
        if (
            ep.get("accepted") is False
            and isinstance(ep.get("native_success"), bool)
            and ep.get("rejection")
            and not rows
            and ep.get("windows") == 0
        ):
            out.update(
                gate="critic_recovery",
                reasons=[ep["rejection"]],
                cameras={"order": list(ROLES), "frames": [], "capture_times_s": None},
            )
            return out
        admission = source["episodes"].get(parent, {})
        if (
            not all(
                ep.get(k) is True for k in ("accepted", "native_success", "native_done")
            )
            or ep.get("rejection") is not None
            or ep.get("protective_stop") is not None
            or out["evidence"]["settled_placement"]["value"] is not True
            or out["evidence"]["release"]["value"] is not True
            or ep.get("hold_steps", 0) < 6
            or any(
                admission.get(k) != ep.get(k)
                for k in (
                    "physical",
                    "replayed",
                    "family",
                    "object_id",
                    "scene_group",
                    "split",
                )
            )
        ):
            raise ValueError("missing_native_release_hold_or_replay")
        lift = ep["verified_test_lift_m"]
        heights = list(lift.values()) if isinstance(lift, dict) else [lift]
        limits = {"tcp_force_n": 150.0, "momentum_kg_m_s": 25.0, "power_w": 300.0}
        if "protective_stop" not in ep or any(
            not 0 <= ep["substep_peaks"][k] <= bound for k, bound in limits.items()
        ):
            raise ValueError("unverified_force_momentum_or_power_limits")
        if (
            not heights
            or not all(np.isfinite(h) and h >= 0.025 for h in heights)
            or max(ep["max_distractor_displacement_m"].values(), default=0.0) > 0.004
        ):
            raise ValueError(
                "missing_verified_bilateral_lift_or_distractor_preservation"
            )
        ref["windows"] = _align(shard, path.parent, ep, rows, trace, fps)
        out["cameras"] = {
            "order": list(ROLES),
            "clock": "pre-action frame / native control fps",
            "fps": fps,
            "capture_times_s": None,
            "reset_time_from_start_s": 0.0,
            "current_pattern": str(
                (path.parent / "{frame}-{role}.jpg").relative_to(shard)
            ),
            "goal_pattern": str((path.parent / "goal-{role}.jpg").relative_to(shard)),
            "reset_views": ep["reset_views"],
            "frames": [w["frame"] for w in ref["windows"]],
        }
        out.update(
            gate="imitation",
            stage="completed",
            reasons=[
                "native_success_release_hold_and_bilateral_lift",
                "producer_replayed",
                "six_views_state_action_roundtrip",
            ],
        )
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        out["reasons"] = [str(error)]
    return out


def _heldout_projectsim(root, manifest):
    """Read recorded DEX-17 ancestry and replay attestations; withhold every held-out trajectory."""
    directory = manifest.parent.parent
    if not directory.is_relative_to(root):
        return
    asset_index = _read(directory, "assets/assets.json")
    replay_path = _read(directory, "replay-v1.json")
    if not asset_index.is_file() or not replay_path.is_file():
        return
    report = json.loads(manifest.read_bytes())
    if (
        report.get("split") != "transfer_only_heldout"
        or report.get("training_eligible") is not False
    ):
        return
    replay = json.loads(replay_path.read_bytes())
    if (
        sha256(manifest) != replay["panel_manifest_sha256"]
        or sha256(asset_index) != report["assets_sha256"]
    ):
        raise ValueError("DEX-17 replay or geometry manifest mismatch")
    index = json.loads(asset_index.read_bytes())
    assets = {asset["id"]: asset for asset in index["assets"]}
    checked = {(r["asset"], r["seed"]): r for r in replay["rows"]}
    for row in report["rows"]:
        asset = assets[row["asset"]]
        if sha256(_read(asset_index.parent, asset["mesh"])) != asset["sha256"]:
            raise ValueError("DEX-17 derived asset checksum mismatch")
        verification = checked[row["asset"], row["seed"]]
        if any(
            row[key] != verification[key] for key in ("steps", "score", "success")
        ) or row["collider_count"] != (16 if asset["kind"] == "washer" else 1):
            raise ValueError("DEX-17 native collision or replay mismatch")
        yield {
            "episode_hash": _digest([row["journal_sha256"], row["initial_state"]]),
            "action_hash": None,
            "parent": Path(row["journal"]).name,
            "family": "projectsim_" + row["block"],
            "gate": "excluded",
            "stage": "held_out",
            "split": report["split"],
            "reasons": ["transfer_only_heldout", "producer_training_eligible_false"],
            "source_role": "scripted_camera_policy",
            "source_privilege": "public policy observations",
            "review_method": "automatic_native_record_review",
            "peer_reviewed": False,
            "asset_provenance": {
                "generator": "Project Sim SimReady Hardware / DEX-17 local catalog derivative",
                "version": index["upstream_revision"],
                "part_id": asset["id"],
                "mesh_sha256": asset["sha256"],
                "collision": "segmented box ring"
                if asset["kind"] == "washer"
                else "convex native mesh",
                "active_native_geoms": row["collider_count"],
                "mujoco_version": report["runtime"]["mujoco"],
            },
            "source": {
                "shard": str(manifest.parent.relative_to(root)),
                "manifest": manifest.name,
                "manifest_sha256": replay["panel_manifest_sha256"],
                "windows": [],
            },
        }


def _records(root: Path):
    """Yield native reviews; resolve source locators relative to the supplied private intake root."""
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("native root must be a directory")
    for manifest in sorted(root.rglob("manifest.json")):
        shard = manifest.parent
        if (
            manifest.name == "manifest.json"
            and shard.name == "panel"
            and manifest.resolve() == manifest
        ):
            yield from _heldout_projectsim(root, manifest)
        report = shard / "report.json"
        episodes = shard / "episodes"
        if not (episodes.is_dir() and report.is_file()) or any(
            p.resolve() != p for p in (manifest, report, episodes)
        ):
            continue
        paths = sorted(episodes.glob("expanded-native-*/episode.json"))
        if not paths:
            continue
        doc, summary = json.loads(manifest.read_text()), json.loads(report.read_text())
        manifest_hash = sha256(manifest)
        if summary.get("manifest_sha256", manifest_hash) != manifest_hash:
            raise ValueError(f"Native manifest integrity mismatch: {manifest}")
        index = {ep["parent"]: ep for ep in summary["episodes"]}
        windows = defaultdict(list)
        for row in doc["windows"]:
            windows[row["parent"]].append(row)
        for path in paths:
            if path.resolve() != path:
                raise ValueError("Nonlocal episode journal")
            ep = json.loads(path.read_text())
            yield _record(
                shard,
                root,
                path,
                ep,
                doc["source"],
                windows[path.parent.name],
                index.get(path.parent.name),
                manifest_hash,
            )


def discover(root: Path):
    """Choose a complete copy of each immutable capture across shard mirrors."""
    records = {}
    for row in _records(root):
        key = row["episode_hash"]
        previous = records.get(key)
        if previous is None:
            records[key] = row
            continue

        def fingerprint(record):
            source = record.get("source", {})
            return (
                record["split"],
                source.get("episode_sha256"),
                record.get("evidence"),
            )

        if fingerprint(previous) != fingerprint(row):
            raise ValueError(f"Conflicting native evidence for episode {key}")
        if previous["gate"] == "manual_review" and row["gate"] in {
            "imitation",
            "critic_recovery",
        }:
            records[key] = row
    yield from records.values()
