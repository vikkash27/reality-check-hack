"""Select intact native-training episodes whose manipulation goals target only nuts or bolts."""

import argparse
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from data_pipeline.expanded_native.collect import verify_loader
from data_pipeline.public_curriculum.collect import write
from training.playground_fit_data import sha256
from training.transfer_fit_data import read

RULES = {
    "common": "Single direct pocket or tray placement without a pose constraint or retained instruction contrast.",
    "medium": "Bore insertion, upright tray placement, explicit nut size selection, or a verified alternate instruction in the selected bank.",
    "hard": "Verified physical regrasp, successful retry, or verified ordered placement. Multiple goal words alone do not qualify.",
}
LIMITS = {"tcp_force_n": 150, "momentum_kg_m_s": 25, "power_w": 300}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parts(ep):
    return {
        p.get("name", p["id"]): p.get("part", p["id"])
        for p in ep.get("scene_parts", [])
    }


def goal_assets(ep):
    """Resolve native goal body IDs. Older two-nut capture uses a size-keyed native goal."""
    assets = parts(ep)
    if ep.get("goals"):
        return [assets.get(g["goal"]["part"], g["goal"]["part"]) for g in ep["goals"]]
    if ep["family"] == "nut_size_selection":
        require(
            ep["object_id"] == "nut_" + ep["target"]
            and ep["seat"] == "hex_" + ep["target"],
            "Unrecognised two-nut goal",
        )
        return [ep["object_id"]]
    if not ep["accepted"]:
        # Early stops may lack score state; they only feed the attempted counts.
        if "washer" in ep["family"]:
            return ["washer"]
        return [ep["object_id"]]
    raise ValueError(f"Successful episode lacks an identifiable goal: {ep['parent']}")


def verified_order(ep):
    """Require the independent stage-by-stage replay of the bolt and nut."""
    proof = ep.get("independent_audit", {})
    require(
        ep["family"] == "bolt_then_nut" and proof.get("accepted") is True,
        "Missing independently accepted bolt-then-nut replay",
    )
    require(
        proof.get("trajectory_sha256") == ep["trajectory_sha256"]
        and proof.get("post_action_geometry_independently_verified") is True,
        "Ordered trajectory geometry was not independently verified",
    )
    require(
        [g["goal"]["part"] for g in ep["goals"]] == ["bolt", "nut"]
        and ep["native_order_ok"],
        "Unexpected native goal order",
    )
    stages = {"bolt", "nut"}
    lifts = proof["verified_bilateral_lift_m"]
    releases = proof["release_geometry"]
    require(
        set(lifts) == set(releases) == stages
        and lifts == ep["verified_test_lift_m"]
        and all(
            lifts[s] >= 0.025
            and releases[s]["bilateral_before_open"]
            and proof["transport_steps"][s] > 0
            and proof["longest_bilateral_gap"][s] <= 2
            for s in stages
        ),
        "Missing ordered bilateral lift, carry or explicit release",
    )
    handoff = proof["bolt_to_nut_handoff_step"]
    require(
        releases["bolt"]["step"] < handoff < releases["nut"]["step"]
        and handoff == ep["bolt_to_nut_handoff_step"]
        and proof["guided_bolt_at_release"]
        and proof["bolt_hold_before_handoff"] == ep["bolt_hold_before_handoff"] >= 6,
        "Missing stable first placement before nut grasp",
    )
    require(
        proof["native_hold_steps"] == ep["hold_steps"] >= 6
        and proof["bolt_unmet_steps_after_handoff"] == 0
        and proof["max_displacement_m"]["bolt_after_handoff"] <= 0.004,
        "Seated bolt was not preserved while placing nut",
    )


def stage_class(ep, phases, paired):
    if len(goal_assets(ep)) > 1:
        verified_order(ep)
        return "hard", "independently verified bolt insertion followed by nut placement"
    if (
        ep.get("verified_edge_test_lift_m", 0) >= 0.025
        and ep["verified_test_lift_m"] >= 0.025
        and {"edge_open", "edge_test_lift", "test_lift"} <= phases
    ):
        return "hard", "edge reorientation and second pickup"
    if (
        ep.get("retry_start") is not None
        and ep["retry_start"] > 0
        and ep.get("verified_test_lift_m", 0) >= 0.025
    ):
        return "hard", "reacquired after an unsuccessful first grasp"
    if ep["family"] in ("bolt_bore", "bolt_tray_standing", "nut_size_selection"):
        return "medium", {
            "bolt_bore": "matching bore insertion",
            "bolt_tray_standing": "standing pose required",
            "nut_size_selection": "choose the requested nut size",
        }[ep["family"]]
    if paired:
        return "medium", "same-scene alternate instruction retained"
    if ep["family"] in ("nut_pocket", "bolt_tray"):
        return "common", "direct single placement"
    raise ValueError(f"Unknown successful family {ep['family']}")


def check_completion(ep):
    require(
        ep["native_success"]
        and ep["replayed"]
        and ep["physical"]["accepted"]
        and ep["physical"]["released"]
        and ep["hold_steps"] >= 6
        and not ep["protective_stop"],
        f"Incomplete physical evidence: {ep['parent']}",
    )
    require(
        all(
            math.isfinite(ep["substep_peaks"][k])
            and 0 <= ep["substep_peaks"][k] <= limit
            for k, limit in LIMITS.items()
        ),
        "Unsafe substep peak",
    )
    if ep.get("goals"):
        require(
            all(g["met"] and g["released"] and g["at_rest"] for g in ep["goals"]),
            "Unsettled native goal",
        )
        drift = ep["max_distractor_displacement_m"]
        lift = ep["verified_test_lift_m"]
    else:
        require(
            ep["selection"]["status"] == "correct"
            and ep["released"]
            and ep["decoys_clear"],
            "Nut size selection failed",
        )
        witness = ep["native_physical_witness"]
        drift = witness["max_non_target_displacement_m"]
        lift = witness["max_bilateral_lift_m"]
    lifts = list(lift.values()) if isinstance(lift, dict) else [lift]
    require(
        all(0 <= v <= 0.004 for v in drift.values())
        and lifts
        and all(value >= 0.025 for value in lifts),
        "Missing physical preservation or test lift",
    )


def recover_nut_scene(ep, scenes):
    spec = scenes.description(ep["seed"], ep["size"])
    require(
        scenes.room(ep["seed"]) == ep["room"]
        and spec["instructions"] == [ep["instruction"]]
        and spec["goals"] == [{"part": ep["target"], "seat": ep["seat"]}],
        "Pinned nut scene differs from archived instruction, room, or destination",
    )
    return {**ep, "scene_parts": spec["parts"], "source_goal_spec": spec["goals"]}


def select_release(inputs, output, validation, nut_source=None):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    nut_scenes = None
    if nut_source is not None:
        from data_pipeline.expanded_native.nut import MODULE_BLOBS, external

        nut_scenes = external(nut_source, "scenes")
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        attempts, windows, pairs, inputs_used = [], [], [], []
        episodes, seen_parents, group_by_hash, group_by_seed = {}, set(), {}, {}
        for source_dir in inputs:
            mf, report_path = source_dir / "manifest.json", source_dir / "report.json"
            manifest, report = (
                json.loads(mf.read_text()),
                json.loads(report_path.read_text()),
            )
            digest = sha256(mf)
            src = manifest["source"]
            require(
                report["manifest_sha256"] == digest
                and len(manifest["windows"]) == report["n_windows"],
                "Source release digest or count",
            )
            require(
                src["fps"] == 20
                and src["horizon"] == 16
                and src["camera_order"] == ["wrist", "left", "right"]
                and src["frozen_index_sha256"]
                and src["exclusions"],
                "Unexpected source release contract",
            )
            parents = {ep["parent"] for ep in report["attempts"] if ep["accepted"]}
            by_parent = defaultdict(list)
            for row in manifest["windows"]:
                by_parent[row["parent"]].append(row)
            require(
                parents == set(src["episodes"]) == set(by_parent)
                and len(parents) == report["n_accepted"],
                "Source parent membership mismatch",
            )
            eligible = []
            for ep in report["attempts"]:
                if ep["family"] == "nut_size_selection" and nut_scenes is not None:
                    ep = recover_nut_scene(ep, nut_scenes)
                assets = goal_assets(ep)
                if any(asset.split("_")[0] == "washer" for asset in assets):
                    continue
                require(
                    all(a.split("_")[0] in ("nut", "bolt") for a in assets),
                    "Unclassified native goal body",
                )
                parent, group = ep["parent"], ep["scene_group"]
                require(
                    parent not in seen_parents and ep["split"] == "train",
                    "Duplicate parent or non-training input",
                )
                seen_parents.add(parent)
                require(
                    group_by_hash.setdefault(ep["initial_hash"], group) == group
                    and group_by_seed.setdefault(ep["seed"], group) == group,
                    "Scene sibling split",
                )
                eligible.append(ep)
            retained = {e["parent"] for e in eligible if e["accepted"]}
            matched = [
                pair for pair in report["pairs"] if set(pair["branches"]) <= retained
            ]
            paired = {p for pair in matched for p in pair["branches"]}
            pairs.extend(matched)
            input_record = {
                "name": source_dir.name,
                "manifest_sha256": digest,
                "report_sha256": sha256(report_path),
                "input_shards": src["input_shards"],
                "exclusions": src["exclusions"],
                "frozen_index_sha256": src["frozen_index_sha256"],
                "attempted_in_source": report["n_attempted"],
                "accepted_in_source": report["n_accepted"],
            }
            receipt = source_dir.with_name(source_dir.name + ".modal.json")
            if receipt.is_file():
                remote = json.loads(receipt.read_text())
                require(
                    remote["manifest_sha256"] == digest
                    and remote["report_sha256"] == input_record["report_sha256"],
                    "Source volume receipt mismatch",
                )
                input_record["volume_receipt"] = remote
            inputs_used.append(input_record)
            for ep in eligible:
                parent = ep["parent"]
                selected = dict(ep, source_release_manifest_sha256=digest)
                attempts.append(selected)
                if not ep["accepted"]:
                    continue
                check_completion(ep)
                rows = by_parent[parent]
                require(
                    len(rows) == ep["windows"] and rows, "Source row count mismatch"
                )
                tier, reason = stage_class(
                    ep, {row["phase"] for row in rows}, parent in paired
                )
                catalog = parts(ep)
                clutter = (
                    any(v.startswith("washer_") for v in catalog.values())
                    if catalog
                    else None
                )
                extra = {
                    "curriculum_difficulty": tier,
                    "difficulty_reason": reason,
                    "non_target_washer_present": clutter,
                    "source_release_manifest_sha256": digest,
                }
                selected.update(extra)
                episodes[parent] = {**src["episodes"][parent], **extra}
                for row in rows:
                    name = row["file"]
                    require(
                        row["split"] == "train"
                        and row["source"] == "sim_applied"
                        and row["scene_group"] == ep["scene_group"]
                        and row["instruction"] == ep["instruction"]
                        and Path(name).name == name
                        and not (stage / name).exists(),
                        "Window provenance or filename",
                    )
                    shutil.copyfile(source_dir / name, stage / name)
                    windows.append({**row, **extra})
        require(bool(episodes), "No eligible successful episodes")
        source = {
            "input_releases": inputs_used,
            "selector_sha256": sha256(Path(__file__)),
            "episodes": episodes,
            "fps": 20,
            "horizon": 16,
            "camera_order": ["wrist", "left", "right"],
            "difficulty_rules": RULES,
            "action": "Six applied commanded-target increments in radians and absolute gripper opening at 20 Hz.",
            "selection": "Every moved goal body is a nut or bolt. A stationary washer can be present as a distractor. Null clutter means the source did not identify the decoy asset.",
        }
        if nut_scenes is not None:
            source["nut_scene_recipe_git_blob"] = MODULE_BLOBS["scenes"]
        write(stage / "manifest.json", {"source": source, "windows": windows})
        reference = json.loads((validation / "manifest.json").read_text())
        validation_groups = {
            row["scene_group"]
            for row in reference["windows"]
            if row["split"] == "validation"
        }
        require(
            not validation_groups.intersection(row["scene_group"] for row in windows),
            "A selected scene group is used for reference validation",
        )
        check = verify_loader(stage, windows, validation)
        combined, arrays, origins = read([validation, stage])
        require(len(combined) == len(arrays), "Transfer loader incomplete")
        check.update(
            transfer_loader_windows=len(arrays), transfer_loader_sources=len(origins)
        )
        selected = [e for e in attempts if e["accepted"]]
        coverage = {}
        for name in ("family", "curriculum_difficulty"):
            counts = {}
            for episode in selected:
                count = counts.setdefault(episode[name], {"parents": 0, "windows": 0})
                count["parents"] += 1
                count["windows"] += episode["windows"]
            coverage[name] = counts
        result = {
            "manifest_sha256": sha256(stage / "manifest.json"),
            "n_accepted": len(selected),
            "n_attempted": len(attempts),
            "n_windows": len(windows),
            "n_admitted_scene_groups": len({e["scene_group"] for e in selected}),
            "max_admitted_substep_tcp_force_n": max(
                e["substep_peaks"]["tcp_force_n"] for e in selected
            ),
            "input_releases": inputs_used,
            "attempts": attempts,
            "pairs": pairs,
            "coverage": coverage,
            "window_start_phases": dict(Counter(row["phase"] for row in windows)),
            "loader": check,
        }
        write(stage / "report.json", result)
        stage.rename(output)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--validation", required=True, type=Path)
    parser.add_argument(
        "--nut-source",
        type=Path,
        help="Checkout containing the pinned v1 two-nut scene recipe",
    )
    parser.add_argument("releases", nargs="+", type=Path)
    args = parser.parse_args()
    result = select_release(args.releases, args.out, args.validation, args.nut_source)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "manifest_sha256",
                    "n_accepted",
                    "n_windows",
                    "coverage",
                    "loader",
                )
            },
            indent=2,
        )
    )
