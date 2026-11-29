"""Append native precontact jaw-midpoint supervision to existing no-washer-v1 windows."""

import argparse
import base64
import io
import json
import os
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from data_pipeline.sim import engine
from data_pipeline.sim.replay import wire_action
from training.playground_fit_data import frame_array, sha256

from . import mixed

RELEASE = "44ce459fdd90da2714d8e9ff6c73aafad97f2e83264fde03771bd461c5ebe125"
PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
ROLES = ("wrist", "left", "right")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def scene(eng, ep, trajectory, render):
    from rc_engine.tasks.tabletop import TableTask

    seed = ep["seed"]
    if ep["family"] == "nut_size_selection":
        capture = read(trajectory.parents[3] / "capture.json")
        case = capture["case"]
        require(
            case["seed"] == seed
            and case["room"] == ep["room"]
            and case["split"] == "train",
            "nut capture case mismatch",
        )
        spec = case["specs"][str(ep["size"])]
        require(
            spec["instructions"] == [ep["instruction"]]
            and spec["goals"] == [{"part": ep["target"], "seat": ep["seat"]}],
            "nut capture instruction/goal mismatch",
        )
        env = eng.TabletopEnv(TableTask.from_pack(spec))
        env.configure_episode("three_view", 1200, None)
    else:
        _, forks, room = mixed.plan(seed)
        fork = (ep["target"], ep["seat"], ep["instruction"], ep["family"])
        require(fork in forks and room == ep["room"], "mixed curriculum fork mismatch")
        env = mixed.environment(eng, seed, fork)
    env.render = render
    if not env.enforce_safety_stop:
        env.close()
        raise ValueError("native force enforcement disabled")
    return env


def robot_target_contact(env, target):
    for c in env.data.contact[: env.data.ncon]:
        for robot, part in ((int(c.geom1), int(c.geom2)), (int(c.geom2), int(c.geom1))):
            if env._robot_geom[robot] and env._geom_part.get(part) == target:
                return {
                    "robot_geom": env.model.geom(robot).name,
                    "part_geom": env.model.geom(part).name,
                }
    return None


def verified_window(eng, env, release, row, raw, journal, render):
    t = row["frame"]
    path = release / row["file"]
    require(
        path.parent == release and sha256(path) == row["sha256"],
        "window digest mismatch",
    )
    measured = np.r_[raw.joint_pos, raw.gripper]
    packet = eng.schema.encode_obs(env.spec, t, raw, 90) if render else None
    with np.load(path, allow_pickle=False) as item:
        require(
            np.array_equal(item["state"], measured.astype(np.float32)),
            "window pre-action state differs",
        )
        require(
            np.array_equal(
                item["action"], journal["action"][t : t + 16].astype(np.float32)
            ),
            "window action alignment differs",
        )
        if packet is not None:
            require(
                row["instruction"] == packet["instruction"],
                "rendered instruction mismatch",
            )
            for phase, prefix in (("images", "images."), ("goal", "images.goal_")):
                for role in ROLES:
                    with Image.open(
                        io.BytesIO(base64.b64decode(packet[phase][role], validate=True))
                    ) as photo:
                        require(
                            np.array_equal(
                                frame_array(photo)[None], item[prefix + role]
                            ),
                            f"re-rendered {phase}/{role} tensor differs",
                        )
    return measured.tolist()


def label_parent(eng, release, shard, ep, rows, render):
    path = shard / ep["trajectory"]
    require(
        path.resolve().is_relative_to(shard.resolve())
        and sha256(path) == ep["trajectory_sha256"],
        "raw trajectory digest mismatch",
    )
    with np.load(path, allow_pickle=False) as stored:
        journal = dict(stored)
    hashes = (
        journal["hashes"]
        if ep["family"] == "nut_size_selection"
        else journal["state_hash"]
    )
    frames = {r["frame"]: r for r in rows}
    require(
        len(frames) == len(rows) and 0 in frames,
        "released frames missing or duplicated",
    )
    if "calls" in journal:
        require(
            set(frames).issubset(set(journal["calls"])),
            "window not an archived policy call",
        )
    labels = []
    target = ep["target"]
    first = None
    with closing(scene(eng, ep, path, render)) as env:
        raw = env.reset(ep["seed"], {"profile": "public", "room": ep["room"]})
        require(
            env.state_hash() == ep["initial_hash"],
            "source reset differs on this runtime",
        )
        require(
            env.spec.sentence() == ep["instruction"]
            and env.task.part(target).part.part_id == ep["object_id"]
            and env.task.goals[0].part == target,
            "native target, asset or instruction mismatch",
        )
        ids = [env.model.geom(f"gripper/{side}_pad1").id for side in ("left", "right")]
        native_measure = env._safety.measure
        total_substeps = 0

        def measure(data):
            nonlocal total_substeps, first
            values = native_measure(data)
            if first is None:
                contact = robot_target_contact(env, target)
                if contact is not None:
                    first = {
                        "action_frame_zero_based": total_substeps // 10,
                        "physics_substep_zero_based": total_substeps % 10,
                        **contact,
                    }
            total_substeps += 1
            return values

        require(
            robot_target_contact(env, target) is None,
            "already in robot-target contact at reset",
        )
        env._safety.measure = measure
        for t, request in enumerate(journal["requested"]):
            require(
                np.array_equal(np.r_[raw.joint_pos, raw.gripper], journal["state"][t]),
                f"pre-action state differs at {t}",
            )
            if t in frames:
                row = frames[t]
                state = verified_window(eng, env, release, row, raw, journal, render)
                left, right = env.data.geom_xpos[ids].copy()
                midpoint = (left + right) * 0.5
                pos = env.part_pose(target)[0]
                labels.append(
                    {
                        "parent": ep["parent"],
                        "scene_group": ep["scene_group"],
                        "seed": ep["seed"],
                        "split": "train",
                        "frame": t,
                        "phase": str(journal["phase"][t]),
                        "window_file": row["file"],
                        "window_sha256": row["sha256"],
                        "trajectory_sha256": ep["trajectory_sha256"],
                        "pre_action_state_hash": env.state_hash(),
                        "instruction": ep["instruction"],
                        "requested_part": target,
                        "target_body": env.model.body(env.part_body[target]).name,
                        "target_asset": ep["object_id"],
                        "target_xyz_m": pos.tolist(),
                        "left_pad_centre_xyz_m": left.tolist(),
                        "right_pad_centre_xyz_m": right.tolist(),
                        "jaw_midpoint_xyz_m": midpoint.tolist(),
                        "target_minus_jaw_midpoint_m": (pos - midpoint).tolist(),
                        "measured_state": state,
                        "valid": True,
                        "views_verified": render,
                        "visibility": {role: "unknown" for role in ROLES},
                    }
                )
            env.render = render and t + 1 in frames
            before = env.target.copy()
            (action,) = eng.schema.parse_action(wire_action(request))
            result = env.step(action)
            raw = result.obs
            require(
                np.array_equal(
                    np.r_[env.target - before, action.gripper], journal["action"][t]
                )
                and env.state_hash() == hashes[t],
                f"native action or state hash differs at {t}",
            )
            require(
                total_substeps == (t + 1) * 10 and not env.protective_stop,
                "unexpected simulator stop or sample count",
            )
            if first is not None:
                break
        require(first is not None, "no native robot-target contact witnessed")
    for label in labels:
        label["first_target_contact"] = first
    require(bool(labels), "no precontact windows")
    return labels, first


def run(args):
    require(not args.out.exists(), "output directory already exists")
    require(os.environ.get("RC_SAFETY_STOP") == "enforce", "set RC_SAFETY_STOP=enforce")
    require(
        sha256(args.release / "manifest.json") == RELEASE,
        "expected published no-washer-v1 membership",
    )
    eng = engine.load()
    runtime = engine.provenance(eng)
    require(runtime["bundle_published_from"] == PACK, "incorrect native pack")
    manifest = read(args.release / "manifest.json")
    report = read(args.release / "report.json")
    require(report["manifest_sha256"] == RELEASE, "release report identity mismatch")
    selected = manifest["source"]["episodes"]
    windows = defaultdict(list)
    for row in manifest["windows"]:
        require(
            row["split"] == "train" and row["parent"] in selected,
            "invalid training membership",
        )
        windows[row["parent"]].append(row)
    entries = {
        ep["parent"]: ep
        for ep in report["attempts"]
        if ep["parent"] in selected and ep["accepted"]
    }
    require(
        set(entries) == set(windows) == set(selected) and len(entries) == 37,
        "unexpected no-washer-v1 parents",
    )
    source_pool = {
        sh["manifest_sha256"]
        for r in manifest["source"]["input_releases"]
        for sh in r["input_shards"]
    }
    by_parent = {}
    for shard in args.shard:
        path = shard / "manifest.json"
        digest = sha256(path)
        if digest not in source_pool:
            continue
        source = read(path)["source"]
        for parent in source["episodes"].keys() & selected.keys():
            by_parent[parent] = (shard, digest, source["runtime"])
    labels = []
    missing = {}
    parents = {}
    for parent, ep in sorted(
        entries.items(),
        key=lambda pair: (pair[1]["family"] != "nut_size_selection", pair[0]),
    ):
        if parent not in by_parent:
            missing[parent] = "original shard not supplied"
            continue
        shard, digest, platform = by_parent[parent]
        if platform["platform"].split("-")[0] != runtime["platform"].split("-")[0]:
            missing[parent] = "source platform differs: " + platform["platform"]
            continue
        try:
            require(
                platform["mujoco"] == runtime["mujoco"],
                "source MuJoCo version mismatch",
            )
            rows, contact = label_parent(
                eng, args.release, shard, ep, windows[parent], args.render
            )
        except (ValueError, KeyError, OSError) as exc:
            missing[parent] = str(exc)
            print("omitted", parent, str(exc), flush=True)
            continue
        for row in rows:
            row["source_shard_manifest_sha256"] = digest
        labels.extend(rows)
        parents[parent] = {
            "n_labels": len(rows),
            "first_target_contact": contact,
            "trajectory_sha256": ep["trajectory_sha256"],
            "source_shard_manifest_sha256": digest,
            "family": ep["family"],
            "asset": ep["object_id"],
        }
        print(parent, len(rows), contact["action_frame_zero_based"], flush=True)
    require(bool(labels), "no verified precontact rows")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp) / "sidecar"
        stage.mkdir()
        payload = stage / "labels.jsonl"
        with payload.open("w") as f:
            for row in labels:
                f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        info = {
            "training_release_manifest_sha256": RELEASE,
            "source_report_sha256": sha256(args.release / "report.json"),
            "labeler_sha256": sha256(Path(__file__)),
            "labels_sha256": sha256(payload),
            "runtime": runtime,
            "n_labels": len(labels),
            "n_parents": len(parents),
            "definition": "Native world XYZ, metres. Target is rigid body origin; midpoint is the mean of gripper/left_pad1 and gripper/right_pad1 geom centres before the indicated 20 Hz action. Label only matching released windows whose observation precedes the first native robot-to-target contact at any 5 ms substep. First contact action may itself start from a valid precontact observation.",
            "visibility_definition": "Per-camera target visibility is unmeasured. Camera tensor equality does not establish visibility.",
            "coverage_by_target_asset": dict(
                Counter(r["target_asset"] for r in labels)
            ),
            "parents": parents,
            "omitted": missing,
            "rendered_six_views": args.render,
        }
        (stage / "manifest.json").write_text(
            json.dumps(info, indent=2, allow_nan=False) + "\n"
        )
        stage.rename(args.out)
    print(
        f"{len(labels)} offsets from {len(parents)} parents; payload SHA-256 {sha256(args.out / 'labels.jsonl')}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--shard", action="append", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--render",
        action="store_true",
        help="Verify all six replayed camera tensors at every admitted precontact window.",
    )
    run(parser.parse_args())
