"""Recompute student decisions and native geometry for a correction-only fit export."""

import argparse
import json
import os
import shutil
import tarfile
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from data_pipeline.expanded_native.collect import (
    Witness,
    json_digest,
    measured,
    wire_step,
)
from data_pipeline.expanded_native.release import exclusion_index
from data_pipeline.public_curriculum.collect import write
from training.playground_fit_data import sha256
from training.transfer_fit_data import read

from . import collect


def require(check, reason):
    if not check:
        raise ValueError(reason)


def verify_episode(eng, ep, folder, predict):
    seed = ep["seed"]
    spec, target, other, room = collect.recipe(seed)
    require(ep["task_spec"] == spec, "Training scene recipe changed")
    cut = ep["retry_start"]
    require(
        0 < cut < ep["steps"] and seed in collect.TRAIN, "Invalid training-only suffix"
    )
    require(
        sha256(folder / "trajectory.npz") == ep["trajectory_sha256"],
        "Raw trajectory checksum",
    )
    chunks = json.loads((folder / "student-calls.json").read_text())
    starts = {call["frame"]: call for call in chunks}
    require(
        sorted(starts) == list(range(0, cut, 6)), "Unexpected policy prefix cadence"
    )
    snapshot = json.loads((folder / "handoff-snapshot.json").read_text())
    with (
        np.load(folder / "trajectory.npz", allow_pickle=False) as j,
        closing(collect.make_env(eng, spec)) as env,
    ):
        env.render = True
        raw = env.reset(seed, {"profile": "public", "room": room})
        env.render = False
        require(env.state_hash() == ep["initial_hash"], "Reset state")
        witness = Witness(env)
        initial = env.part_pose(target)[0]
        decoy = env.part_pose(other)[0]
        initial_pad = collect.geometry(env, target)[0]
        max_drift = 0.0
        lift = 0.0
        max_gap = 0
        gap = 0
        before_release = None
        first_touch = None
        approach_frames = []
        for i, req in enumerate(j["requested"]):
            source = "student" if i < cut else "expert"
            require(j["source"][i] == source, "Incorrect intervention ownership")
            if i == cut:
                require(
                    snapshot == env.replay_snapshot(), "Native handoff snapshot differs"
                )
                require(
                    env.state_hash() == ep["handoff"]["state_hash"],
                    "Native handoff state",
                )
                c, g, _, _ = collect.geometry(env, target)
                require(
                    i >= 12
                    and initial_pad[2] - c[2] >= 0.055
                    and c[2] - g[2] < 0.155
                    and np.linalg.norm((c - g)[:2]) >= 0.04
                    and not env._contact_parts(),
                    "Handoff is not a contact-free descending lateral miss",
                )
            if i in starts:
                env.render = True
                raw = env._obs()
                env.render = False
                packet = eng.schema.encode_obs(env.spec, i, raw, 90)
                require(
                    json_digest(packet) == starts[i]["packet_sha256"],
                    "Student packet digest",
                )
                predicted = predict(packet)
                require(
                    np.array_equal(predicted, starts[i]["requested"]),
                    "Checkpoint predictions differ",
                )
            if i < cut:
                require(not env._contact_parts(), "Part touched before intervention")
                require(
                    np.array_equal(req, predicted[i % 6]),
                    "Student prefix action differs",
                )
            coords = collect.geometry(env, target)
            if first_touch is None and target in env._contact_parts():
                first_touch = i
            if i >= cut and first_touch is None:
                centre, grasp, position, _rotation = coords
                approach_frames.append(
                    {
                        "frame": i,
                        "jaw_midpoint_xyz_m": centre.tolist(),
                        "target_xyz_m": position.tolist(),
                        "grasp_xyz_m": grasp.tolist(),
                        "target_minus_jaw_m": (position - centre).tolist(),
                        "grasp_minus_jaw_m": (grasp - centre).tolist(),
                    }
                )
            for name, actual in (
                ("state", measured(raw)),
                ("commanded_target_before", env.target),
                ("pad_centre_xyz", coords[0]),
                ("geometric_grasp_xyz", coords[1]),
                ("measured_part_xyz", coords[2]),
                ("measured_part_rotation", coords[3]),
            ):
                require(np.array_equal(j[name][i], actual), f"{name} at {i}")
            phase = j["phase"][i]
            if phase == "release" and before_release is None:
                before_release = (
                    len(witness.observe(env).get(target, ())) == 2 and req[6] == 1.0
                )
            result, applied = wire_step(eng, env, req)
            raw = result.obs
            require(
                result.done == (i == ep["steps"] - 1)
                and not env.protective_stop
                and not witness.exceeded(),
                "Terminal/safety mismatch",
            )
            require(
                np.array_equal(j["action"][i], applied)
                and np.array_equal(j["commanded_target_after"][i], env.target)
                and j["state_hash"][i] == env.state_hash(),
                f"Applied action/target/physics at {i}",
            )
            bilateral = len(witness.observe(env).get(target, ())) == 2
            require(j["bilateral"][i] == bilateral, "Target jaw witness")
            if phase == "test_lift" and bilateral:
                lift = max(lift, float(env.part_pose(target)[0][2] - initial[2]))
            if lift >= 0.025 and before_release is None:
                gap = 0 if bilateral else gap + 1
                max_gap = max(max_gap, gap)
            max_drift = max(
                max_drift, float(np.linalg.norm(env.part_pose(other)[0] - decoy))
            )
        require(
            result.success
            and env.hold >= eng.HOLD_STEPS
            and env.last_eval.goals[0].released
            and env.last_eval.goals[0].at_rest
            and before_release
            and lift >= 0.025
            and max_gap <= 2
            and max_drift <= 0.004,
            "Physical correction admission",
        )
        require(witness.peaks() == ep["substep_peaks"], "Safety peaks")
        return {
            "first_target_contact_observed_preaction": first_touch,
            "training_only_precontact_geometry": approach_frames,
            "replayed_steps": ep["steps"],
            "recomputed_model_chunks": len(starts),
            "student_prefix_excluded_steps": cut,
            "expert_steps": ep["steps"] - cut,
            "verified_lift_m": lift,
            "maximum_missing_contacts": max_gap,
            "max_decoy_drift_m": max_drift,
            "released": True,
            "safety_peaks": witness.peaks(),
            "handoff_snapshot_sha256": sha256(folder / "handoff-snapshot.json"),
            "raw_trajectory_sha256": ep["trajectory_sha256"],
            "student_calls_sha256": sha256(folder / "student-calls.json"),
        }


def raw_evidence(root):
    """Archive the exact source shards and diagnostic journals outside the fit directory."""
    archive = root / "raw-evidence.tar.gz"
    receipt = root / "raw-evidence-receipt.json"
    if receipt.exists():
        item = json.loads(receipt.read_text())
        require(
            sha256(archive) == item["archive"]["sha256"],
            "Existing raw receipt mismatch",
        )
        return item
    paths = [
        root / "manifest.json",
        root / "report.json",
        *root.glob("*.npz"),
        *(p for p in (root / "episodes").rglob("*") if p.is_file()),
    ]
    with tarfile.open(archive, "x:gz") as tar:
        for path in sorted(paths):
            tar.add(path, arcname=str(path.relative_to(root)))
    item = {
        "kind": "raw_correction_context",
        "archive": {"sha256": sha256(archive), "bytes": archive.stat().st_size},
        "weights_sha256": collect.WEIGHTS,
        "raw_manifest_sha256": sha256(root / "manifest.json"),
        "raw_report_sha256": sha256(root / "report.json"),
        "files": len(paths),
    }
    write(receipt, item)
    return item


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    root = args.raw
    original = json.loads((root / "manifest.json").read_text())
    report = json.loads((root / "report.json").read_text())
    require(
        sha256(root / "manifest.json") == report["manifest_sha256"],
        "Raw manifest checksum",
    )
    require(
        sha256(Path(collect.__file__)) == original["source"]["collector_sha256"],
        "Original collector code changed",
    )
    require(
        os.environ.get("RC_SAFETY_STOP") == "enforce", "Native safety must be enabled"
    )
    eng = collect.engine.load()
    require(
        collect.engine.provenance(eng) == original["source"]["runtime"],
        "Recompute on original engine/runtime",
    )
    predict, _ = collect.load_student(eng, args.weights, args.model_root)
    excluded, hashes, exclusions = exclusion_index(args.frozen_index, args.exclude)
    require(not set(collect.TRAIN) & excluded, "Prior seed overlap")
    require(
        {x["seed"] for x in report["attempts"]} == set(collect.TRAIN),
        "Training lease membership differs",
    )
    require(
        all(e["initial_hash"] not in hashes for e in report["attempts"]),
        "Prior physical reset overlap",
    )
    require(
        not set(collect.TRAIN) & set(range(31861000, 31861012)),
        "Nut-evaluation overlap",
    )
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        fit = Path(tmp) / "fit"
        fit.mkdir()
        verified = {}
        membership = {}
        for ep in report["attempts"]:
            if not ep["accepted"]:
                continue
            parent = ep["parent"]
            verified[parent] = verify_episode(
                eng, ep, root / "episodes" / parent, predict
            )
            membership[parent] = {
                "replayed": True,
                "physical": {
                    "accepted": True,
                    "released": verified[parent]["released"],
                },
                "split": "train",
                "family": ep["task"],
                "object_id": ep["object_id"],
                "scene_group": ep["scene_group"],
            }
        windows = original["windows"]
        for row in windows:
            parent = row["parent"]
            item = verified[parent]
            t = row["frame"]
            require(
                item["student_prefix_excluded_steps"]
                <= t
                <= item["replayed_steps"] - 16,
                "Prefix or incomplete suffix window",
            )
            require(
                row["split"] == "train"
                and row["family"] == membership[parent]["family"]
                and Path(row["file"]).name == row["file"],
                "Training membership",
            )
            require(
                sha256(root / row["file"]) == row["sha256"], "Window content changed"
            )
            with (
                np.load(root / row["file"]) as window,
                np.load(root / "episodes" / parent / "trajectory.npz") as raw,
            ):
                require(
                    np.array_equal(
                        window["action"], raw["action"][t : t + 16].astype(np.float32)
                    )
                    and np.array_equal(
                        window["state"], raw["state"][t].astype(np.float32)
                    ),
                    "Window alignment",
                )
            for label in item["training_only_precontact_geometry"]:
                if label["frame"] == t:
                    row["training_only_precontact_geometry"] = label
                    break
            shutil.copyfile(root / row["file"], fit / row["file"])
        source = dict(
            original["source"],
            episodes=membership,
            raw_manifest_sha256=report["manifest_sha256"],
            audit_sha256=sha256(Path(__file__)),
            raw_evidence=raw_evidence(root),
        )
        write(fit / "manifest.json", {"source": source, "windows": windows})
        check = collect.verify_loader(fit, windows, args.validation)
        combined, arrays, _ = read([args.validation, fit])
        write(
            fit / "certification.json",
            {
                "raw_manifest_sha256": report["manifest_sha256"],
                "fit_manifest_sha256": sha256(fit / "manifest.json"),
                "raw_report_sha256": sha256(root / "report.json"),
                "verified": verified,
                "excluded_seed_and_hash_catalogs": exclusions,
                "rejected_training_seeds": [
                    e["seed"] for e in report["attempts"] if not e["accepted"]
                ],
                "windows": len(windows),
                "transfer_loader_combined_windows": len(combined),
                "transfer_loader_combined_arrays": len(arrays),
                "fit_loader": check,
            },
        )
        certificate = json.loads((fit / "certification.json").read_text())
        write(
            fit / "report.json",
            dict(
                certificate,
                n_attempted=len(report["attempts"]),
                n_accepted=len(verified),
                n_windows=len(windows),
                manifest_sha256=sha256(fit / "manifest.json"),
                student_weights_sha256=collect.WEIGHTS,
                raw_evidence=source["raw_evidence"],
                geometry_semantics="training-only pre-action world coordinates in metres; pad midpoint is mean of the two pad centres",
            ),
        )
        fit.rename(args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "out", "weights", "model-root", "validation", "frozen-index"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--exclude", nargs="+", type=Path, required=True)
    run(p.parse_args())
