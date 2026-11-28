"""Convert pinned organiser action-window releases to grouped spatial policy records."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


INDEX = "71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077"
CAMERAS = ["wrist", "left", "right"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    with path.open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    digest = sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def relative(name):
    path = PurePosixPath(name)
    require(not path.is_absolute() and ".." not in path.parts and path.parts, f"Invalid source path {name}")
    return Path(*path.parts)


def checked(volume, ref):
    path = volume / relative(ref["path"])
    require(path.resolve().is_relative_to(volume.resolve()), "Volume path escaped")
    require(file_hash(path) == ref["sha256"], f"Digest mismatch for {path}")
    return path


def baseline(volume, membership):
    cert = json.loads(membership.read_bytes())
    path = volume / f"datasets/scale-public/v1/indexes/{INDEX}.json"
    if path.is_file():
        require(file_hash(path) == INDEX, "Wrong original index")
        rows = [r for s in json.loads(path.read_bytes())["shards"] for r in s["episodes"]]
    else:
        receipts = membership.with_name("parents.json")
        require(cert.get("source_index_sha256") == INDEX and
                file_hash(receipts) == cert["parent_receipts_sha256"], "Require all original parent receipts")
        rows = json.loads(receipts.read_bytes())
    seeds = {r["seed"] for r in rows}
    require(len(rows) == len(seeds) == 312, "Original exclusions must cover 300 training and 12 validation parents")
    if "train_seeds" in cert:
        train, val = map(set, (cert["train_seeds"], cert["validation_seeds"]))
    else:
        retained = [r for r in cert["records"] if r["role"] == "retained"]
        train = {r["seed"] for r in retained if r["split"] == "train"}
        val = {r["seed"] for r in retained if r["split"] == "validation"}
    require(len(train) == 201 and len(val) == 8 and not train & val and train | val <= seeds,
            "Unexpected original no-washer split")
    return seeds, {r["parent"] for r in rows}, {r["initial_hash"] for r in rows}


def unpack(archive, folder):
    # Gzip tar random seeks can decompress the same gigabytes thousands of times.
    # Stage regular files once, without following archive links or extracting metadata.
    names = set()
    with tarfile.open(archive, "r|*") as tar:
        for info in tar:
            if info.isdir():
                continue
            path = relative(info.name)
            require(info.isfile() and path not in names, f"Duplicate or nonregular member {info.name}")
            names.add(path)
            if path.suffix not in (".json", ".npz"):
                continue
            dest = folder / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as out:
                shutil.copyfileobj(tar.extractfile(info), out)


def targets(attempt, evidence):
    goals = attempt.get("goals")
    if goals is not None:
        require(all(g.get("met") is True and g.get("released") is True and g.get("at_rest") is True
                    for g in goals), "Incomplete native goal evidence")
    resolved = None
    if goals and attempt.get("scene_parts"):
        assets = {r["id"]: r["part"] for r in attempt["scene_parts"]}
        resolved = [assets[g["goal"]["part"]] for g in goals]
    if goals and resolved is None and len(goals) == 1:
        goal = goals[0]["goal"]
        if (goal["part"] == attempt.get("target") and attempt.get("object_id") == evidence.get("object_id")
                and goal.get("seat") == attempt.get("seat")):
            resolved = [attempt["object_id"]]
    if goals is None and attempt.get("task") == "nut_size_selection":
        # This producer's single-nut scorer records a measured target witness rather
        # than a generic GoalEvaluation. Require its explicit selector and every decoy.
        witness = attempt["native_physical_witness"]
        choice = attempt["selection"]
        size = attempt["size"]
        target = f"m{size}"
        others = set(attempt["positions"]) - {target}
        require(size in (24, 36) and attempt["target"] == target and attempt["object_id"] == f"nut_m{size}"
                and attempt["seat"] == f"hex_m{size}" and choice["status"] == "correct"
                and choice["predicted"]["kind"] == "nut" and choice["predicted"]["size"] == size
                and choice["predicted"]["seat"] == attempt["seat"] and attempt["released"] is True
                and attempt["decoys_clear"] is True and attempt["hold_steps"] >= 1
                and witness["replayed"] is True and witness["bilateral_lift_steps"]
                and target in attempt["positions"] and set(witness["max_non_target_displacement_m"]) == others
                and all(v <= witness["non_target_displacement_limit_m"]
                        for v in witness["max_non_target_displacement_m"].values()),
                "Unverified scored nut selection")
        resolved = [f"nut_m{size}"]
    if evidence.get("all_scored_goals_verified") is True:
        verified = evidence["target_assets"]
        require(isinstance(verified, list) and (resolved is None or Counter(verified) == Counter(resolved)),
                "Target receipt conflicts with the native scene")
        resolved = verified
    require(resolved and all(re.fullmatch(r"(nut_m\d+|bolt_m\d+x\d+)", a) for a in resolved),
            f"Cannot establish positive nut/bolt-only scored goal identities {resolved}")
    return resolved


def image_triplet(z, prefix):
    images = []
    for camera in CAMERAS:
        a = z[f"images.{prefix}{camera}"]
        require(a.dtype == np.uint8 and a.shape == (1, 3, 108, 192), "Invalid native RGB thumbnail")
        im = Image.fromarray(a[0].transpose(1, 2, 0))
        images.append(np.asarray(im.resize((96, 54), Image.Resampling.BILINEAR)))
    return np.stack(images)


def prepare_track(root, output, rows, ep, attempt, extra, source_sha):
    rows.sort(key=lambda r: r["frame"])
    first = rows[0]
    parent, group, seed = first["parent"], first["scene_group"], first["seed"]
    for e in (ep, attempt):
        require(e["split"] == "train" and e["scene_group"] == group and e["replayed"] is True and
                e["physical"]["accepted"] is True and e["physical"]["released"] is True,
                f"Unadmitted trajectory {parent}")
    require(attempt["accepted"] is True and attempt["native_success"] is True and
            attempt["protective_stop"] is None and attempt["seed"] == seed and attempt["parent"] == parent,
            f"Invalid physical outcome {parent}")
    if "native_done" in attempt:
        require(attempt["native_done"] is True, f"Incomplete scorer run {parent}")
    metadata = dict(ep, **{k: v for k, v in extra.items() if k not in ep})
    if ep.get("target_assets") is not None and extra.get("target_assets") is not None:
        require(ep["target_assets"] == extra["target_assets"], f"Conflicting target audits {parent}")
    target_assets = targets(attempt, metadata)
    frames = np.array([r["frame"] for r in rows], dtype=np.int32)
    require(frames[0] >= 0 and np.all(np.diff(frames) > 0), f"Repeated or invalid observation ticks {parent}")
    states, actions, current = [], [], []
    goal = None
    full_goal_digest = None
    stream = sha256()
    previous_action = None
    previous_frame = None
    for row in rows:
        require(all(row.get(k) == first.get(k) for k in ("seed", "parent", "scene_group", "split", "instruction",
                                                         "family", "variant", "room")) and row["split"] == "train" and
                row["source"] == "sim_applied" and bool(row["instruction"]), f"Mixed parent/input lineage {parent}")
        path = root / relative(row["file"])
        data = path.read_bytes()
        require(sha256(data).hexdigest() == row["sha256"], f"Changed action window {path}")
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            state, action = z["state"], z["action"]
            require(state.shape == (7,) and np.isfinite(state).all() and 0 <= state[-1] <= 1, "Invalid measured state")
            require(action.shape == (16, 7) and np.isfinite(action).all() and np.abs(action[:, :6]).max() <= .050001
                    and 0 <= action[:, 6].min() <= action[:, 6].max() <= 1, "Invalid applied action")
            if previous_action is not None and row["frame"] - previous_frame < 16:
                offset = row["frame"] - previous_frame
                require(np.array_equal(previous_action[offset:], action[:16-offset]), "Inconsistent overlapping actions")
            previous_frame, previous_action = row["frame"], action
            states.append(state.astype("float32"))
            actions.append(action[:6].astype("float32"))
            current.append(image_triplet(z, ""))
            raw_goal = sha256(b"".join(z[f"images.goal_{view}"].tobytes() for view in CAMERAS)).hexdigest()
            if goal is None:
                goal = image_triplet(z, "goal_")
                full_goal_digest = raw_goal
            require(raw_goal == full_goal_digest, f"Goal changed within trajectory {parent}")
            stream.update(f"{row['frame']} {row['sha256']}\n".encode("ascii"))
    lower_bound = int(frames[-1]) + 16
    exact = attempt.get("steps", ep.get("steps"))
    require(exact is None or (isinstance(exact, int) and exact >= lower_bound), f"Window past physical end {parent}")
    if ep.get("steps") is not None and attempt.get("steps") is not None:
        require(ep["steps"] == attempt["steps"], "Conflicting episode lengths")
    raw_digest = attempt.get("trajectory_sha256") or ep.get("trajectory_sha256") or extra.get("trajectory_sha256")
    if raw_digest:
        require(re.fullmatch(r"[a-f0-9]{64}", raw_digest) and all(not v or v == raw_digest for v in
                (attempt.get("trajectory_sha256"), ep.get("trajectory_sha256"), extra.get("trajectory_sha256"))),
                "Conflicting trajectory digests")
    states = np.stack(states)
    next_state, future_frame = np.zeros_like(states), np.full(len(frames), -1, np.int32)
    next_state[:-1], future_frame[:-1] = states[1:], frames[1:]
    fn = sha256(parent.encode()).hexdigest() + ".npz"
    path = output / fn
    require(not path.exists(), f"Duplicate trajectory {parent}")
    phases = [str(r["phase"]) for r in rows]
    np.savez(path, current=np.stack(current), goal=goal, frame=frames, state=states, actions=np.stack(actions),
             mask=np.ones((len(rows), 6), bool), phase=np.asarray(phases), instruction=first["instruction"],
             future_state=next_state, future_frame=future_frame, future_state_mask=future_frame >= 0)
    return dict(seed=seed, scene_group=group, parent=parent, split="train", family=first["family"], room=first["room"],
                target_assets=target_assets, trajectory_sha256=raw_digest or stream.hexdigest(),
                trajectory_digest_kind="producer_full_trajectory" if raw_digest else "ordered_applied_windows",
                ordered_windows_sha256=stream.hexdigest(), archive_sha256=source_sha, file=fn, sha256=file_hash(path),
                initial_hash=attempt["initial_hash"], curriculum_difficulty=ep.get("curriculum_difficulty"),
                non_target_washer_present=ep.get("non_target_washer_present"),
                windows=len(rows), valid_action_rows=len(rows)*6,
                steps=exact or lower_bound, steps_exact=exact is not None, last_observed_action_end=lower_bound,
                future_state_pairs=len(rows)-1, instruction=first["instruction"], sampling_phases=dict(Counter(phases)))


def convert(volume, sources, baseline_membership, output):
    forbidden_seeds, forbidden_groups, forbidden_hashes = baseline(volume, baseline_membership)
    spec = json.loads(sources.read_bytes())
    require(spec["archives"] and not output.exists(), "Missing archives or output already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp)/"spatial"
        staged.mkdir()
        records, group_by_seed, group_by_hash, seed_by_group, trajectory_owners = [], {}, {}, {}, {}
        for ref in spec["archives"]:
            archive = checked(volume, ref)
            extra = {}
            if "target_audit" in ref:
                extra = json.loads(checked(volume, ref["target_audit"]).read_bytes())["episodes"]
            with TemporaryDirectory(dir=tmp) as unpacked:
                folder = Path(unpacked)
                unpack(archive, folder)
                manifests = list(folder.rglob("manifest.json"))
                matched = [p for p in manifests if file_hash(p) == ref["manifest_sha256"]]
                require(len(matched) == 1, f"Expected one pinned window manifest in {archive}")
                root = matched[0].parent
                manifest = json.loads(matched[0].read_bytes())
                report = json.loads((root/"report.json").read_bytes())
                require(report.get("manifest_sha256", ref["manifest_sha256"]) == ref["manifest_sha256"],
                        "Physical report refers to another window manifest")
                source = manifest["source"]
                require(source["fps"] == 20 and source["horizon"] == 16 and source["camera_order"] == CAMERAS,
                        "Unrecognised source contract")
                episodes = source["episodes"]
                attempts = defaultdict(list)
                for a in report["attempts"]:
                    if a.get("accepted") is True and a.get("parent") in episodes:
                        attempts[a["parent"]].append(a)
                grouped = defaultdict(list)
                for w in manifest["windows"]:
                    grouped[w["parent"]].append(w)
                require(grouped and grouped.keys() == episodes.keys(), "Episode and window membership differs")
                for parent, rows in grouped.items():
                    require(len(attempts[parent]) == 1, f"Ambiguous accepted physical witness {parent}")
                    a = attempts[parent][0]; seed, group, initial = a["seed"], a["scene_group"], a["initial_hash"]
                    require(seed not in forbidden_seeds and group not in forbidden_groups and parent not in forbidden_groups
                            and initial not in forbidden_hashes, f"Original parent overlap {parent}")
                    require(group_by_seed.setdefault(seed,group) == group and seed_by_group.setdefault(group,seed) == seed
                            and group_by_hash.setdefault(initial,group) == group and re.fullmatch(r"[a-f0-9]{64}", initial),
                            "Inconsistent sibling layout grouping")
                    rec = prepare_track(root, staged, rows, episodes[parent], a, extra.get(parent, {}), ref["sha256"])
                    dg = rec["trajectory_sha256"]
                    require(dg not in trajectory_owners, f"Duplicate applied trajectory {trajectory_owners.get(dg)} / {parent}")
                    trajectory_owners[dg] = parent
                    records.append(rec)
        summary = dict(format="pure-spatial-expanded-train-v1", records=records, source_spec_sha256=file_hash(sources),
            baseline_membership_sha256=file_hash(baseline_membership), original_index_sha256=INDEX,
            archives=[r["sha256"] for r in spec["archives"]], unique_scene_groups=len(seed_by_group),
            trajectories=len(records), family_counts=dict(Counter(r["family"] for r in records)),
            windows=sum(r["windows"] for r in records), valid_action_rows=sum(r["valid_action_rows"] for r in records),
            future_state_pairs=sum(r["future_state_pairs"] for r in records))
        (staged/"manifest.json").write_text(json.dumps(summary,indent=2)+"\n")
        staged.rename(output)
    print(json.dumps({k:v for k,v in summary.items() if k!="records"}),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("volume","sources","baseline-membership","output"):
        parser.add_argument("--"+flag, required=True, type=Path)
    convert(**vars(parser.parse_args()))
