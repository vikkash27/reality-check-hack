"""CPU audit of exported FLUX windows for family overlap and action-informative condition pairs."""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
from itertools import combinations
import json
from pathlib import Path

CAMERAS = ("wrist", "left", "right")
ARM_DIFFERENCE_RAD = 0.005
GRIP_DIFFERENCE = 0.1


def digest(array):
    h = hashlib.sha256()
    h.update(str((array.shape, array.dtype.str)).encode("ascii"))
    h.update(array.tobytes(order="C"))
    return h.hexdigest()


def view_key(data, prefix):
    keys = []
    for role in CAMERAS:
        frames = data[prefix + role]
        if frames.ndim != 4 or frames.shape[0] < 1 or frames.shape[1] != 3 or frames.dtype.name != "uint8":
            raise ValueError(f"Expected uint8 [T,3,H,W] for {prefix}{role}, got {frames.shape}/{frames.dtype}")
        keys.append(digest(frames[0]))
    return tuple(keys)


def audit(manifests):
    import numpy as np

    memberships = {k:defaultdict(set) for k in ("parent", "scene_group", "current_rgb_and_state")}
    rows_by_input = defaultdict(list)
    counts = Counter()
    sources = []
    by_split = Counter()
    by_variant = Counter()
    for manifest in manifests:
        source = manifest.read_bytes()
        windows = json.loads(source)["windows"]
        sources.append({"manifest":str(manifest), "sha256":hashlib.sha256(source).hexdigest(), "windows":len(windows)})
        for row in windows:
            payload = (manifest.parent / row["file"]).read_bytes()
            if hashlib.sha256(payload).hexdigest() != row["sha256"]:
                raise ValueError(f"Window checksum mismatch: {row['file']}")
            with np.load(io.BytesIO(payload), allow_pickle=False) as data:
                current = view_key(data, "images.")
                goal_roles = [role for role in CAMERAS if "images.goal_"+role in data]
                if len(goal_roles) not in (0, 3):
                    raise ValueError(f"Incomplete goal triplet: {row['file']}")
                goal = view_key(data, "images.goal_") if goal_roles else None
                state = data["state"]
                action = data["action"]
                if state.shape != (7,) or action.shape != (16,7) or not np.isfinite(state).all() or not np.isfinite(action).all():
                    raise ValueError(f"Invalid state or action chunk: {row['file']}")
            split = row["split"]
            key = hashlib.sha256("".join((*current, digest(state))).encode("ascii")).hexdigest()
            memberships["parent"][row["parent"]].add(split)
            if "scene_group" in row:
                memberships["scene_group"][row["scene_group"]].add(split)
            memberships["current_rgb_and_state"][key].add(split)
            rows_by_input[key].append(((row["instruction"], goal), action))
            by_split[split] += 1
            by_variant[row.get("variant","unspecified")] += 1
            counts["windows"] += 1
            counts["goal_triplets"] += int(goal is not None)
            counts["goal_identical_to_current_all_views"] += int(goal == current)
            counts["duplicate_roles_within_current_triplet"] += int(len(set(current)) != len(CAMERAS))
            counts["duplicate_roles_within_goal_triplet"] += int(goal is not None and len(set(goal)) != len(CAMERAS))
    pairs = Counter()
    changed_conditions = Counter()
    changed_actions = Counter()
    repeated_groups = differing_groups = informative_groups = ambiguous_groups = 0
    for siblings in rows_by_input.values():
        if len(siblings) < 2:
            continue
        repeated_groups += 1
        different = informative = ambiguous = False
        for (condition_a, action_a), (condition_b, action_b) in combinations(siblings, 2):
            gap = np.abs(action_a - action_b)
            distinct_action = bool(gap[:,:6].max() > ARM_DIFFERENCE_RAD or gap[:,6].max() > GRIP_DIFFERENCE)
            if condition_a != condition_b:
                language_changed = condition_a[0] != condition_b[0]
                goal_changed = condition_a[1] != condition_b[1]
                kind = "both" if language_changed and goal_changed else ("instruction_only" if language_changed else "goal_only")
                changed_conditions[kind] += 1
                changed_actions[kind] += int(distinct_action)
                different = True
                informative |= distinct_action
                pairs["different_condition"] += 1
                pairs["different_condition_and_action"] += int(distinct_action)
            elif distinct_action:
                pairs["same_condition_different_action"] += 1
                ambiguous = True
        differing_groups += int(different)
        informative_groups += int(informative)
        ambiguous_groups += int(ambiguous)
    collisions = {}
    for dimension, values in memberships.items():
        overlap = {key: sorted(splits) for key,splits in values.items() if len(splits)>1}
        collisions[dimension] = {"groups":len(values), "cross_split":len(overlap),
                                 "examples":dict(list(sorted(overlap.items()))[:5])}
    return dict(sources=sources, counts=dict(counts), by_split=dict(by_split), by_variant=dict(by_variant),
                split_overlap=collisions, unique_current_inputs=len(rows_by_input),
                repeated_current_input_groups=repeated_groups, different_condition_groups=differing_groups,
                different_condition_and_action_groups=informative_groups,
                same_condition_different_action_groups=ambiguous_groups,
                condition_pairs={k:{"pairs":changed_conditions[k],"distinct_action":changed_actions[k]}
                                 for k in ("instruction_only","goal_only","both")},
                pair_counts={key:pairs[key] for key in ("different_condition","different_condition_and_action",
                                                         "same_condition_different_action")},
                action_thresholds={"max_one_joint_step_rad":ARM_DIFFERENCE_RAD,"max_abs_gripper_change":GRIP_DIFFERENCE})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = audit(args.manifests)
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        with args.out.open("x") as stream:
            stream.write(encoded)
    else:
        print(encoded, end="")
    if any(v["cross_split"] for v in report["split_overlap"].values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
