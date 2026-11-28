"""Check matched poses, views and full episodes for the Run 88 release qualification."""

import argparse
import json
from pathlib import Path
from statistics import mean


def http_cases(root, role):
    record = json.loads((root / (role + ".json")).read_text())
    if (
        record["exit"]
        or record["selftest"]["exit"]
        or not record["selftest"]["stdout"].rstrip().endswith("ALL PASS")
    ):
        raise ValueError(f"{role} failed the exact-runtime qualification")
    journals = {
        (j["episode_start"]["task_id"], j["episode_start"]["seed"]): j
        for j in record["journals"]
    }
    rows = []
    for row in record["runner"]["report"]["episodes"]:
        j = journals[(row["task"], row["seed"])]
        if j["substeps"] != row["steps"]:
            raise ValueError(
                "Episode journal has a different length from its official result"
            )
        obs = j["reset"]["observation"]
        rows.append(
            dict(
                row,
                reset=[
                    j["reset"]["physics_sha256"],
                    obs["image_digests"],
                    obs["goal_digests"],
                ],
                action_digest=j["action_log_sha256"],
            )
        )
    return rows


def native_cases(root, role):
    rows = []
    for path in sorted(root.glob(role + "-*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            rows.append(
                {
                    "task": r["task"],
                    "seed": r["seed"],
                    "score": r["score"],
                    "steps": r["steps"],
                    "success": r["success"],
                    "protective_stop": r["protective_stop"],
                    "safety_peaks": r["safety_peaks"],
                    "reset": [r["initial_state_hash"], r["initial_cameras"]],
                    "action_digest": r["action_sha256"],
                }
            )
    return rows


def compare(arms, seeds):
    indexed = {}
    expected = {
        (task, seed)
        for task in ("bolt_to_tray", "bolt_and_nut_to_fixture")
        for seed in seeds
    }
    for role, rows in arms.items():
        index = {(r["task"], r["seed"]): r for r in rows}
        if len(index) != len(rows) or index.keys() != expected:
            raise ValueError(f"{role} has missing, duplicate or unexpected cases")
        indexed[role] = index
    pairs = []
    for task, seed in sorted(expected):
        a, b = (indexed[role][task, seed] for role in ("baseline", "candidate"))
        if a["reset"] != b["reset"]:
            raise ValueError(f"Unmatched reset {task} {seed}")
        pairs.append(
            dict(
                task=task,
                seed=seed,
                same_actions=a["action_digest"] == b["action_digest"],
                **{
                    role: {
                        k: v
                        for k, v in row.items()
                        if k not in ("task", "seed", "reset", "action_digest")
                    }
                    for role, row in (("baseline", a), ("candidate", b))
                },
            )
        )
    return {
        "by_task": {
            task: {
                role: {
                    "n": len(seeds),
                    "completed": sum(r["success"] for r in rows if r["task"] == task),
                    "mean_score": mean(r["score"] for r in rows if r["task"] == task),
                }
                for role, rows in arms.items()
            }
            for task in sorted({task for task, seed in expected})
        },
        "pairs": pairs,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=("amd64", "native"))
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    loader, seeds = (
        (http_cases, range(872410, 872414))
        if args.kind == "amd64"
        else (native_cases, range(882140, 882172))
    )
    out = compare(
        {role: loader(args.input, role) for role in ("baseline", "candidate")}, seeds
    )
    with args.output.open("x") as stream:
        json.dump(out, stream, indent=2, allow_nan=False)
        stream.write("\n")
