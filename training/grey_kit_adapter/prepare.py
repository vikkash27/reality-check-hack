"""Select clean early call windows after checking final admission and all sibling splits."""

import argparse
import collections
import hashlib
import itertools
import json
import shutil
from pathlib import Path

PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
MANIFEST = "f895910e0de4ddba823f44e386f54636f150f8990271e810f84712f3b2a8a197"
CASES = [
    ("bolt_to_tray", 861408, "industrial_bay"),
    ("bolt_and_nut_to_fixture", 861500, "office"),
    ("bolt_to_tray", 861403, "real_cell"),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def prepare(pilot, out):
    from training.playground_fit_data import check_groups

    folder = pilot / "windows-v2"
    manifest = folder / "manifest.json"
    ready = json.loads((pilot / "READY.json").read_text())
    doc = json.loads(manifest.read_text())
    source = doc["source"]
    assert sha(manifest) == ready["manifest_sha256"] == MANIFEST
    assert (
        source["engine"]["bundle_published_from"] == PACK and source["final_admission"]
    )
    assert len(doc["windows"]) == ready["windows"]
    check_groups(doc["windows"])
    by_layout = {}
    for key, episode in source["episodes"].items():
        for group in (episode["parent"], episode["initial_hash"]):
            assert by_layout.setdefault(group, episode["split"]) == episode["split"]
        assert episode["replayed"]
    rows = [r for r in doc["windows"] if r["variant"] == "clean" and r["frame"] < 24]
    assert {r["parent"] for r in rows} == {r["parent"] for r in doc["windows"]}
    groups = collections.defaultdict(set)
    valid = set()
    for row in rows:
        ep = source["episodes"][row["parent"] + "/clean"]
        assert ep["replay_success"] and ep["success"] and not ep["injected_steps"]
        assert row["split"] == ep["split"] and row["scene_group"] == ep["parent"]
        if row["split"] == "train":
            groups[row["task"]].add(row["parent"])
        else:
            valid.add(row["parent"])
    order = [
        p
        for group in itertools.zip_longest(*(sorted(groups[t]) for t in sorted(groups)))
        for p in group
        if p
    ]
    for task, seed, room in CASES:
        key = f"{task}:{seed}"
        assert (
            key in valid
            and key not in order
            and source["episodes"][key + "/clean"]["room"] == room
        )
    out.mkdir(parents=True, exist_ok=False)
    for row in rows:
        src = folder / row["file"]
        assert src.parent == folder and sha(src) == row["sha256"]
        shutil.copyfile(src, out / src.name)
    protocol = {
        "manifest_sha256": MANIFEST,
        "pack": PACK,
        "train": order,
        "validation": sorted(valid),
        "physical": CASES,
        "rows": rows,
        "seed_plan_sha256": source["seed_plan_sha256"],
    }
    write(out / "panel.json", protocol)
    print(len(rows), len(order), len(valid), sha(out / "panel.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pilot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.pilot, args.output)
