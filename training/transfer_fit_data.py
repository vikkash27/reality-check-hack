"""Freeze six-view, single-observation panels with complete 16-command labels."""

import argparse
import json
from pathlib import Path

import numpy as np

from training.flux_goals import STREAMS
from training.playground_fit_data import HORIZON, sha256


def validate(array):
    if any(
        array[k].shape != (1, 3, 108, 192) or array[k].dtype != np.uint8
        for k in STREAMS
    ):
        raise ValueError("Expected one uint8 frame per current/goal camera")
    action, state = array["action"], array["state"]
    if (
        action.shape != (16, 7)
        or state.shape != (7,)
        or not np.isfinite(action).all()
        or not np.isfinite(state).all()
        or np.abs(action[:, :6]).max() > 0.050001
        or (action[:, 6] < 0).any()
        or (action[:, 6] > 1).any()
    ):
        raise ValueError("Invalid applied command or observed state")


def baseline(source, out, per_episode):
    doc = json.loads((source / "manifest.json").read_text())
    if tuple(doc["camera_order"]) != STREAMS or doc["horizon"] != HORIZON:
        raise ValueError("Incompatible original dataset")
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for ep in doc["episodes"]:
        folder = source / ep["directory"]
        indices = (
            np.linspace(0, len(ep["starts"]) - 1, min(per_episode, len(ep["starts"])))
            .round()
            .astype(int)
        )
        images = {k: np.load(folder / (k + ".npy"), mmap_mode="r") for k in STREAMS}
        with np.load(folder / "labels.npz") as labels:
            for i in indices:
                t = ep["starts"][i]
                if (
                    not labels["eligible"][t : t + HORIZON].all()
                    or len(labels["eligible"][t : t + HORIZON]) != HORIZON
                ):
                    raise ValueError("Ineligible trajectory window")
                array = {
                    k: v[None] if ".goal_" in k else v[t : t + 1]
                    for k, v in images.items()
                }
                array.update(
                    state=labels["state"][t], action=labels["action"][t : t + HORIZON]
                )
                validate(array)
                name = f"legacy-{ep['directory']}-{t}.npz"
                np.savez_compressed(out / name, **array)
                rows.append(
                    {
                        "file": name,
                        "sha256": sha256(out / name),
                        "parent": ep["parent_id"],
                        "seed": ep["seed"],
                        "split": ep["split"],
                        "panel": "legacy_scene",
                        "family": ep["task_id"],
                        "task": ep["task_id"],
                        "object_id": "bolt"
                        if ep["task_id"] == "bolt_to_tray"
                        else "nut",
                        "frame": t,
                        "scene_group": ep["parent_id"],
                        "instruction": ep["instruction"],
                        "variant": ep["variant"],
                    }
                )
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "source": {"manifest_sha256": sha256(source / "manifest.json")},
                "windows": rows,
            },
            indent=2,
        )
        + "\n"
    )


def read(roots):
    windows, arrays, split_by_scene, sources = [], {}, {}, []
    for n, root in enumerate(roots):
        doc = json.loads((root / "manifest.json").read_text())
        sources.append(
            {"sha256": sha256(root / "manifest.json"), "source": doc["source"]}
        )
        for row in doc["windows"]:
            name = row["file"]
            path = root / name
            if (
                Path(name).name != name
                or name in arrays
                or sha256(path) != row["sha256"]
                or row["split"] not in {"train", "validation"}
                or "final" in row.get("panel", "").lower()
            ):
                raise ValueError(f"Invalid file or split: {name}")
            for field in ("parent", "scene_group"):
                key = (n, field, row.get(field, row["parent"]))
                if split_by_scene.setdefault(key, row["split"]) != row["split"]:
                    raise ValueError(f"Split leakage for {key}")
            if n:
                ep = doc["source"]["episodes"][row["parent"]]
                if (
                    not ep["replayed"]
                    or not ep["physical"]["accepted"]
                    or not ep["physical"]["released"]
                    or row["catalog_split"]
                    != {"train": "development", "validation": "validation"}[
                        row["split"]
                    ]
                    or any(
                        ep[k] != row[k]
                        for k in ("split", "family", "object_id", "scene_group")
                    )
                ):
                    raise ValueError(f"Transfer provenance failed: {name}")
            with np.load(path, allow_pickle=False) as item:
                validate(item)
                arrays[name] = {k: item[k] for k in (*STREAMS, "state", "action")}
            windows.append(
                dict(
                    row,
                    source="legacy" if n == 0 else "transfer",
                    panel=row.get("panel", row["split"]),
                )
            )
    if not any(r["split"] == "train" for r in windows) or not any(
        r["split"] == "validation" for r in windows
    ):
        raise ValueError("Need independent fit and validation parents")
    new_train = [
        r for r in windows if r["source"] == "transfer" and r["split"] == "train"
    ]
    seen_families = {r["family"] for r in new_train}
    seen_objects = {r["object_id"] for r in new_train}
    for r in windows:
        if (
            r["source"] == "transfer"
            and r["panel"] == "validation_family_object"
            and (r["family"] in seen_families or r["object_id"] in seen_objects)
        ):
            raise ValueError("Held-out family or geometry found in training")
    return windows, arrays, sources


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--per-episode", type=int, default=28)
    a = p.parse_args()
    baseline(a.source, a.output, a.per_episode)
