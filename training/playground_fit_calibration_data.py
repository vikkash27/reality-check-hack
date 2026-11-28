"""Freeze fresh human parents and prepare current-only RGB for deterministic one-step calibration."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from training.playground_fit_data import (
    CAMERAS,
    check_groups,
    real_windows,
    sha256,
    sim_windows,
    write_window,
)

FRESH = {2, 23, 34, 42, 47, 57}
PROSPECTIVE_NUT = {12050, 12051, 12052, 12053}


def real_plan(episodes, legacy):
    used = {w["episode"] for w in legacy if w["source"] == "real_proxy"}
    if FRESH & used:
        raise ValueError("Fresh real test parents overlap the earlier run")
    eligible = [
        e
        for e in episodes
        if e["lineage"]["basis"] == "source_demo"
        and e["observed_outcome"] == "task_success"
        and not e["excluded_episode_reasons"]
    ]
    plan = {}
    for task in sorted({e["task_id"] for e in eligible}):
        task_episodes = [e for e in eligible if e["task_id"] == task]
        fresh = sorted(
            [e for e in task_episodes if e["episode_index"] not in used],
            key=lambda e: hashlib.sha256(
                ("playground-v2-new-parent-v1:" + e["source_sha"]).encode()
            ).digest(),
        )
        if not {e["episode_index"] for e in fresh[:2]} <= FRESH:
            raise ValueError("Six predeclared novel parent IDs disagree with source manifest")
        train = [e for e in task_episodes if e["split"] == "train" and e["episode_index"] not in FRESH]
        for e in sorted(train, key=lambda e: e["source_sha"])[:6]:
            plan[e["episode_index"]] = ("train", 12)
    plan.update({idx: ("validation", 12) for idx in FRESH})
    return plan


def prepare(root, audit, legacy_roots, sim_roots, prospective_root, out):
    import numpy as np

    windows, origins, legacy = [], {}, []
    for d in legacy_roots:
        path = d / "manifest.json"
        m = json.loads(path.read_text())
        origins[d.name] = sha256(path)
        for w in m["windows"]:
            legacy.append(w)
            if w["split"] != "validation":
                continue
            src = d / w["file"]
            if sha256(src) != w["sha256"]:
                raise ValueError("Legacy validation window changed")
            with np.load(src, allow_pickle=False) as data:
                meta = {k: v for k, v in w.items() if k not in ("file", "sha256")}
                meta.update(panel="legacy", legacy_sha256=w["sha256"])
                windows.append(
                    write_window(
                        out,
                        meta,
                        {k: data[k][:1] for k in CAMERAS},
                        data["state"],
                        data["action"],
                        image_count=1,
                    )
                )
    episodes = json.loads((audit / "episode_manifest.json").read_text())
    plan = real_plan(episodes, legacy)
    real, provenance = real_windows(root, audit, out, plan=plan)
    for w in real:
        w["panel"] = "fresh_real" if w["split"] == "validation" else "train"
    windows.extend(real)
    train_seeds = {w["seed"] for w in legacy if w["source"] == "sim_applied" and w["split"] == "train"}

    def sim_select(ep):
        if ep["seed"] in train_seeds and ep["split"] == "train":
            return "train", 16
        return None

    sim, sim_meta = sim_windows(sim_roots, out, selection=sim_select)
    for w in sim:
        w["panel"] = "train"
    windows.extend(sim)
    prospective_meta = {}
    if prospective_root:
        prospective, prospective_meta = sim_windows(
            [prospective_root],
            out,
            selection=lambda ep: ("validation", 12) if ep["seed"] in PROSPECTIVE_NUT else None,
        )
        for w in prospective:
            w["panel"] = "prospective_nut"
        windows.extend(prospective)
    check_groups(windows)
    if {w["episode"] for w in windows if w["panel"] == "fresh_real"} != FRESH:
        raise ValueError("Missing fresh human parent")
    manifest = {
        "source": {
            "legacy_manifest_sha256": origins,
            "real": provenance,
            "sim": sim_meta,
            "prospective": prospective_meta,
        },
        "windows": windows,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("real-root", "audit", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("legacy", "sim-root"):
        parser.add_argument("--" + key, type=Path, action="append", required=True)
    parser.add_argument("--prospective-root", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        staging = Path(tmp) / "windows"
        staging.mkdir()
        prepare(args.real_root, args.audit, args.legacy, args.sim_root, args.prospective_root, staging)
        staging.rename(args.out)
