"""Replay recorded wire commands in a new simulator and publish verified windows."""

import argparse
import base64
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from data_pipeline.sim import engine
from data_pipeline.sim.replay import wire_action
from training.playground_fit_data import frame_array
from training.transfer_fit_data import validate

from .capture import measured, new_env
from .common import BACKBONE, HERE, PACK, ROLES, SIZES, TEACHER, dump, sha


def verify_pair(a, b):
    ai, bi = a["initial"], b["initial"]
    if a["seed"] != b["seed"] or [a["size"], b["size"]] != list(SIZES):
        raise ValueError("Unexpected request pair")
    if any(ai[k] != bi[k] for k in ("physics", "images", "proprio")):
        raise ValueError("Current controls differ within pair")
    if a["instruction"] == b["instruction"] or any(
        ai["goal"][r] == bi["goal"][r] for r in ROLES
    ):
        raise ValueError("Missing opposed goal")


def rgb(path):
    with Image.open(path) as image:
        return frame_array(image)[None]


def check_jpeg(packet, group, folder, prefix):
    for role in ROLES:
        if (
            base64.b64decode(packet[group][role])
            != (folder / f"{prefix}-{role}.jpg").read_bytes()
        ):
            raise ValueError(f"Replayed {group} pixels differ at {prefix}/{role}")


def failure(meta):
    if meta["stop"]:
        return "protective stop"
    if meta["selection"]["status"] != "correct":
        return meta["selection"].get("reason") or meta["selection"]["status"]
    name = "m" + str(meta["size"])
    if not meta["contacts"].get(name):
        return "correct source, no pad contact"
    if meta["max_contact_lift_m"].get(name, 0) < 0.035:
        return "contact without 35 mm lift"
    return "lift without held placement"


def complete_frames(calls, steps):
    return {int(t) for t in calls if 0 <= t <= steps - 16}


def replay_one(case, size, root, out, eng, reserved):
    seed = case["seed"]
    folder = root / "episodes" / str(seed) / str(size)
    jpg = folder / "jpeg"
    meta = json.loads((folder / "episode.json").read_text())
    if meta["trajectory_sha256"] != sha(folder / "trajectory.npz"):
        raise ValueError("Changed command journal")
    with np.load(folder / "trajectory.npz", allow_pickle=False) as data:
        journal = dict(data)
    requested = journal["requested"]
    steps = len(requested)
    np.testing.assert_array_equal(
        np.diff(journal["target"], axis=0), journal["action"][:, :6]
    )
    np.testing.assert_array_equal(requested[:, 6], journal["action"][:, 6])
    if (
        len(journal["state"]) != steps + 1
        or len(journal["hashes"]) != steps
        or len(journal["phase"]) != steps
        or steps != meta["steps"]
    ):
        raise ValueError("Incomplete journal")
    accepted = bool(
        meta["success"]
        and meta["released"]
        and meta["decoys_clear"]
        and not meta["stop"]
        and meta["contacts"].get(f"m{size}")
        and meta["max_contact_lift_m"][f"m{size}"] >= 0.035
    )
    frames = complete_frames(journal["calls"], steps) if accepted else set()
    rows = []
    env, raw = new_env(eng, case, size, True)
    try:
        if (
            env.state_hash() != meta["initial"]["physics"]
            or env.state_hash() in reserved
        ):
            raise ValueError("Replayed reset changed or overlaps frozen layout")
        goals = {"images.goal_" + r: rgb(jpg / f"goal-{r}.jpg") for r in ROLES}
        for t, req in enumerate(requested):
            np.testing.assert_array_equal(measured(raw), journal["state"][t])
            if t in frames or t == 0:
                wire = eng.schema.encode_obs(env.spec, t, raw, 90)
                check_jpeg(wire, "images", jpg, t)
                if t == 0:
                    check_jpeg(wire, "goal", jpg, "goal")
                    if (
                        wire["proprio"] != meta["initial"]["proprio"]
                        or wire["instruction"] != meta["instruction"]
                    ):
                        raise ValueError("Replayed public inputs differ")
                    for group, prefix in (("images", "0"), ("goal", "goal")):
                        for role in ROLES:
                            if (
                                sha(jpg / f"{prefix}-{role}.jpg")
                                != meta["initial"][group][role]
                            ):
                                raise ValueError("Reset image fingerprint differs")
                if t in frames:
                    array = dict(
                        goals,
                        **{"images." + r: rgb(jpg / f"{t}-{r}.jpg") for r in ROLES},
                        state=journal["state"][t].astype("f4"),
                        action=journal["action"][t : t + 16].astype("f4"),
                    )
                    validate(array)
                    name = f"dex11-{seed}-m{size}-{t:04}.npz"
                    np.savez_compressed(out / name, **array)
                    parent = f"dex11-{seed}"
                    rows.append(
                        {
                            "file": name,
                            "sha256": sha(out / name),
                            "frame": t,
                            "seed": seed,
                            "parent": parent,
                            "scene_group": parent,
                            "instruction": wire["instruction"],
                            "variant": f"m{size}",
                            "split": "train",
                            "task": "kit_size_pocket",
                            "family": "kit_size_pocket",
                            "object_id": f"nut_m{size}",
                            "source": "sim_applied",
                            "panel": "development_train",
                            "phase": str(journal["phase"][t]),
                        }
                    )
            env.render = t + 1 in frames
            (cmd,) = eng.schema.parse_action(wire_action(req))
            before = env.target.copy()
            result = env.step(cmd)
            raw = result.obs
            np.testing.assert_array_equal(env.target - before, journal["action"][t, :6])
            if env.state_hash() != journal["hashes"][t] or result.done != (
                t == steps - 1
            ):
                raise ValueError(f"Physics or terminal mismatch {seed}/{size}/{t}")
        np.testing.assert_array_equal(measured(raw), journal["state"][-1])
        if (
            result.success != meta["success"]
            or result.score != meta["score"]
            or env.hold != meta["hold"]
            or env.protective_stop != meta["stop"]
            or env.last_eval.decoys_clear != meta["decoys_clear"]
            or env.last_eval.goals[0].released != meta["released"]
        ):
            raise ValueError("Terminal outcome mismatch")
        if accepted and env.hold < eng.HOLD_STEPS:
            raise ValueError("Unverified hold")
        meta.update(
            replayed=True,
            admitted=accepted,
            windows=len(rows),
            trajectory=str((folder / "trajectory.npz").relative_to(root)),
            failure=None if accepted else failure(meta),
        )
        return meta, rows
    finally:
        env.close()


def replay_pair(case, *, root, out, reserved):
    os.environ["RC_SAFETY_STOP"] = "enforce"
    eng = engine.load()
    if engine.provenance(eng)["bundle_published_from"] != PACK:
        raise ValueError("Wrong engine")
    pair = [replay_one(case, s, root, out, eng, reserved) for s in SIZES]
    verify_pair(pair[0][0], pair[1][0])
    print("replayed", case["seed"], [len(rows) for _, rows in pair], flush=True)
    return pair


def publish(root, workers):
    final = root / "windows"
    if final.exists():
        raise FileExistsError(final)
    path = HERE / "evidence/panel.json"
    plan = json.loads(path.read_text())
    capture = json.loads((root / "capture.json").read_text())
    if capture["panel_sha256"] != sha(path) or capture["runtime"] != engine.provenance(
        engine.load()
    ):
        raise ValueError("Replay runtime or panel differs")
    episodes, rows, resets = {}, [], set()
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "windows"
        stage.mkdir()
        worker = partial(
            replay_pair,
            root=root,
            out=stage,
            reserved=set(plan["excluded_reset_hashes"]),
        )
        with ProcessPoolExecutor(workers) as pool:
            for pair in pool.map(worker, plan["cases"]):
                reset = pair[0][0]["initial"]["physics"]
                if reset in resets:
                    raise ValueError("Repeated parent fingerprint")
                resets.add(reset)
                for meta, windows in pair:
                    episodes[f"dex11-{meta['seed']}/m{meta['size']}"] = meta
                    rows.extend(windows)
        if len(rows) != len({r["sha256"] for r in rows}):
            raise ValueError("Duplicate full windows")
        source = dict(
            capture,
            teacher_commit=TEACHER,
            teacher_mode="rgb",
            participant_commit=BACKBONE,
            episodes=episodes,
            action_convention="applied target delta radians and absolute opening",
            camera_order=ROLES,
            hz=20,
            horizon=16,
        )
        dump(stage / "manifest.json", {"source": source, "windows": rows})
        stage.rename(final)
    print("windows", len(rows), "by size", Counter(r["variant"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    publish(**vars(parser.parse_args()))
