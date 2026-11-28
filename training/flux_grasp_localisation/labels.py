"""Replay original applied histories; privileged geometry is confined to this labeller."""

import argparse
import base64
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .frames import ROLES, decision_pair, digest

CHAMPION = "7dc723c6ce81fac35d72a179f6be42bc5663d0c3"


def project(env, point, role):
    cam = env.model.camera(role).id
    local = (point - env.data.cam_xpos[cam]) @ env.data.cam_xmat[cam].reshape(3, 3)
    focal = 180 / np.tan(np.deg2rad(env.model.cam_fovy[cam]) / 2)
    depth = -local[2]
    if depth <= 0:
        return None
    return [319.5 + focal * local[0] / depth, 179.5 - focal * local[1] / depth]


def replay(folder):
    from bolt_transport.pose import estimate
    from vision import decode, side_target, wrist_target

    from data_pipeline.public_curriculum.collect import make_env, reset
    from data_pipeline.sim import engine
    from data_pipeline.sim.replay import wire_action

    eng = engine.load()
    if (
        (eng.dir.parent / "PUBLISHED_FROM").read_text().strip()
        != "60b22acaa2deda6b93b18d8af04e178f62a7c561"
        or os.environ.get("RC_SAFETY_STOP") != "enforce"
    ):
        raise ValueError("Replay environment drift")
    meta = json.loads((folder / "episode.json").read_bytes())
    if digest(folder / "trajectory.npz") != meta["trajectory_sha256"]:
        raise ValueError("Original trajectory mismatch")
    frames = decision_pair(meta["calls"])
    env = make_env(eng, meta)
    rows = []
    with np.load(folder / "trajectory.npz", allow_pickle=False) as journal:
        try:
            env.render = True
            obs = reset(env, meta)
            if env.state_hash() != meta["initial_hash"]:
                raise ValueError("Reset mismatch")
            first = eng.schema.encode_obs(env.spec, 0, obs, 90)
            fit = estimate(first)
            prior = side_target(
                decode(first["images"]["right"]), decode(first["goal"]["right"])
            )
            for step in range(frames[-1] + 1):
                if step in frames:
                    packet = eng.schema.encode_obs(env.spec, step, obs, 90)
                    for role in ROLES:
                        if (
                            base64.b64decode(packet["images"][role])
                            != (folder / f"{step}-{role}.jpg").read_bytes()
                        ):
                            raise ValueError(
                                f"Unmatched camera {meta['seed']}:{step} {role}"
                            )
                    # Exactly 16 mm of shank from the head's bearing face toward the tip.
                    pts = env.bolt_points("bolt")
                    target = pts["under_head"] - 0.016 * pts["axis"]
                    palm = np.asarray(obs.ee_pos)[:2]
                    rgb_fit = (
                        None
                        if prior is None
                        else wrist_target(
                            decode(packet["images"]["wrist"]), packet["proprio"], prior
                        )
                    )
                    if fit is None:
                        rigid_xy = None
                    else:
                        pitch = {
                            "standing": np.pi / 2,
                            "leaning": 1.03,
                            "lying": 0.080,
                        }[fit["pose"]]
                        axis = np.array(
                            [np.cos(fit["heading"]), np.sin(fit["heading"])]
                        ) * np.cos(pitch)
                        rigid_xy = fit["body_xy"] + (0.04065 - 0.016) * axis
                    rows.append(
                        {
                            "seed": meta["seed"],
                            "parent": meta["parent"],
                            "split": meta["split"],
                            "room": meta["room"],
                            "posture": meta["scene"]["parts"]["bolt"]["posture"],
                            "frame": step,
                            "stage": "early" if step == frames[0] else "late",
                            "ee": obs.ee_pos.tolist(),
                            "quat": obs.ee_quat.tolist(),
                            "offset_mm": ((target[:2] - palm) * 1000).tolist(),
                            # Auxiliary projections of the same labelled point for spatial supervision.
                            "pixels": [project(env, target, r) for r in ROLES],
                            "registration_matched": fit is not None,
                            "wrist_matched": rgb_fit is not None,
                            "classic_offset_mm": None
                            if rigid_xy is None
                            else ((rigid_xy - palm) * 1000).tolist(),
                            "wrist_offset_mm": None
                            if rgb_fit is None
                            else ((rgb_fit[0] - palm) * 1000).tolist(),
                        }
                    )
                if step == frames[-1]:
                    break
                (act,) = eng.schema.parse_action(
                    wire_action(journal["requested"][step])
                )
                env.render = (step + 1) in frames
                result = env.step(act)
                if env.state_hash() != journal["hashes"][step] or result.done:
                    raise ValueError("Replay divergence")
                obs = result.obs
        finally:
            env.close()
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--ledger", type=Path, required=True)
    a = p.parse_args()
    import bolt_transport.pose

    champion = Path(bolt_transport.pose.__file__).resolve().parents[1]
    if subprocess.check_output(
        ["git", "-C", str(champion), "rev-parse", "HEAD"], text=True
    ).strip() != CHAMPION or subprocess.check_output(
        ["git", "-C", str(champion), "diff", "HEAD", "--", "*.py"]
    ):
        raise ValueError("Use the frozen geometric participant")
    folders = sorted((a.root / "samples").iterdir())
    folders = [
        f
        for f in folders
        if not json.loads((a.ledger / (f.name + ".json")).read_bytes()).get(
            "collector_platform"
        )
    ]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = [row for pair in pool.map(replay, folders) for row in pair]
    (a.root / "labels-mac.json").write_text(json.dumps(rows, allow_nan=False))
