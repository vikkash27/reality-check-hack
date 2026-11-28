"""Independently replay one selected frozen parent with its original collector environment."""

import argparse
import base64
import io
import json
import os
import tarfile
from pathlib import Path

import numpy as np

from .raw import ROLES, digest, require


def replay(source, raw_tar):
    from data_pipeline.sim import engine
    from data_pipeline.sim.replay import wire_action

    eng = engine.load()
    require(
        (eng.dir.parent / "PUBLISHED_FROM").read_text().strip()
        == "60b22acaa2deda6b93b18d8af04e178f62a7c561",
        "Wrong pack",
    )
    require(
        os.environ.get("RC_SAFETY_STOP") == "enforce",
        "Require the recorded safety setting",
    )
    meta = json.loads((source / "episode.json").read_text())
    require(
        meta["seed"] == 23681000 and meta["dx_m"] == 0,
        "Expected the unchanged reference layout",
    )
    require(
        digest((source / "trajectory.npz").read_bytes())
        == "b8a74db7294e7f225f79dbc6e637b20de35604038fde81a09e36c1cc8f8c5dae",
        "Unexpected reference journal",
    )
    env = eng.TabletopEnv(meta["task"])
    env.configure_episode("three_view", 1200, None)
    try:
        env.render = True
        obs = env.reset(
            meta["seed"], options={"profile": "public", "room": meta["room"]}
        )
        require(env.state_hash() == meta["initial_hash"], "Reset diverged")
        with (
            np.load(source / "trajectory.npz", allow_pickle=False) as traces,
            tarfile.open(raw_tar) as tar,
        ):
            journal = dict(traces)
            with np.load(
                io.BytesIO(tar.extractfile("trajectory.npz").read())
            ) as exported:
                data = dict(exported)
                calls = set(data["call_step"].tolist())
                np.testing.assert_array_equal(
                    data["phase"], [c["phase"] for c in meta["calls"]]
                )
                jpeg_count = 0
                for step, row in enumerate(journal["requested"]):
                    measured = [*obs.joint_pos, obs.gripper]
                    np.testing.assert_array_equal(measured, journal["state"][step])
                    np.testing.assert_array_equal(
                        np.float32(measured), data["state"][step]
                    )
                    if step in calls:
                        packet = eng.schema.encode_obs(env.spec, step, obs, 90)
                        require(
                            packet["instruction"] == meta["instruction"],
                            "Instruction divergence",
                        )
                        for role in ROLES:
                            require(
                                base64.b64decode(packet["images"][role])
                                == tar.extractfile(f"{step}-{role}.jpg").read(),
                                "Current JPEG divergence",
                            )
                            require(
                                base64.b64decode(packet["goal"][role])
                                == tar.extractfile(f"goal-{role}.jpg").read(),
                                "Goal JPEG divergence",
                            )
                            jpeg_count += 1
                    (act,) = eng.schema.parse_action(wire_action(row))
                    before = env.target.copy()
                    env.render = (step + 1) in calls or step == meta["steps"] - 1
                    result = env.step(act)
                    applied = np.r_[env.target - before, act.gripper]
                    np.testing.assert_array_equal(applied, journal["action"][step])
                    np.testing.assert_array_equal(
                        applied.astype("float32"), data["action"][step]
                    )
                    require(
                        env.state_hash() == journal["hashes"][step],
                        "Physics divergence",
                    )
                    require(
                        result.done == (step + 1 == meta["steps"]), "Terminal mismatch"
                    )
                    obs = result.obs
        require(
            result.success
            and result.score == meta["score"]
            and not env.protective_stop,
            "Outcome diverged",
        )
        return {
            "seed": meta["seed"],
            "steps": meta["steps"],
            "calls": len(calls),
            "current_jpegs": jpeg_count,
            "goals": 3,
            "trajectory_sha256": digest((source / "trajectory.npz").read_bytes()),
            "final_state_hash": env.state_hash(),
            "score": float(result.score),
        }
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("raw_tar", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.source, args.raw_tar)))
