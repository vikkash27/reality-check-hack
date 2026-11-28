"""Post-freeze reset-only intervention on text and goal photographs."""

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from rc_engine import schema
from rc_engine.tasks.tabletop import TableTask, TabletopEnv

from .cases import development, spec


def measure(run):
    from identity import tree

    freeze = json.loads((run / "freeze.json").read_bytes())
    assert tree(run / "arms/updated") == freeze["arms"]["updated"]
    assert tree(run / "weights/updated") == freeze["weights"]["updated"]
    sys.path.insert(0, str(run / "arms/updated"))
    os.environ["RC_WEIGHTS_DIR"] = str(run / "weights/updated")
    from transfer_dispatch.policy import TransferDispatchPolicy

    cv2.setNumThreads(1)
    results = []
    for case in development()[:4]:
        packets = []
        for variant in (0, 1):
            env = TabletopEnv(TableTask.from_pack(spec(case, variant)))
            try:
                env.configure_episode("three_view", 1200, None)
                env.render = True
                raw = env.reset(
                    case["seed"], options=dict(profile="public", room=case["room"])
                )
                wire = schema.encode_obs(env.spec, 0, raw, 90)
                packet = {
                    k: wire[k]
                    for k in ("step", "instruction", "proprio", "images", "goal")
                }
                packets.append(dict(packet, episode_id="anonymous"))
                if variant == 0:
                    xy = {
                        p.name: env.part_pose(p.name)[0][:2].copy()
                        for p in env.task.parts
                    }
            finally:
                env.close()
        assert (
            packets[0]["images"] == packets[1]["images"]
            and packets[0]["proprio"] == packets[1]["proprio"]
        )
        for text in (0, 1):
            for goal in (0, 1):
                policy = TransferDispatchPolicy()
                policy.load()
                policy.act(dict(packets[text], goal=packets[goal]["goal"]))
                diag = policy.diagnostics()
                placements = diag.get("placements", [])
                chosen = None
                if placements:
                    source = placements[0]["source_xy"]
                    chosen = min(xy, key=lambda n: np.linalg.norm(xy[n] - source))
                results.append(
                    dict(
                        seed=case["seed"],
                        family=case["family"],
                        text=text,
                        goal=goal,
                        chosen=chosen,
                        reason=diag["grounding_reason"],
                    )
                )
    return results


if __name__ == "__main__":
    run = Path(os.environ["DEX12_RUN"])
    with (run / "sensitivity.json").open("x") as f:
        json.dump(measure(run), f, indent=2)
