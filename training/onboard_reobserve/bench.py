"""Run one export per process on all predeclared resets through the SDK HTTP server."""
import argparse
import json
import os
from pathlib import Path

import cv2
from evaluation.gemini_phase_planner.runner import engine, policy_endpoint, run_episode

from .export import HERE, ARMS


def run(root, arm, out):
    protocol = json.loads((HERE / "panel.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    os.environ["RC_WEIGHTS_DIR"] = str((root / "weights").resolve())
    os.environ["RC_SAFETY_STOP"] = protocol["safety"]
    eng = engine.load()
    provenance = engine.provenance(eng)
    assert provenance["bundle_published_from"] == protocol["pack"]
    cv2.setNumThreads(1)
    for seed, room in protocol["parents"]:
        for condition in protocol["conditions"]:
            path = out / f"{seed}-{condition}.json"
            if path.exists():
                continue
            with policy_endpoint(root / arm) as (policy, client, load):
                row = run_episode(eng, client, policy, case_id="public", seed=seed,
                                  room=room, condition=condition)
            row.update(arm=arm, load_s=round(load, 6))
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(row, separators=(",", ":"), allow_nan=False))
            temp.replace(path)
            print(arm, seed, condition, row["end"], row["score"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.arm, args.out)
