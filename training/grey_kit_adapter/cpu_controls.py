"""Supplemental matched local physical controls for the early state head and arm hold."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch

from training.grey_kit_adapter.fit import fit
from training.grey_kit_adapter.prepare import CASES, MANIFEST, sha, write


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    doc = json.loads((args.panel / "panel.json").read_text())
    assert doc["manifest_sha256"] == MANIFEST
    xx, yy, ids = [], [], []
    for row in doc["rows"]:
        if row["split"] == "train":
            path = args.panel / row["file"]
            assert sha(path) == row["sha256"]
            with np.load(path) as arr:
                xx.append([*arr["state"], row["frame"] / 24])
                yy.append(arr["action"][:6, :6].mean(0))
                ids.append(row["parent"])
    torch.set_num_threads(2)
    head, fit_info = fit(
        torch.tensor(np.array(xx), dtype=torch.float32),
        torch.from_numpy(np.stack(yy)),
        ids,
        doc["train"],
        8,
    )
    write(args.output / "fit.json", fit_info)
    env = dict(
        os.environ,
        RC_WEIGHTS_DIR=str(args.pilot / "weights"),
        RC_SAFETY_STOP="measure",
        PYTHONPATH=os.pathsep.join(
            (
                ".",
                "rc_sdk",
                str(args.pilot / "source"),
                str(args.cv2),
                str(args.pack / "engine"),
            )
        ),
    )
    assert (args.pack / "PUBLISHED_FROM").read_text().strip() == doc["pack"]
    results = []
    for task, seed, room in CASES:
        for arm in ("classical", "state31", "early_hold"):
            cmd = [
                str(args.engine_python),
                "-u",
                "-m",
                "training.grey_kit_adapter.engine",
                task,
                str(seed),
                room,
                arm,
            ]
            with subprocess.Popen(
                cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
            ) as proc:
                result = None
                try:
                    for line in proc.stdout:
                        if not line.startswith("{"):
                            continue
                        packet = json.loads(line)
                        if "result" in packet:
                            result = packet["result"]
                            break
                        obs = packet["observation"]
                        x = [
                            *obs["proprio"]["joint_pos"],
                            obs["proprio"]["gripper"],
                            obs["step"] / 24,
                        ]
                        with torch.inference_mode():
                            pred = (
                                head(torch.tensor(x, dtype=torch.float32)).tolist()
                                if arm == "state31"
                                else [0.0] * 6
                            )
                        proc.stdin.write(json.dumps(pred) + "\n")
                        proc.stdin.flush()
                finally:
                    if result is None:
                        proc.kill()
                if proc.wait() or result is None:
                    raise RuntimeError("Physical control process failed")
            for r in results:
                if r["seed"] == seed:
                    assert (r["reset"], r["observation_sha256"]) == (
                        result["reset"],
                        result["observation_sha256"],
                    )
            results.append(result)
            write(args.output / "episodes.json", results)
            print(arm, seed, result["success"], result["score"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("pilot", "panel", "engine-python", "cv2", "pack", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
