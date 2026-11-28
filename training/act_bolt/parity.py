"""Check identical public wire packets through data and participant paths."""

import argparse
import base64
import json
import os
import tarfile
from pathlib import Path

import numpy as np
import torch

from .data import rgb
from .model import INPUTS, restore, sample, sha
from .participant import Participant
from .spec import CAMERAS, EXECUTE


@torch.inference_mode()
def compare(packet, offline_images, offline_state, policy, model, transform):
    online_images, online_state = sample(packet)
    data = transform.batch(
        torch.from_numpy(offline_images[None]), torch.from_numpy(offline_state[None])
    )
    live = policy.inputs.batch(
        torch.from_numpy(online_images[None]), torch.from_numpy(online_state[None])
    )
    predicted = transform.predict(model, data)[0, :EXECUTE].numpy()
    reply = policy.act(packet)
    actual = np.asarray(
        [[*row["values"], row["gripper"]] for row in reply["actions"]], dtype="f4"
    )
    np.testing.assert_array_equal(actual, predicted)
    for key in INPUTS + ["observation.state"]:
        torch.testing.assert_close(live[key], data[key], atol=0, rtol=0)
    np.testing.assert_array_equal(online_images, offline_images)
    return {
        "camera_order": list(CAMERAS),
        "rgb_uint8_max_abs": int(
            np.abs(online_images.astype(int) - offline_images).max()
        ),
        "normalized_rgb_max_abs": max(
            float((live[k] - data[k]).abs().max()) for k in INPUTS
        ),
        "normalized_state_max_abs": float(
            (live["observation.state"] - data["observation.state"]).abs().max()
        ),
        "command_increment_max_abs_rad": float(
            np.abs(actual[:, :6] - predicted[:, :6]).max()
        ),
        "absolute_grip_max_abs": float(np.abs(actual[:, 6] - predicted[:, 6]).max()),
        "first_four_rows": actual.tolist(),
    }


def parity(weights, packets, cache, archive):
    os.environ["RC_WEIGHTS_DIR"] = str(weights)
    policy = Participant()
    policy.load()
    model, transform = restore(weights, "cpu")
    result = {}
    for file in sorted(packets.glob("*-0.json")):
        wire = json.loads(file.read_bytes())
        images = np.stack([rgb(base64.b64decode(wire["images"][r])) for r in CAMERAS])
        state = np.asarray(
            [*wire["proprio"]["joint_pos"], wire["proprio"]["gripper"]], dtype="f4"
        )
        result[file.name] = {
            "wire_sha256": sha(file),
            **compare(wire, images, state, policy, model, transform),
        }
    if len(result) != 3:
        raise ValueError("Expected three public calibration reset packets")
    with np.load(cache, allow_pickle=False) as z, tarfile.open(archive) as tar:
        for i in [0, len(z["frames"]) // 2, len(z["frames"]) - 1]:
            t = int(z["frames"][i])
            wire = {
                "images": {
                    r: base64.b64encode(tar.extractfile(f"{t}-{r}.jpg").read()).decode()
                    for r in CAMERAS
                },
                "proprio": {
                    "joint_pos": z["state"][i, :6].tolist(),
                    "gripper": float(z["state"][i, 6]),
                },
            }
            result[f"frozen-view-state/{archive.stem}/{t}"] = compare(
                wire, z["images"][i], z["state"][i], policy, model, transform
            )
    print(
        json.dumps(
            {
                "model_sha256": sha(weights / "model.safetensors"),
                "device": "cpu",
                "cases": result,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("weights", "packets", "cache", "archive"):
        p.add_argument(k, type=Path)
    parity(**vars(p.parse_args()))
