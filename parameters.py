"""Strict offline loading of the scripted policy's numeric calibration."""
from dataclasses import dataclass
import json
import os
from pathlib import Path

import numpy as np

STAGES = ("approach", "descend", "close", "lift", "transfer", "lower",
          "release", "retreat", "retry")
CONTROLS = ("near_m", "max_increment_rad", "chunk_steps", "close_steps",
            "release_steps", "timeout_steps", "occupied_gripper", "max_retries")


@dataclass(frozen=True)
class Parameters:
    heights: dict
    goal_arm_q: np.ndarray
    control: dict
    washer: dict | None = None


def load_parameters(directory=None):
    """No fallback: the submitted snapshot is required, including local runs."""
    root = Path(directory if directory is not None else
                (os.environ.get("RC_WEIGHTS_DIR") or "/weights"))
    try:
        config = json.loads((root / "config.json").read_text())
        if not isinstance(config, dict) or config.get("format") != "visionik-calibration" \
                or type(config.get("schema_version")) is not int or config["schema_version"] not in (1, 2) \
                or config.get("calibration_file") != "calibration.npz" \
                or config.get("goal_camera") != "public-practice-fixed-pose":
            raise ValueError("unsupported calibration config")
        with np.load(root / "calibration.npz", allow_pickle=False) as data:
            required = {"stage_heights", "goal_arm_q", "control"}
            if config["schema_version"] == 2:
                required.add("washer_control")
            if set(data.files) != required:
                raise ValueError("calibration tensor names do not match schema")
            arrays = {name: data[name].copy() for name in required}
        shapes = [("stage_heights", (9,)), ("goal_arm_q", (6,)), ("control", (8,))]
        if "washer_control" in arrays:
            shapes.append(("washer_control", (3,)))
        for name, shape in shapes:
            array = arrays[name]
            if array.shape != shape or array.dtype.kind != "f" or not np.isfinite(array).all():
                raise ValueError(f"invalid numeric calibration: {name}")
        heights, q, control = (arrays[name] for name in ("stage_heights", "goal_arm_q", "control"))
        if not np.all((heights >= .12) & (heights <= .5)):
            raise ValueError("waypoint heights outside supported range")
        if heights[1] != heights[2] or heights[5] != heights[6]:
            raise ValueError("contact holds must preserve their preceding heights")
        if not (heights[3] > heights[1] and heights[4] > heights[5] and heights[7] > heights[6]):
            raise ValueError("lift/transfer/retreat must clear contact waypoints")
        if np.any(np.abs(q) > 2 * np.pi) or abs(q[2]) > np.deg2rad(160):
            raise ValueError("goal capture joints exceed public limits")
        if not (.001 <= control[0] <= .03 and .001 <= control[1] <= .03
                and 1 <= control[2] <= 16 and 1 <= control[3] <= 100
                and 1 <= control[4] <= 100 and 16 <= control[5] <= 600
                and 0 < control[6] < 1 and 0 <= control[7] <= 5):
            raise ValueError("controller calibration outside supported range")
        for index in (2, 3, 4, 5, 7):
            if control[index] != int(control[index]):
                raise ValueError("step counts and retry counts must be integers")
        q.setflags(write=False)
        washer = None
        if "washer_control" in arrays:
            grasp, release, tolerance = arrays["washer_control"]
            if not (.11464 <= grasp <= .122 and .155 <= release <= .22
                    and .0005 <= tolerance <= .005):
                raise ValueError("washer calibration outside supported range")
            washer = dict(grasp_m=grasp, release_m=release, near_m=tolerance)
        return Parameters(dict(zip(STAGES, heights)), q, dict(zip(CONTROLS, control)), washer)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise RuntimeError(f"VisionIK calibration could not load from {root}: {exc}") from exc
