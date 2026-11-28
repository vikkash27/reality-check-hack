"""Capture two label-separated grounding examples from the public fixture task.

Run from the repository root with an engine Python environment and the imported
participant pack on PYTHONPATH. This starts no server.
"""
import base64
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from rc_engine.episode import EpisodeManager
from rc_engine.tasks import builtin_catalog

ROOT = Path(__file__).resolve().parent
TASK = "bolt_and_nut_to_fixture"
CAMERA = "right"
PARTS = ("small_bolt", "large_bolt")
PACK = Path(".local/contestant-pack")
FORM = (
    "This photograph shows a robot workcell with two bolts and a nut. "
    "Looking only at this photograph, is the centre of the physically smaller of "
    "the two bolts to the left or to the right of the centre of the larger bolt? "
    'Return only JSON in the form {"answer":"left"} or {"answer":"right"}.'
)
TOKENS = ("c7f3a8941b6d.jpg", "4a1de8b73f20.jpg")


def evidence(environment):
    renderer = environment._renderer(640, 360)
    renderer.update_scene(environment.data, camera=CAMERA)
    renderer.enable_segmentation_rendering()
    try:
        segmentation = renderer.render()
    finally:
        renderer.disable_segmentation_rendering()

    measurements = {}
    for name in PARTS:
        part = environment.task.part(name).part
        geoms = [geom for geom, owner in environment._geom_part.items() if owner == name]
        mask = np.isin(segmentation[:, :, 0], geoms)
        mask &= segmentation[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        y, x = np.nonzero(mask)
        if len(x) < 80 or x.min() < 3 or x.max() >= 637 or y.min() < 3 or y.max() >= 357:
            return None
        measurements[name] = dict(
            part_id=part.part_id,
            length_under_head_mm=round(1000 * part.length, 2),
            visible_pixels=len(x),
            centroid_px=[round(float(x.mean()), 2), round(float(y.mean()), 2)],
            bbox_xyxy_px=[int(x.min()), int(y.min()), int(x.max()), int(y.max())],
        )
    small, large = (measurements[name] for name in PARTS)
    if not small["length_under_head_mm"] < large["length_under_head_mm"]:
        raise RuntimeError("Part definitions disagree with the expected size order")
    if abs(small["centroid_px"][0] - large["centroid_px"][0]) < 30:
        return None
    sb, lb = small["bbox_xyxy_px"], large["bbox_xyxy_px"]
    if max(sb[0], lb[0]) <= min(sb[2], lb[2]):
        return None
    answer = "left" if small["centroid_px"][0] < large["centroid_px"][0] else "right"
    return answer, measurements


def main():
    environment = builtin_catalog().make(TASK)
    episodes = EpisodeManager({TASK: environment}, jpeg_quality=90)
    selected = {}
    examined = []
    try:
        for seed in range(20):
            reset = episodes.reset(
                dict(task_id=TASK, seed=seed, camera_configuration="three_view", options={"profile": "public"})
            )
            result = evidence(environment)
            examined.append(seed)
            if result is None:
                continue
            answer, measurements = result
            if answer not in selected:
                frame = base64.b64decode(reset["observation"]["images"][CAMERA], validate=True)
                selected[answer] = (seed, environment.episode.room, measurements, frame)
            if len(selected) == 2:
                break
    finally:
        environment.close()
    if len(selected) != 2:
        raise RuntimeError(f"No clear counterbalanced pair in seeds {examined}")

    blind = ROOT / "blind"
    blind.mkdir(exist_ok=True)
    items = []
    labels = []
    for answer, filename in zip(("right", "left"), TOKENS):
        seed, room, measurements, frame = selected[answer]
        (blind / filename).write_bytes(frame)
        items.append({"image": filename, "prompt": FORM})
        labels.append(dict(image=filename, answer=answer, seed=seed, room=room, meshes=measurements,
                           jpeg_sha256=hashlib.sha256(frame).hexdigest()))
    (blind / "packet.json").write_text(json.dumps({"examples": items}, indent=2) + "\n")
    report = {
        "participant_pack_revision": (PACK / "PUBLISHED_FROM").read_text().strip(),
        "mujoco_version": mujoco.__version__,
        "task_id": TASK,
        "profile": "public",
        "camera": CAMERA,
        "frame_size_px": [640, 360],
        "jpeg_quality": 90,
        "step": 0,
        "seeds_examined": examined,
        "method": (
            "The image is the untouched current JPEG from EpisodeManager.reset. A second render from "
            "the same reset state and camera in MuJoCo segmentation mode maps visible foreground "
            "pixels to simulator geometries. Each bolt uses all its geometry IDs; x order of the "
            "visible pixel centroids gives the label. Both masks need at least 80 pixels, a 3 px "
            "image-boundary clearance, disjoint x extents, and 30 px of horizontal centroid separation."
        ),
        "limitations": (
            "Two deliberately clear, counterbalanced public cases. This measures relative bolt "
            "identity in a single still image, with no closed-loop control or hidden-task claim. "
            "The camera is tripod-mounted and retains the normal public episode jitter."
        ),
        "labels": labels,
    }
    (ROOT / "labels.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
