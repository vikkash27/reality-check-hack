"""Audit label geometry and draw contact sheets; no simulator needed."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .capture import CLASSES, WIDTH, HEIGHT, write_json


def validate(root, output, limit=20):
    from training.modular_perception.dataset import verify_shard
    manifest, records = verify_shard(root)
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frames = [f for r in records for f in r["frames"]]
    colors = [(0, 0, 0)] + [((53 * n) % 200 + 55, (97 * n) % 200 + 55, (151 * n) % 200 + 55) for n in range(1, 100)]
    canvas = Image.new("RGB", (WIDTH * 4, (min(limit, len(frames)) + 3) // 4 * HEIGHT))
    instances, visibility, rooms, splits = Counter(), Counter(), Counter(), Counter()
    mask_pixels, max_projection_error = 0, 0.
    for r in records:
        rooms[r["episode"]["room"]] += 1
        splits[r["split"]] += 1
    for index, frame in enumerate(frames):
        rgb = Image.open(root / frame["image"]).convert("RGB")
        mask = np.array(Image.open(root / frame["instance_mask"]))
        ids = {o["instance_id"] for o in frame["objects"]}
        if set(np.unique(mask)) - {0} - ids:
            raise ValueError("Unknown instance id in raster")
        fixture = [o for o in frame["objects"] if o["class_name"] == "fixture"]
        if len(fixture) != 1 or len(frame["keypoints"]["xy"]) != 14:
            raise ValueError("Missing fixture instance or14landmarks")
        for obj in frame["objects"]:
            actual = int((mask == obj["instance_id"]).sum())
            if actual != obj["visible_pixels"]:
                raise ValueError("Mask area disagrees with annotation")
            if actual:
                instances[obj["class_name"]] += 1
                mask_pixels += actual
        visibility.update(frame["keypoints"]["visibility"])
        # Recover world points from saved calibration and compare with pixel labels.
        kp, cam = frame["keypoints"], frame["camera"]
        camera_xyz = np.array(kp["world_m"]) @ np.array(cam["world_to_camera_R"]).T + cam["world_to_camera_t"]
        K = np.array(cam["K"])
        reprojection = camera_xyz @ K.T
        reprojection = reprojection[:, :2] / reprojection[:, 2:]
        max_projection_error = max(max_projection_error, float(np.max(np.abs(reprojection - kp["xy"]))))
        if not np.allclose(reprojection, kp["xy"], atol=1e-8):
            raise ValueError("Projection/calibration mismatch")
        pose_file = root / "pose" / "labels" / frame["split"] / (Path(frame["image"]).stem + ".txt")
        for line in pose_file.read_text().splitlines():
            values = list(map(float, line.split()))
            if len(values) != 47 or not np.isfinite(values).all():
                raise ValueError("Invalid YOLO pose row")
            if any(v not in (0, 1, 2) for v in values[7::3]):
                raise ValueError("Invalid YOLO visibility")
        seg_file = root / "segment" / "labels" / frame["split"] / (Path(frame["image"]).stem + ".txt")
        for line in seg_file.read_text().splitlines():
            values = list(map(float, line.split()))
            if len(values) < 7 or len(values) % 2 != 1 or not np.isfinite(values).all():
                raise ValueError("Invalid YOLO segmentation row")
            if not 0 <= values[0] < 14 or not all(0 <= v <= 1 for v in values[1:]):
                raise ValueError("YOLO polygon out of range")
        if index < limit:
            overlay = np.array(rgb).copy()
            for obj in frame["objects"]:
                selected = mask == obj["instance_id"]
                overlay[selected] = (.55 * overlay[selected] + .45 * np.array(colors[obj["instance_id"]])).astype(np.uint8)
            tile = Image.fromarray(overlay)
            draw = ImageDraw.Draw(tile)
            for number, ((x, y), v) in enumerate(zip(kp["xy"], kp["visibility"])):
                if v:
                    draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="yellow" if v == 2 else "red")
                    draw.text((x + 4, y), str(number), fill="white")
            draw.text((8, 8), f'{index}: {frame["role"]}/{frame["view"]} {frame["split"]}', fill="white", stroke_width=1, stroke_fill="black")
            canvas.paste(tile, ((index % 4) * WIDTH, (index // 4) * HEIGHT))
    canvas.save(output / "contact-sheet.png")
    result = dict(status="PASS", parents=len(records), frames=len(frames), inspected_sheet_frames=min(limit, len(frames)),
                  hashes_verified=len(manifest["files"]), classes_defined=list(CLASSES),
                  visible_instance_counts=dict(instances), visibility_counts=dict(visibility),
                  rooms=dict(rooms), parent_splits=dict(splits), labelled_pixels=mask_pixels,
                  max_projection_error_px=max_projection_error, render_elapsed_s=manifest["elapsed_s"],
                  source_manifest_sha256=(root / "manifest.sha256").read_text().strip(),
                  note="Automated checks plus contact sheet; visual inspection must be reported separately. LocalCGL warned depth accuracy limited; ModalEGL/OSMesa needs same validation.")
    write_json(output / "validation.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(validate(args.root, args.output, args.limit)))


if __name__ == "__main__":
    main()
