import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from .capture import CLASSES, write_json
from .m16_crops import (
    HEIGHT,
    TARGET,
    WIDTH,
    Source,
    crop_window,
    preserve_full_scene,
    remap_instances,
    select_crops,
)


class CropGeometry(unittest.TestCase):
    def test_crop_keeps_target_within_frame(self):
        for bbox in ((0, 0, 15, 24), (610, 327, 640, 360), (22, 26, 380, 28)):
            left, top, right, bottom = crop_window(bbox, 144)
            self.assertEqual(right - left, bottom - top)
            self.assertTrue(0 <= left <= bbox[0] < bbox[2] <= right <= WIDTH)
            self.assertTrue(0 <= top <= bbox[1] < bbox[3] <= bottom <= HEIGHT)

    def test_disconnected_and_tiny_instances_survive_as_single_labels(self):
        mask = np.zeros((36, 36), dtype=np.uint16)
        mask[2:9, 1:4] = 1
        mask[20:27, 32:36] = 1
        mask[12, 20] = 2
        mask[30:36, 24:30] = 3
        roster = [
            {"instance_id": 1, "class_id": TARGET},
            {"instance_id": 2, "class_id": 1},
            {"instance_id": 3, "class_id": len(CLASSES) - 1},
            {"instance_id": 4, "class_id": 2},  # Fully outside the crop.
        ]
        rows = remap_instances(mask, roster)
        self.assertEqual(
            [(instance, cls) for instance, cls, _ in rows],
            [(1, TARGET), (2, 1), (3, 13)],
        )
        remapped = np.zeros(mask.shape, dtype=np.uint8)
        for instance, _, polygon in rows:
            self.assertGreaterEqual(len(polygon), 3)
            self.assertTrue(((0 <= polygon) & (polygon < 1)).all())
            coords = np.floor(polygon * 36 + 1e-8).astype(np.int32)
            cv2.fillPoly(remapped, [coords], instance)
        self.assertEqual(remapped[5, 2], 1)
        self.assertEqual(remapped[23, 34], 1)
        self.assertEqual(remapped[12, 20], 2)
        self.assertEqual(remapped[33, 26], 3)
        self.assertEqual(remapped[7, 30], 0)

    def test_unmapped_raster_id_fails_closed(self):
        mask = np.array([[17]], dtype=np.uint16)
        with self.assertRaisesRegex(ValueError, "Unknown instance"):
            remap_instances(mask, [])


class CropSplit(unittest.TestCase):
    def test_selection_keeps_parent_cohorts_and_skips_occluded_positive(self):
        def parent(name, classes, target_is_occluded=False):
            return Source(
                Path("/data"),
                {},
                {
                    "parent_id": name,
                    "task_id": "task",
                    "episode": {"room": "workshop"},
                    "frames": [
                        {
                            "view": role,
                            "role": "current",
                            "objects": [
                                {
                                    "class_id": cls,
                                    "instance_id": idx + 1,
                                    "bbox_xyxy": (
                                        None
                                        if cls == TARGET and target_is_occluded
                                        else [12, 19, 48, 37]
                                    ),
                                }
                                for idx, cls in enumerate(classes)
                            ],
                        }
                        for role in ("wrist", "left", "right")
                    ],
                },
            )

        sources = [
            parent("positive", [TARGET, 1]),
            parent("negative", [2]),
            parent("occluded", [TARGET, 3], target_is_occluded=True),
            parent("easy", [3]),
        ]
        selected = select_crops(sources, 10, 0.5, 144)
        self.assertEqual(
            [(r["parent_id"], r["kind"]) for r in selected],
            [("positive", "m16"), ("negative", "hard_negative")],
        )
        self.assertEqual(selected, select_crops(reversed(sources), 10, 0.5, 144))

    def test_preserves_original_full_scene_validation_labels_and_pixels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source, stage = root / "ssd", root / "data"
            refs, index_files = [], {}
            split_ids = {"train": "train-parent", "val": "val-parent"}
            for split, parent in split_ids.items():
                lines = []
                for idx in range(6):
                    image = f"{split}-{idx}.png"
                    image_path = source / "segment/images" / split / image
                    label_path = (
                        source / "segment/labels" / split / f"{split}-{idx}.txt"
                    )
                    paths = {}
                    for kind, path in [("rgb", image_path), ("segment", label_path)]:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        relative = path.relative_to(source / "segment")
                        (stage / relative).parent.mkdir(parents=True, exist_ok=True)
                        content = f"{kind}-{image}".encode()
                        path.write_bytes(content)
                        paths[kind] = {"sha256": sha256(content).hexdigest()}
                    refs.append(
                        {"split": split, "name": image, "parent_id": parent, **paths}
                    )
                    lines.append(str(image_path))
                key = f"segment/{split}.txt"
                data = ("\n".join(lines) + "\n").encode()
                (source / key).write_bytes(data)
                index_files[key] = sha256(data).hexdigest()
            write_json(source / "references.json", refs)
            index_files["references.json"] = sha256(
                (source / "references.json").read_bytes()
            ).hexdigest()
            index = {
                "files": index_files,
                "counts": {"train": 6, "val": 6},
                "parents": {parent: split for split, parent in split_ids.items()},
                "excluded_parent_ids": [],
                "effective_validation_parent_sha256": sha256(
                    json.dumps(["val-parent"]).encode()
                ).hexdigest(),
            }
            inventory, parents = preserve_full_scene(stage, stage, source, index)
            self.assertEqual(parents, {"train-parent"})
            self.assertEqual(len(inventory), 24)
            self.assertEqual(
                (stage / "images/val/val-0.png").read_bytes(), b"rgb-val-0.png"
            )
            self.assertEqual(
                (stage / "labels/val/val-0.txt").read_bytes(), b"segment-val-0.png"
            )
            self.assertEqual(
                json.loads((stage / "data.yaml").read_bytes())["val"], "images/val"
            )
