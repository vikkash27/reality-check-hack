"""Held-out part mask AP and fixture-seat localization on the training snapshot."""
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

# In the certified writer's order. Tray localization requires all four inner corners.
SEATS = {name: [index] for index, name in enumerate(
    ("bore_m16", "bore_m24", "bore_m30", "hex_m24", "hex_m30", "hex_m36"), 4)}
SEATS["tray"] = [10, 11, 12, 13]


def seat_metrics(examples, radius):
    """One fixture per image. Predictions are (confidence, maximum landmark error in pixels)."""
    positives = sum(present for present, _ in examples)
    ranked = sorted(((confidence, image, error) for image, (_, candidates) in enumerate(examples)
                     for confidence, error in candidates), key=lambda x: -x[0])
    claimed = set()
    flags = []
    for _, image, error in ranked:
        hit = examples[image][0] and image not in claimed and error <= radius
        flags.append(int(hit))
        if hit:
            claimed.add(image)
    n = sum(conf >= .35 for conf, _, _ in ranked)
    hits = sum(flags[:n])
    if not positives:
        return dict(gt=0, predictions=len(flags), status="unsupported", ap=None, pck=None)
    correct = np.cumsum(flags)
    recall = correct / positives
    precision = correct / np.arange(1, len(flags) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    ap = sum((float(envelope[i]) if i < len(flags) else 0)
             for i in np.searchsorted(recall, np.linspace(0, 1, 101))) / 101
    return dict(gt=positives, predictions=len(flags), status="measured", ap=ap,
                pck=hits/positives, missed_gt_at_035=positives-hits,
                precision_at_035=hits/n if n else 0.0)


def evaluate(dataset, segment_descriptor, pose_descriptor, work):
    from ultralytics import YOLO
    from data_pipeline.modular_perception.capture import CLASSES
    root = Path(dataset)
    cert = json.loads((root / "production_certificate.json").read_bytes())
    snap = (root / "snapshot.json").read_bytes()
    digest = sha256(snap).hexdigest()
    if digest != cert["snapshot_sha256"] or cert["status"] != "CERTIFIED":
        raise ValueError("Snapshot certificate mismatch")
    descriptors = {}
    models = {}
    for kind, path in (("segment", segment_descriptor), ("pose", pose_descriptor)):
        d = json.loads(Path(path).read_bytes())
        model_file = Path(path).parent / "model.pt"
        if (d["status"] != "PASS" or not d["production_eligible"] or d["task"] != kind
                or d["snapshot_sha256"] != digest or sha256(model_file.read_bytes()).hexdigest() != d["source_checkpoint_sha256"]):
            raise ValueError(f"Wrong {kind} model for this certified dataset")
        descriptors[kind] = d
        models[kind] = YOLO(str(model_file))
    seg = models["segment"].val(data=str(root/"segment/data.yaml"), split="val", imgsz=640,
        device=0, batch=16, workers=4, plots=False, verbose=False, project=str(work), name="val")
    assert list(models["segment"].names.values()) == list(CLASSES)
    class_rows = {int(class_id): i for i, class_id in enumerate(seg.seg.ap_class_index)}
    parts = {}
    for i, name in enumerate(CLASSES):
        count = int(seg.nt_per_class[i])
        stats = (dict(zip(("precision","recall","mask_AP50","mask_AP50_95"),
                          map(float,seg.seg.class_result(class_rows[i])))) if i in class_rows else {})
        if count and not stats:
            raise ValueError(f"Missing metrics for supported class {name}")
        parts[name] = dict(gt=count, status="measured" if count else "unsupported", **(stats or dict.fromkeys(("precision", "recall", "mask_AP50", "mask_AP50_95"))))
    names = descriptors["pose"]["keypoint_names"]
    assert list(names[4:10]) == list(SEATS)[:6] and names[10:] == [f"tray_inner_{i}" for i in range(4)]
    groups = {seat: [] for seat in SEATS}
    ignored = dict.fromkeys(SEATS, 0)
    directory = root / "pose/images/val"
    images = sorted(directory.glob("*.png"))
    if len(images) != cert["counts"]["val"]:
        raise ValueError("Held-out image count differs from certificate")
    for start in range(0, len(images), 16):
        batch = images[start:start+16]
        results = models["pose"].predict([str(img) for img in batch], stream=True, device=0,
                        imgsz=640, conf=.001, iou=.7, max_det=100, verbose=False)
        for path, res in zip(batch, results, strict=True):
            lines = (root/"pose/labels/val"/path.with_suffix(".txt").name).read_text().splitlines()
            if len(lines) > 1:
                raise ValueError("Expected one fixture at most")
            gt = np.array(lines[0].split()[5:], dtype=float).reshape(14,3) if lines else None
            if gt is not None:
                h,w = res.orig_shape
                gt[:,:2] *= [w,h]
            boxes = res.boxes.conf.cpu().numpy()
            keypoints = res.keypoints.data.cpu().numpy() if res.keypoints is not None else []
            for seat, indices in SEATS.items():
                if gt is not None and not all(gt[indices,2] == 2):
                    ignored[seat] += 1
                    continue
                pred = []
                for box_conf, points in zip(boxes, keypoints, strict=True):
                    confidence = float(box_conf * points[indices,2].min())
                    error = float(np.linalg.norm(points[indices,:2]-gt[indices,:2],axis=1).max()) if gt is not None else float("inf")
                    pred.append((confidence,error))
                groups[seat].append((gt is not None,pred))
    return dict(dataset=dataset, snapshot_sha256=digest, counts=cert["counts"], immutable_models={
        k:d["source_checkpoint_sha256"] for k,d in descriptors.items()}, part_mask_metrics=parts,
        fixture_seat_metrics={k:{"ignored_partial_or_occluded":ignored[k],
            **{f"at_{px}px":seat_metrics(rows,px) for px in (5,10)}} for k,rows in groups.items()},
        definition="Part metrics use Ultralytics mask IoU AP and its F1-selected P/R. Seat AP is 101-point precision envelope with one match/fixture/image, scored by box confidence times minimum required landmark confidence. PCK is recall at confidence >=0.35. Distances are original 640x360 pixels. Tray requires all four inner corners within radius. GT visibility 2 required at every participating landmark. Frames with no labeled fixture count as negatives; occluded/partial seats ignored. Washer-on-bolt goals have no dedicated fixture landmark.",
        raw_mask_metrics={k:float(v) for k,v in seg.results_dict.items()}, timestamp=time.time())
