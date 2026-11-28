"""Compare blind RGB proposals against native labels and the frozen adaptive inventory."""

import argparse
import base64
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from .panel import ADAPTIVE_SHA, CAMERAS, FAMILIES, PACK_SHA

MIN_VISIBLE = 16
MATCH_IOU = .20
USABLE_XY_M = .045
# Published fastener dimensions. The learned model predicts a physical dimension.
ACROSS_FLATS = {12:18,16:24,20:30,24:36,30:46,36:55}
WASHER_DIAMETERS = {12:24,16:30,20:37,33:60}


def read(path):
    return json.loads(path.read_text())


def wire(root, row):
    def encode(phase):
        return {v:base64.b64encode((root/f).read_bytes()).decode("ascii") for v,f in row[phase].items()}
    return dict(images=encode("images"),goal=encode("goal"),proprio=row["proprio"],
                instruction=row["instruction"],step=0,episode_id="detector-score")


def adaptive(root, observation):
    from fastener_goals import grounding
    from fixture import perception
    from kit_choice import kit_models

    obs = wire(root,observation)
    return grounding.inventory(obs,outlines=kit_models())


def baseline_record(rows, camera, observation):
    from fixture import perception

    result = []
    for row in rows:
        if row.kind=="washer":
            size = WASHER_DIAMETERS.get(row.size)
            elevation, yaw = 90., None
        else:
            size = row.size if row.kind=="bolt" else ACROSS_FLATS.get(row.size)
            pose = perception._fit(row.pixels,camera,row.kind,"side",observation)
            mode = pose["pose"]
            elevation = ({"standing":90.,"lying":0.,"leaning":30.}.get(mode)
                         if row.kind=="bolt" else {"lying":90.,"on_edge":0.}.get(mode))
            yaw = None if mode not in {"lying","on_edge","leaning"} else math.degrees(pose["yaw"])
        result.append(dict(kind=row.kind,pixels=np.asarray(row.pixels,dtype=int).tolist(),size_mm=size,
                           elevation_deg=elevation,yaw_deg=yaw,xy=row.xy.tolist()))
    return result


def parse_predictions(path, observations):
    raw = read(path)
    rows = {(item["parent"],item["pose"]):item for item in raw}
    if len(rows)!=len(raw) or set(rows)!={(r["parent"],r["pose"]) for r in observations}:
        raise ValueError("Predictions and final scene IDs differ")
    return rows


def assign(detections, labels, mask):
    gt = {n:row for n,row in labels.items() if np.count_nonzero(mask==row["id"])>=MIN_VISIBLE}
    overlaps = []
    for j,det in enumerate(detections):
        pixels = np.asarray(det["pixels"],dtype=int)
        ids = mask[pixels[:,1],pixels[:,0]]
        for name,part in gt.items():
            if part["kind"]!=det["kind"]:
                continue
            intersection = int(np.count_nonzero(ids==part["id"]))
            iou = intersection/(len(ids)+np.count_nonzero(mask==part["id"])-intersection)
            if iou>=MATCH_IOU:
                overlaps.append((iou,j,name))
    paired, unused = {}, set(range(len(detections)))
    for iou,j,name in sorted(overlaps,reverse=True):
        if j in unused and name not in paired:
            paired[name] = (j,float(iou))
            unused.remove(j)
    return gt,paired,unused


def angle_error(prediction, axis):
    true = math.degrees(math.atan2(axis[1],axis[0]))
    return abs((prediction-true+90)%180-90)


def metrics_for(dets, labels, mask, target):
    gt, paired, unused = assign(dets,labels,mask)
    records = {}
    for name,part in gt.items():
        rec = dict(kind=part["kind"],asset=part["asset"],target=name==target,matched=name in paired,
                   pixels=int(np.count_nonzero(mask==part["id"])),gt_elevation_deg=part["elevation_deg"])
        records[name] = rec
        if name not in paired:
            continue
        index,iou = paired[name]
        det = dets[index]
        rec["iou"] = iou
        if det.get("xy") is not None:
            rec["xy_error_mm"] = float(np.linalg.norm(np.asarray(det["xy"])-part["xyz"][:2])*1000)
        if det.get("size_mm") is not None:
            rec["size_error_mm"] = abs(det["size_mm"]-part["size_mm"])
        if det.get("elevation_deg") is not None:
            rec["elevation_error_deg"] = abs(det["elevation_deg"]-part["elevation_deg"])
        if det.get("yaw_deg") is not None and part["elevation_deg"]<70:
            rec["yaw_error_deg"] = angle_error(det["yaw_deg"],part["axis"])
    return dict(instances=records, false=[dets[index]["kind"] for index in sorted(unused)])


def summary(rows):
    values = defaultdict(list)
    instances = [row for r in rows for row in r["instances"].values()]
    targets = [row for row in instances if row["target"]]
    keys = ("size_error_mm","elevation_error_deg","yaw_error_deg","xy_error_mm","iou")
    for row in instances:
        for key in keys:
            if key in row:
                values[key].append(row[key])
    return dict(frames=len(rows),visible=len(instances),matched=sum(r["matched"] for r in instances),
        target_visible=len(targets),target_matched=sum(r["matched"] for r in targets),
        target_matched_45mm=sum(r.get("xy_error_mm",1e6)<=USABLE_XY_M*1000 for r in targets),
        false=sum(len(r["false"]) for r in rows),
        false_per_frame=sum(len(r["false"]) for r in rows)/len(rows) if rows else None,
        metrics={k:dict(mean=float(np.mean(v)),median=float(np.median(v)),n=len(v)) for k,v in values.items()},
        families={family:dict(visible=sum(r["kind"]==family for r in instances),
            matched=sum(r["kind"]==family and r["matched"] for r in instances),
            target_visible=sum(r["kind"]==family for r in targets),
            target_matched=sum(r["kind"]==family and r["matched"] for r in targets),
            false=sum(r["false"].count(family) for r in rows),
            errors={k:dict(mean=float(np.mean(v)),n=len(v)) for k in keys
                    if (v:=[r[k] for r in instances if r["kind"]==family and k in r])})
            for family in FAMILIES})


def use_geometry(root, rows, observations, truth, predictions):
    from kinematics import TABLE_Z,on_plane

    samples = []
    for obs in observations:
        identifier = (obs["parent"],obs["pose"])
        labels = truth[identifier]
        card = rows[obs["parent"]]
        target = f"p{card['target_index']}"
        start = perf_counter()
        frozen, camera = adaptive(root,obs)
        native = baseline_record(frozen,camera,wire(root,obs))
        inventory_ms = (perf_counter()-start)*1000
        learned = predictions[identifier]["predictions"]
        for d in learned["right"]:
            center = np.asarray(d["pixels"]).mean(0)
            d["xy"] = on_plane(center,camera,TABLE_Z+d["height_m"])[0,:2].tolist()
        for view in CAMERAS:
            with Image.open(root/labels["masks"][view]) as image:
                mask = np.asarray(image)
            metrics = metrics_for(learned[view],labels["parts"],mask,target)
            metrics.update(parent=obs["parent"],pose=obs["pose"],view=view,finish=card["finish"],
                           room=card["room"],method="learned")
            samples.append(metrics)
            if view=="right":
                metrics = metrics_for(native,labels["parts"],mask,target)
                metrics.update(parent=obs["parent"],pose=obs["pose"],view=view,finish=card["finish"],
                               room=card["room"],method="adaptive",inventory_ms=inventory_ms)
                samples.append(metrics)
    return samples


def report(samples):
    result = {}
    for method in ("adaptive","learned"):
        rows = [r for r in samples if r["method"]==method]
        home = [r for r in rows if r["pose"]=="home"]
        right = [r for r in home if r["view"]=="right"]
        result[method] = dict(home_right=summary(right),
           home_right_neutral=summary([r for r in right if r["finish"]=="neutral"]),
           home_right_new_finish=summary([r for r in right if r["finish"]!="neutral"]),
           home_view={v:summary([r for r in home if r["view"]==v]) for v in sorted({r["view"] for r in home})},
           parked_view={v:summary([r for r in rows if r["view"]==v and r["pose"]=="parked"])
                        for v in sorted({r["view"] for r in rows})})
    adaptive,learned = (result[arm]["home_right"] for arm in ("adaptive","learned"))
    grey = [result[arm]["home_right_neutral"] for arm in ("adaptive","learned")]
    gap = (learned["target_matched"]-adaptive["target_matched"])/adaptive["target_visible"]
    neutral_gap = grey[1]["target_matched"]-grey[0]["target_matched"]
    fp_gap = learned["false_per_frame"]-adaptive["false_per_frame"]
    result["motor_screen_gate"] = dict(passed=gap>=.05 and neutral_gap>=0 and fp_gap<=.20,
                                      recall_delta=gap,grey_target_delta=neutral_gap,false_per_frame_delta=fp_gap)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("final",type=Path)
    parser.add_argument("predictions",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--partition",choices=("final","confirm"),default="final")
    parser.add_argument("--filter",type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    manifest = read(args.final/"manifest.json")
    if manifest["pack"]!=PACK_SHA or manifest["split"]!=args.partition:
        raise ValueError("Holdout mismatch")
    parents = {r["seed"]:r for r in manifest["parents"]}
    truth = {(r["parent"],r["pose"]):r for r in read(args.final/"truth.json")}
    obs = read(args.final/"observations.json")
    predictions = parse_predictions(args.predictions,obs)
    calibration = read(args.filter) if args.filter else None
    if calibration:
        from .calibrate import qualifies

        if calibration["split"]!="dev" or args.partition!="confirm":
            raise ValueError("Post-filter results must use an independent confirmation panel")
        for row in predictions.values():
            row["predictions"] = {v:[d for d in ds if qualifies(d,calibration["rules"])]
                                  for v,ds in row["predictions"].items()}
    samples = use_geometry(args.final,parents,obs,truth,predictions)
    result = dict(adaptive=ADAPTIVE_SHA,manifest=sha256((args.final/"manifest.json").read_bytes()).hexdigest(),
                  accepted_min_iou=MATCH_IOU,minimum_gt_pixels=MIN_VISIBLE,calibration=calibration,
                  metrics=report(samples),sample_results=samples)
    with args.output.open("x") as out:
        json.dump(result,out,indent=2,allow_nan=False)
        out.write("\n")


if __name__=="__main__":
    main()
