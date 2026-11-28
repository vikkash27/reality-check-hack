"""Choose a conservative post-filter solely on the development right camera."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from .model import Detector
from .panel import FAMILIES, PACK_SHA
from .predict import serial
from .score import assign

CONFIDENCES = (.55,.60,.65,.70,.75,.80,.85,.90,.93,.96,.99,1.)
AREAS = (16,24,32,40,52,64,84,110)
FALSE_BUDGET_PER_FRAME = .16


def qualifies(proposal, rules):
    conf, size = rules[proposal["kind"]]
    return proposal["confidence"]>=conf and len(proposal["pixels"])>=size


def choose(rows):
    rules, report = {}, {}
    for family in FAMILIES:
        records = []
        for dets, labels, mask, target in rows:
            selected = [d for d in dets if d["kind"]==family]
            _, paired, unused = assign(selected,labels,mask)
            names = {j:name for name,(j,_) in paired.items()}
            for j,det in enumerate(selected):
                records.append((det, j not in unused, names.get(j)==target))
        candidates = []
        for confidence in CONFIDENCES:
            for pixels in AREAS:
                chosen = [(matched,target) for det,matched,target in records
                          if det["confidence"]>=confidence and len(det["pixels"])>=pixels]
                tp = sum(pair[0] for pair in chosen)
                targeted = sum(pair[1] for pair in chosen)
                fp = len(chosen)-tp
                if fp/len(rows)<=FALSE_BUDGET_PER_FRAME:
                    candidates.append((targeted,tp,-fp,-confidence,-pixels))
        targeted,tp,neg_fp,neg_conf,neg_pixels = max(candidates)
        rules[family] = [-neg_conf,-neg_pixels]
        report[family] = dict(target_matched=targeted,matched=tp,false=-neg_fp,
                              false_per_frame=-neg_fp/len(rows),total_initial=len(records))
    return rules,report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dev",type=Path)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    manifest = json.loads((args.dev/"manifest.json").read_text())
    if manifest["split"]!="dev" or manifest["pack"]!=PACK_SHA:
        raise ValueError("Calibration accepts only the frozen development split")
    truths = json.loads((args.dev/"truth.json").read_text())
    observations = json.loads((args.dev/"observations.json").read_text())
    parents = {r["seed"]:r for r in manifest["parents"]}
    model = Detector(args.checkpoint,"cpu")
    frames = []
    for obs, truth in zip(observations,truths,strict=True):
        if obs["pose"]!="home":
            continue
        if (obs["parent"],obs["pose"])!=(truth["parent"],truth["pose"]):
            raise ValueError("Label alignment changed")
        photo = cv2.cvtColor(cv2.imread(str(args.dev/obs["images"]["right"])),cv2.COLOR_BGR2RGB)
        predictions = [serial(p) for p in model.detect({"right":photo})["right"]]
        with Image.open(args.dev/truth["masks"]["right"]) as image:
            mask = np.array(image)
        frames.append((predictions,truth["parts"],mask,f'p{parents[obs["parent"]]["target_index"]}'))
    rules,report = choose(frames)
    info = dict(split="dev",frames=len(frames),rules=rules,report=report,
        max_false_per_family_per_frame=FALSE_BUDGET_PER_FRAME,
        checkpoint=sha256(args.checkpoint.read_bytes()).hexdigest(),
        manifest=sha256((args.dev/"manifest.json").read_bytes()).hexdigest())
    with args.output.open("x") as file:
        json.dump(info,file,indent=2)
        file.write("\n")
    print(json.dumps(info))


if __name__=="__main__":
    main()
