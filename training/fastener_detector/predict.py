"""Blind checkpoint reload and RGB-only final predictions on the target hardware."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter

import cv2
import numpy as np
import torch

from .model import Detector
from .panel import CAMERAS, PACK_SHA


def read_images(root, paths):
    return {view: cv2.cvtColor(cv2.imread(str(root/paths[view])),cv2.COLOR_BGR2RGB) for view in CAMERAS}


def serial(detection):
    return {**vars(detection),"pixels":detection.pixels.tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset",type=Path)
    parser.add_argument("weights",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    before = perf_counter()
    detector = Detector(args.weights)
    torch.cuda.synchronize()
    load = (perf_counter()-before)*1000
    manifest = json.loads((args.dataset/"manifest.json").read_text())
    if manifest["split"]!="final" or manifest["pack"]!=PACK_SHA:
        raise ValueError("Unrecognised final split")
    rows = json.loads((args.dataset/"observations.json").read_text())
    all_results = []
    for obs in rows:
        before = perf_counter()
        images = read_images(args.dataset,obs["images"])
        predictions = detector.detect(images)
        torch.cuda.synchronize()
        elapsed = (perf_counter()-before)*1000
        all_results.append(dict(parent=obs["parent"],pose=obs["pose"],elapsed_ms=elapsed,
                         predictions={v:[serial(p) for p in found] for v,found in predictions.items()}))
    warm = [r["elapsed_ms"] for r in all_results[1:]]
    before = perf_counter()
    reloaded = detector.detect(read_images(args.dataset,rows[0]["images"]))
    torch.cuda.synchronize()
    assert {v:[serial(p) for p in found] for v,found in reloaded.items()} == all_results[0]["predictions"]
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"predictions.json").write_text(json.dumps(all_results,separators=(",",":"))+"\n")
    result = dict(checkpoint=sha256(args.weights.read_bytes()).hexdigest(),
        final_manifest_sha256=sha256((args.dataset/"manifest.json").read_bytes()).hexdigest(),
        gpu=torch.cuda.get_device_name(),torch=torch.__version__,load_ms=load,
        cold_three_view_ms=all_results[0]["elapsed_ms"],warm_three_view_p50_ms=float(np.percentile(warm,50)),
        warm_three_view_p95_ms=float(np.percentile(warm,95)),
        repeat_three_view_ms=(perf_counter()-before)*1000,repeat_identical=True,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),host_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (args.output/"runtime.json").write_text(json.dumps(result,indent=2)+"\n")
    print("RESULT",json.dumps(result),flush=True)


if __name__=="__main__":
    main()
