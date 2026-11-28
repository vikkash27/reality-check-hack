"""Paired simulator harness for isolated active-vision participant exports."""
import argparse
import base64
from functools import lru_cache
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import platform
import sys

import cv2
import mujoco
import numpy as np

from evaluation.challengers.day2_camera_binding import benchmark
from evaluation.challengers.day2_camera_binding.benchmark import ENGINE, PACK, WEIGHTS, digest, simulate, tree
from .panel import bank
from . import safety_audit
from .safety_audit import SafetyAudit


@lru_cache(maxsize=1)
def unavailable_image():
    ok, jpeg = cv2.imencode(".jpg", np.zeros((360, 640, 3), dtype=np.uint8))
    if not ok:
        raise RuntimeError("Could not create the camera failure control")
    return base64.b64encode(jpeg).decode()


class Trace:
    def __init__(self, policy, unavailable):
        self.policy = policy
        self.unavailable = unavailable
        self.look = {}
        self.pose = None
        self.wire_reset = None

    def act(self, packet):
        if self.unavailable and packet["step"] == 0:
            packet = dict(packet, images=dict(packet["images"], right=unavailable_image()))
        if not packet["step"]:
            self.wire_reset = digest(packet["images"])
        action = self.policy.act(packet)
        diagnostics = self.policy.diagnostics()
        self.look = diagnostics.get("active_look", {})
        if self.pose is None and diagnostics.get("placements"):
            self.pose = diagnostics["placements"][0]
        return action

    def diagnostics(self):
        return self.policy.diagnostics()


def run(source, output, split, record, seed):
    engine = Path(os.environ["RC_ENGINE_DIR"])
    weights = Path(os.environ["RC_WEIGHTS_DIR"])
    if (engine.parent / "PUBLISHED_FROM").read_text().strip() != PACK or tree(engine) != ENGINE:
        raise ValueError("Expected the frozen participant engine")
    if tree(weights) != WEIGHTS or os.environ.get("RC_SAFETY_STOP") != "enforce":
        raise ValueError("Expected the frozen calibration and enforced protective stops")
    source = source.resolve()
    sys.path.insert(0, str(source))
    module, name = json.loads((source / "manifest.json").read_text())["entry_point"].split(":")
    constructor = getattr(importlib.import_module(module), name)
    cv2.setNumThreads(1)
    output.mkdir(parents=True)
    rows = [r for r in bank(split) if seed in (None, r[0])]
    if not rows:
        raise ValueError("No matching cases")
    report = dict(arm=source.name, source_digest=tree(source), engine=ENGINE, weights=WEIGHTS,
                  pack=PACK, split=split, runtime=platform.platform(), opencv=cv2.__version__,
                  mujoco=mujoco.__version__, evaluator_sha256={
                      Path(file).name: sha256(Path(file).read_bytes()).hexdigest()
                      for file in (__file__, benchmark.__file__, safety_audit.__file__)
                  }, cases=[])
    for row in rows:
        identifier, _, case, task, *_ = row
        policy = constructor()
        policy.load()
        trace = Trace(policy, case == "right-unavailable")
        audit = SafetyAudit()
        if record:
            with (output / f"episode-{identifier}-{case}.jsonl").open("x") as journal:
                result = simulate(trace, row, journal, audit=audit)
        else:
            result = simulate(trace, row, None, audit=audit)
        spawn = {}
        if isinstance(task, dict):
            spawn = {p["id"]: (p["part"], p["spawn"]["pose"]) for p in task["parts"]}
        result.update(spawn=spawn, pose_proposal=trace.pose, active_look=trace.look,
                      current_input_sha256=trace.wire_reset)
        report["cases"].append(result)
        temporary = output / "report.tmp"
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(output / "report.json")
        active = {key: detail.get("decision") for key, detail in trace.look.items()}
        print(identifier, case, result["success"], round(result["score"], 2),
              result["reason"], active, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("development", "confirmation", "regression"), required=True)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--seed", type=int)
    run(**vars(parser.parse_args()))
