"""Evaluator-only comparator. This directory is excluded from the participant export."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from data_pipeline.sim import engine
from evaluation.challengers.fixture.benchmark import trial
from evaluation.challengers.fixture.export import export
from evaluation.challengers.hybrid.export import DEFAULT_RELEASE


def run(camera_path, output):
    camera = json.loads(camera_path.read_text())
    eng = engine.load()
    with TemporaryDirectory(prefix="bolt-reference-") as directory:
        code = export(Path(directory) / "source")
        sys.path.insert(0, str(code))
        os.environ["RC_WEIGHTS_DIR"] = str(DEFAULT_RELEASE / "weights")
        from fixture.bolt import BoltSkill
        from fixture.policy import FixturePolicy
        from kinematics import TABLE_Z
        env = eng.TabletopEnv(camera["task"])

        def reference_part(_skill, _obs):
            points = env.bolt_points("small_bolt")
            axis = points["axis"]
            return {"xy": points["centre"][:2],
                    "yaw": float(np.arctan2(-axis[1], -axis[0])),
                    "pose": "leaning" if axis[2] < -.4 else "lying"}

        def reference_bore(_skill, _obs):
            seat = env.seats["bore_m16"]
            return {"hole_xy": np.asarray(seat.xy), "top_z": TABLE_Z + seat.top_z}

        report = {"scope": "Evaluator-only ground-truth part and seat localization; identical control code",
                  "variant": "reference_localization", "task": camera["task"], "engine": engine.provenance(eng),
                  "max_steps": camera["max_steps"], "episodes": []}
        policy = FixturePolicy("smaller_bolt_to_hole")
        policy.load()
        try:
            with patch.object(BoltSkill, "observe_part", reference_part), patch.object(BoltSkill, "observe_seat", reference_bore):
                for baseline in camera["episodes"]:
                    row = trial(eng, env, policy, baseline["seed"], camera["max_steps"])
                    if row["initial_state_hash"] != baseline["initial_state_hash"]:
                        raise ValueError(f"Unmatched starting physics for seed {row['seed']}")
                    del row["stages"]
                    report["episodes"].append(row)
                    output.write_text(json.dumps(report, indent=2) + "\n")
                    print(row["seed"], row["score"], row["first_met_at_chunk_end"], flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camera", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    run(args.camera, args.output)
