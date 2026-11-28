"""Evaluator-only coverage and first-missed-stage report; no policy imports."""
import argparse
from hashlib import sha256
import json
from math import dist
from pathlib import Path

import mujoco
import numpy as np
from rc_engine.tasks.tabletop import TabletopEnv


def compare(root, original, teacher, outfile):
    baseline = json.loads(teacher.read_text())["teacher"]
    env = TabletopEnv("bolt_to_tray")
    grasp = []
    try:
        for part in ("original300", "new20", "reviewed"):
            with np.load(original / (part + ".npz"), allow_pickle=False) as d:
                state, actions, frames, groups, texts = (d[k] for k in ("state", "action", "frame", "scene_group", "instruction"))
            for group in np.unique(groups):
                ix = np.flatnonzero(groups == group)
                if "washer" not in texts[ix[0]].lower():
                    continue
                closed = ix[actions[ix, 0, 6] <= .1]
                if len(closed):
                    idx = closed[frames[closed].argmin()]
                    env.data.qpos[:6] = state[idx, :6]
                    mujoco.mj_forward(env.model, env.data)
                    grasp.append(env.data.site_xpos[env.tip, :2].copy())
    finally:
        env.close()
    target = np.array(baseline["rows"][0]["part"][:2])
    distances = np.linalg.norm(np.asarray(grasp) - target, axis=1)
    out = dict(pack="b19c5a62c68c830ffa174b880e1d592a42abd9bc", input_code="584f39fa0507e0676a8cf2ee47b66126cbf7304d",
               teacher={k:baseline[k] for k in ("initial", "first_part_contact", "max_lift_mm", "success", "score", "steps", "stop")},
               training_contact_proxy=dict(method="TCP position reconstructed from demonstrated measured joints at the first near-closed command for washer-worded episodes; not a measured part center.",
                                           n=len(grasp),nearest_mm=float(distances.min() * 1000),
                                           count_within_20mm=int((distances < .02).sum()), median_mm=float(np.median(distances) * 1000)),
               models=[])
    for folder in sorted(root.glob("v*-washer")):
        trial = json.loads((folder / "summary.json").read_text())
        trace = json.loads((folder / "trace.json").read_text())["trace"]
        assert trial["initial_hash"] == baseline["initial"]
        errors = [dist(x["ee_xyz"][:2], x["target_xyz"][:2]) for x in trace]
        at_contact = trace[min(len(trace), baseline["first_part_contact"]) - 1]
        data = {k:trial[k] for k in ("checkpoint_sha256", "initial_hash", "initial_observation_sha256", "terminal_hash", "steps", "act_s", "result", "score", "stop", "safety_peaks", "limits", "first_requested_contact", "max_target_lift_mm", "goals", "violations", "end_reason")}
        data.update(variant=folder.name, min_tcp_target_xy_mm=min(errors) * 1e3,
                    min_tcp_target_xy_step=trace[int(np.argmin(errors))]["step"],
                    error_xy_mm_at_teacher_contact=dist(at_contact["ee_xyz"][:2], at_contact["target_xyz"][:2]) * 1e3,
                    teacher_contact_sample_step=at_contact["step"],
                    movie_sha256=sha256((folder / "six-views.gif").read_bytes()).hexdigest())
        out["models"].append(data)
    outfile.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["training_contact_proxy"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "data", "teacher", "output"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    compare(a.root, a.data, a.teacher, a.output)
