"""Post-freeze controls: remove conditioned head slopes, and test the JPEG policy entry."""

import argparse
import base64
import json
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from .entry import WaypointPolicy
from .evaluate import fingerprint, rollout, scene
from .fit import make_example, sha
from .panel import CONFIRMATION, HORIZON


def mean_model(data, trained, dest):
    fit = json.loads((trained / "fit.json").read_text())
    wanted = {r["parent"] for r in fit["parents"]}
    labels = []
    for name, digest in fit["manifests"].items():
        root = data / name
        if sha(root / "manifest.json") != digest:
            raise ValueError("Wrong source manifest")
        doc = json.loads((root / "manifest.json").read_text())
        src = doc["source"]
        eps = src.get("episodes") or {e["parent"]: e for pair in src["attempts"] for e in pair}
        for r in doc["windows"]:
            if r["parent"] not in wanted or r["frame"] != 0:
                continue
            e = eps[r["parent"]]
            path = (root / e["trajectory"] if "trajectory" in e else
                    root.parent / "final-episodes-v1" / r["parent"] / "trajectory.npz")
            labels.append(make_example(root, r, e, path)[2])
    if len(labels) != len(wanted):
        raise ValueError("Missing training parent")
    with np.load(trained / "model.npz") as ckpt:
        coef = np.zeros_like(ckpt["coef"])
        coef[:, 0] = np.mean(labels, axis=0)
        np.savez(dest, coef=coef, vocabulary=ckpt["vocabulary"], dwell=ckpt["dwell"])


def jpeg(view):
    bgr = cv2.cvtColor(view, cv2.COLOR_RGB2BGR)
    ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return base64.b64encode(data).decode("ascii")


def jpeg_rollout(trial, engine, weights):
    with scene(trial, engine) as w, patch.dict(os.environ, RC_WEIGHTS_DIR=str(weights)):
        p = WaypointPolicy()
        p.load()
        obs = w.observe()
        reset = fingerprint(obs)
        goals = {v: jpeg(im) for v, im in obs["goal"].items()}
        score, elapsed, calls = w.score(), 0., 0
        while not score["done"] and w.steps < HORIZON:
            step = w.steps
            if step:
                obs = w.observe()
            wire = dict(schema_version=3, task_id="anonymous", episode_id="native", step=step,
                        instruction=obs["instruction"], proprio=obs["proprio"], goal=goals,
                        images={v: jpeg(im) for v, im in obs["images"].items()})
            start = time.perf_counter()
            action = p.act(wire)
            elapsed += time.perf_counter()-start
            calls += 1
            if not step and action != p.act(wire):
                raise ValueError("Repeat request changed the initial action")
            for sub in action["actions"]:
                score = w.step([*sub["values"], sub["gripper"]])
                if score["done"] or w.steps >= HORIZON:
                    break
        return dict(case=trial.name, score=score, initial_observation_sha256=reset,
                    calls=calls, policy_s=elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "engine", "trained", "benchmark", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    start = time.perf_counter()
    bench = json.loads(args.benchmark.read_text())
    if sha(args.trained / "model.npz") != bench["model_sha256"]:
        raise ValueError("Different policy weights")
    resets = {r["case"]: r["initial_observation_sha256"] for r in bench["rows"]}
    results = []
    with tempfile.TemporaryDirectory() as folder:
        mean_weights = Path(folder) / "model.npz"
        mean_model(args.data, args.trained, mean_weights)
        for trial in CONFIRMATION:
            a, _ = rollout(trial, "learned", None, args.engine, mean_weights)
            b = jpeg_rollout(trial, args.engine, args.trained)
            if not resets[trial.name] == a["initial_observation_sha256"] == b["initial_observation_sha256"]:
                raise ValueError("Diagnostics used a different reset")
            results.append(dict(case=trial.name, mean_waypoints=a["score"], jpeg_policy=b))
            print(trial.name, a["score"]["success"], b["score"]["success"], flush=True)
    args.out.write_text(json.dumps(dict(source_sha256=sha(Path(__file__)), benchmark_sha256=sha(args.benchmark),
            elapsed_s=time.perf_counter()-start, rows=results), indent=2) + "\n")


if __name__ == "__main__":
    main()
