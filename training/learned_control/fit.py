"""Fit stage-specific ridge heads from accepted, replay-verified development parents."""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .panel import CONFIRMATION, PANEL
from .policy import PHASES, SIDES, VIEWS, arm, features, landmarks, tokens


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_split(row, reserved):
    if (row["split"] != "train" or row["catalog_split"] != "development"
            or row["scene_group"] in reserved or row["parent"] in reserved):
        raise ValueError(f"Non-training or reserved parent {row['parent']}")


def make_example(root, row, episode, journal):
    if (not episode["replayed"] or not all(episode["physical"][k] for k in
            ("accepted", "success", "released")) or episode["scene_group"] != row["scene_group"]
            or episode["split"] != "train" or episode["parent"] != row["parent"]):
        raise ValueError("Unverified teacher")
    if sha(journal) != episode["trajectory_sha256"] or sha(root / row["file"]) != row["sha256"]:
        raise ValueError("Training asset digest mismatch")
    with np.load(root / row["file"]) as data:
        q = data["state"][:6].astype(float)
        pos, rot, _ = arm(q)
        # The wrist geometry needs a rotation; recover its quaternion from known FK.
        angle, _ = cv2.Rodrigues(rot)
        angle = angle.ravel()
        theta = np.linalg.norm(angle)
        quat = np.r_[np.cos(theta/2), np.sinc(theta/(2*np.pi)) * angle/2]
        groups = [{v: data["images." + prefix + v][0].transpose(1, 2, 0) for v in VIEWS}
                  for prefix in ("", "goal_")]
        points = landmarks(*groups, {"ee_pos": pos, "ee_quat": quat}, row["instruction"])
    if points is None:
        return None
    with np.load(journal) as trace:
        # Offline labels are FK of the final commanded joint target in each teacher
        # phase, plus median commanded opening. No teacher object pose is needed.
        stage = np.array([p.split(".")[-1] for p in trace["phase"]])
        labels, durations = [], []
        for name in PHASES:
            idx = np.flatnonzero(stage == name)
            if not len(idx) or np.any(np.diff(idx) != 1):
                raise ValueError("Expected one contiguous relocation")
            pos = arm(trace["target"][idx[-1]+1])[0]
            labels.append(np.r_[pos, np.median(trace["action"][idx, 6])])
            durations.append(len(idx))
    return points, tokens(row["instruction"]), np.array(labels), durations


def robust_head(x, y):
    """Huber IRLS in metres downweights noisy projections of an occluded part."""
    penalty = np.diag([0.] + [0.025] * (x.shape[1] - 1))
    influence = np.ones(len(x))
    for _ in range(12):
        weighted = x.T * influence
        coef = np.linalg.solve(weighted @ x + penalty, weighted @ y)
        residual = np.linalg.norm((x @ coef - y)[:, :3], axis=1)
        influence = np.minimum(1., 0.006 / np.maximum(residual, 1e-9))
    return coef


def fit(base, out):
    start = time.perf_counter()
    reserved = {trial.parent for trial in (*PANEL, *CONFIRMATION)}
    manifests, examples, used, excluded = {}, [], [], {}
    for name in ("transfer-teacher/expanded-v1", "transfer-counterfactual/v1"):
        root = base / name
        doc = json.loads((root / "manifest.json").read_text())
        manifests[name] = sha(root / "manifest.json")
        src = doc["source"]
        eps = src.get("episodes") or {e["parent"]: e for pair in src["attempts"] for e in pair}
        for row in doc["windows"]:
            if row["frame"] != 0 or row["split"] != "train":
                continue
            verify_split(row, reserved)
            episode = eps[row["parent"]]
            if len(episode["physical"]["objects"]) != 1:
                excluded[row["parent"]] = "multi-relocation"
                continue
            if "trajectory" in episode:
                journal = root / episode["trajectory"]
            else:
                journal = root.parent / "final-episodes-v1" / row["parent"] / "trajectory.npz"
            item = make_example(root, row, episode, journal)
            if item is None:
                excluded[row["parent"]] = "no named-colour bearing pair"
                continue
            examples.append(item)
            used.append({"parent": row["parent"], "scene_group": row["scene_group"]})
    word_counts = Counter(w for _, words, _, _ in examples for w in words)
    vocabulary = sorted(w for w, count in word_counts.items() if count >= 3)
    coefficients = []
    for k, side in enumerate(SIDES):
        x = np.array([features(points[side], words, vocabulary) for points, words, _, _ in examples])
        y = np.array([labels[k] for _, _, labels, _ in examples])
        coefficients.append(robust_head(x, y))
    timings = np.median([durations for _, _, _, durations in examples], axis=0)
    # Translation duration adapts to measured arrival. Finger contact needs dwell.
    dwell = np.array([timings[k] if name in {"close", "release"} else 12
                      for k, name in enumerate(PHASES)])
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / "model.npz", coef=coefficients, vocabulary=vocabulary, dwell=dwell)
    report = dict(manifests=manifests, parents=used, excluded=excluded, reserved=sorted(reserved),
                  model_sha256=sha(out / "model.npz"), elapsed_s=time.perf_counter()-start)
    (out / "fit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(len(used), "training parents", len(excluded), "excluded", report["elapsed_s"], "seconds")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    fit(args.data, args.out)
