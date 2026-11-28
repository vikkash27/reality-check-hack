"""Fit the native single-Euler readout on train-parent activations; gate on frozen independent panels."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

from training.flux_pilot_step import CAMERAS, PROJECTION
from training.playground_fit import SEED, load_policy, make_batch, predict, read_manifest, save_json
from training.playground_fit_calibration_data import FRESH, PROSPECTIVE_NUT
from training.playground_fit_data import HORIZON, sha256

LAMBDAS = (0.0001, 0.003, 0.1, 1.0, 10.0)


def movement_mask(action, observed_grip):
    import numpy as np

    return (np.abs(action[:, :6]).max(axis=1) > 0.002) | (np.abs(action[:, 6] - observed_grip) > 0.10)


def _hold(data):
    import numpy as np

    result = np.zeros_like(data["action"])
    result[:, 6] = data["state"][6]
    return result


def phase_metrics(windows, arrays, predictions):
    """Pool equal weight per parent within each phase; average the two phases equally."""
    import numpy as np

    rows = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for w, pred in zip(windows, predictions, strict=True):
        data = arrays[w["file"]]
        target = data["action"]
        mask = movement_mask(target, data["state"][6])
        if pred.shape != (HORIZON, 7) or not np.isfinite(pred).all():
            raise ValueError("Invalid prediction")
        for phase, keep in (
            ("dynamic", mask),
            ("stationary", ~mask),
            ("all_steps", np.ones(HORIZON, dtype=bool)),
        ):
            if not keep.any():
                continue
            a = np.abs(target[keep] - pred[keep])
            val = np.stack(
                (
                    a[:, :6].mean(axis=1),
                    a[:, 6],
                    (np.abs(pred[keep, :6]) > 0.05).mean(axis=1),
                    ((pred[keep, 6] < 0) | (pred[keep, 6] > 1)).astype(float),
                ),
                axis=1,
            )
            for group in ("all", w["task"]):
                rows[group][phase][w["parent"]].append(val)
    result = {}
    metrics = ("joint_mae_rad", "gripper_mae", "joint_over_limit_fraction", "grip_out_of_range_fraction")
    for g, phases in rows.items():
        result[g] = {}
        for phase, parents in phases.items():
            by_parent = [np.concatenate(parts) for parts in parents.values()]
            means = np.mean([p.mean(axis=0) for p in by_parent], axis=0)
            result[g][phase] = dict(
                zip(metrics, means.tolist()), parents=len(parents), action_rows=sum(len(p) for p in by_parent)
            )
        if all(phase in phases for phase in ("dynamic", "stationary")):
            result[g]["balanced"] = {
                m: (result[g]["dynamic"][m] + result[g]["stationary"][m]) / 2 for m in metrics
            }
    return result


def training_weights(windows, arrays):
    """Balance parents, then dynamic/stationary tokens within each eligible parent."""
    import numpy as np

    counts = Counter()
    masks = []
    for w in windows:
        data = arrays[w["file"]]
        mask = movement_mask(data["action"], data["state"][6])
        masks.append(mask)
        for dynamic in (False, True):
            counts[(w["parent"], dynamic)] += int((mask == dynamic).sum())
    result = []
    for w, mask in zip(windows, masks, strict=True):
        parent = w["parent"]
        n_phases = sum(counts[parent, dynamic] > 0 for dynamic in (False, True))
        result.append([1 / (n_phases * counts[parent, bool(dynamic)]) for dynamic in mask])
    return np.asarray(result, dtype=np.float64)


def partition(windows):
    """Assign each training parent to exactly one internal fold, stratifying by source/task."""
    groups = defaultdict(set)
    for w in windows:
        groups[(w["source"], w["task"])].add(w["parent"])
    folds = {}
    for group, parents in sorted(groups.items()):
        ordered = sorted(parents, key=lambda p: hashlib.sha256(("calibration-cv:" + p).encode()).digest())
        for i, parent in enumerate(ordered):
            folds[parent] = i % 3
    return [folds[w["parent"]] for w in windows]


def fit_matrices(x, y, weights, penalties):
    import torch

    x = x.reshape(-1, x.shape[-1]).double()
    y = y.reshape(-1, 7).double()
    scale = weights.reshape(-1, 1).double().sqrt()
    x = x * scale
    y = y * scale
    gram = x.T @ x
    xy = x.T @ y
    penalty_scale = gram.diagonal().mean()
    # All candidate penalties share the same frozen activations and eigensystem.
    values, vectors = torch.linalg.eigh(gram)
    coords = vectors.T @ xy
    return [
        (vectors @ (coords / (values[:, None].clamp_min(0) + p * penalty_scale))).float() for p in penalties
    ]


def sensitivity(policy, windows, arrays, predictions):
    """Same-slot spread, then an RGB-only exchange between independent parents of the same task."""
    import numpy as np

    groups = defaultdict(list)
    for i, w in enumerate(windows):
        groups[(w["panel"], w["source"], w["task"])].append(i)
    result = {}
    for key, indices in sorted(groups.items()):
        values = np.stack([predictions[i] for i in indices])
        residual = values - values.mean(axis=0)
        group = {
            "windows": len(indices),
            "same_slot_joint_rms_rad": float(np.sqrt(np.mean(residual[:, :, :6] ** 2))),
            "same_slot_grip_std_mean": float(values[:, :, 6].std(axis=0).mean()),
            "rgb_swaps": [],
        }
        ordered = sorted(indices, key=lambda i: windows[i]["file"])
        for i in ordered:
            donor = next((k for k in ordered if windows[k]["parent"] != windows[i]["parent"]), None)
            if donor is None:
                break
            batch = make_batch(windows[i], arrays)
            donor_batch = make_batch(windows[donor], arrays)
            for camera in CAMERAS:
                batch[camera] = donor_batch[camera]
            gap = np.abs(predict(policy, batch) - predictions[i])
            group["rgb_swaps"].append(
                {
                    "observation": windows[i]["file"],
                    "donor": windows[donor]["file"],
                    "joint_mae_change_rad": float(gap[:, :6].mean()),
                    "grip_mae_change": float(gap[:, 6].mean()),
                }
            )
            if len(group["rgb_swaps"]) == 3:
                break
        result["/".join(key)] = group
    return result


def run(weights, v1, inputs, output):
    import numpy as np
    import torch
    from safetensors.torch import save_file

    started = time.monotonic()
    windows, provenance, arrays = read_manifest([inputs])
    train = [w for w in windows if w["panel"] == "train"]
    tests = [w for w in windows if w["panel"] != "train"]
    fresh_ids = {w["episode"] for w in tests if w["panel"] == "fresh_real"}
    prospective_ids = {w["seed"] for w in tests if w["panel"] == "prospective_nut"}
    if fresh_ids != FRESH or prospective_ids != PROSPECTIVE_NUT - {12050}:
        raise ValueError("Frozen prospective parents missing or substituted")
    if {w["parent"] for w in train} & {w["parent"] for w in tests}:
        raise ValueError("Leaked evaluation parent")
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "sources.json", {"provenance": provenance, "windows": windows})
    model = load_policy(weights, v1)
    config = model.config
    if (
        config.sampler,
        config.num_inference_steps,
        config.guidance_scale,
        config.action_parameterization,
    ) != ("euler", 1, 1.0, "absolute") or config.guidance_scale_action not in (None, 1.0):
        raise ValueError("Exact residual fit requires one unguided Euler step in native command space")
    head = model.get_submodule(PROJECTION.removesuffix(".weight"))
    original_weight = head.weight.detach().clone()
    captured = []

    def capture(module, args):
        if args[0].shape != (1, HORIZON, module.in_features):
            raise ValueError("Unexpected native readout feature shape")
        captured.append(args[0].detach()[0])

    handle = head.register_forward_pre_hook(capture)
    try:
        prior = np.stack([predict(model, make_batch(w, arrays)) for w in train])
    finally:
        handle.remove()
    if len(captured) != len(train):
        raise ValueError("Expect one native readout per window")
    x = torch.stack(captured).float()
    captured.clear()
    span = np.subtract(config.action_normalization["q99"], config.action_normalization["q01"])
    span = np.where(span > 1e-6, span, 1.0)
    # Euler integrates v from t=1 to t=0, so d(actions)/d(head) is negative.
    multiplier = span / (2 * config.action_scale)
    labels = np.stack([arrays[w["file"]]["action"] for w in train])
    y = torch.as_tensor((prior - labels) / multiplier, device=model.device, dtype=torch.float32)
    weight = torch.as_tensor(training_weights(train, arrays), device=model.device)
    fold = np.asarray(partition(train))
    if set(fold) != {0, 1, 2}:
        raise ValueError("Expected three internal training folds")
    print(
        json.dumps({"training_window_features": list(x.shape), "elapsed": time.monotonic() - started}),
        flush=True,
    )
    cv = {p: np.empty_like(prior) for p in LAMBDAS}
    for f in range(3):
        itrain, itest = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        solutions = fit_matrices(x[itrain], y[itrain], weight[itrain], LAMBDAS)
        for p, delta in zip(LAMBDAS, solutions, strict=True):
            correction = (x[itest] @ delta).cpu().numpy() * multiplier
            cv[p][itest] = prior[itest] - correction
    ref = phase_metrics(train, arrays, [_hold(arrays[w["file"]]) for w in train])["all"]["balanced"]
    cv_scores = {}
    for p, predicted in cv.items():
        m = phase_metrics(train, arrays, predicted)["all"]["balanced"]
        cv_scores[p] = {
            "joint_mae_rad": m["joint_mae_rad"],
            "gripper_mae": m["gripper_mae"],
            "selection_loss": m["joint_mae_rad"] / max(ref["joint_mae_rad"], 1e-8)
            + m["gripper_mae"] / max(ref["gripper_mae"], 1e-8),
        }
    chosen = min(LAMBDAS, key=lambda p: cv_scores[p]["selection_loss"])
    (delta,) = fit_matrices(x, y, weight, [chosen])
    new_weight = (original_weight.float() + delta.T).to(head.weight.dtype)
    print(json.dumps({"chosen_penalty": chosen, "cv_scores": cv_scores}), flush=True)
    prior_tests = [predict(model, make_batch(w, arrays)) for w in tests]
    v1_sensitivity = sensitivity(model, tests, arrays, prior_tests)
    with torch.no_grad():
        head.weight.copy_(new_weight)
    actual_tests = [predict(model, make_batch(w, arrays)) for w in tests]
    after_sensitivity = sensitivity(model, tests, arrays, actual_tests)
    panel_metrics = {}
    gate = True
    for panel in sorted({w["panel"] for w in tests}):
        idx = [i for i, w in enumerate(tests) if w["panel"] == panel]
        group = [tests[i] for i in idx]
        metric = {
            name: phase_metrics(group, arrays, pred)
            for name, pred in (
                ("v1", [prior_tests[i] for i in idx]),
                ("candidate", [actual_tests[i] for i in idx]),
                ("hold", [_hold(arrays[w["file"]]) for w in group]),
            )
        }
        passed = all(
            metric["candidate"]["all"]["balanced"][m] < metric[control]["all"]["balanced"][m]
            for m in ("joint_mae_rad", "gripper_mae")
            for control in ("hold", "v1")
        )
        panel_metrics[panel] = {"passed_gate": passed, "metrics": metric}
        gate &= passed
    recipe = json.loads((v1 / "recipe.json").read_text())
    # Keep a rejected candidate ephemeral. Always verify the reported measurements against a fresh model.
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp)
        save_file({PROJECTION: new_weight.cpu().contiguous()}, str(checkpoint / "projection.safetensors"))
        recipe["projection_sha256"] = sha256(checkpoint / "projection.safetensors")
        save_json(checkpoint / "recipe.json", recipe)
        del model, head, original_weight, x, delta, new_weight, y, solutions
        gc.collect()
        torch.cuda.empty_cache()
        restored = load_policy(weights, checkpoint)
        check = predict(restored, make_batch(tests[0], arrays))
        if not np.array_equal(check, actual_tests[0]):
            raise ValueError("Reloaded native candidate does not reproduce held-out actions")
        if gate:
            import shutil

            for name in ("projection.safetensors", "recipe.json"):
                shutil.copy2(checkpoint / name, output / name)
    result = {
        "source_sha256": sha256(inputs / "manifest.json"),
        "source_index_sha256": sha256(output / "sources.json"),
        "v1_sha256": sha256(v1 / "projection.safetensors"),
        "candidate_sha256": recipe["projection_sha256"],
        "seed": SEED,
        "selected_penalty": chosen,
        "cv_scores": cv_scores,
        "panels": panel_metrics,
        "published_for_closed_loop": bool(gate),
        "cold_reload_max_abs": 0.0,
        "sensitivity": {"v1": v1_sensitivity, "candidate": after_sensitivity},
        "declined_prospective_seeds": [12050],
        "gpu": torch.cuda.get_device_name(),
        "train_folds": dict(zip([w["parent"] for w in train], fold.tolist())),
        "counts": dict(Counter(w["panel"] + "/" + w["task"] for w in windows)),
        "elapsed_s": time.monotonic() - started,
    }
    save_json(output / "report.json", result)
    print(
        json.dumps(
            {"published": bool(gate), "panel_gates": {k: v["passed_gate"] for k, v in panel_metrics.items()}}
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights-dir", "v1", "input", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    run(args.weights_dir, args.v1, args.input, args.output)
