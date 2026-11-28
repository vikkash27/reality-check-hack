"""Post-selection diagnostics on v3 teacher-forced windows, without phase input."""

import io
import json
import sys
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .model import restore, sha
from .spec import EXECUTE, HORIZON, INDEX
from .visual_probe import probe

V3 = "328b1e53fc911c77afd38cdc4b3d067e8ea899b7f8ef49f7e287db4f2b49d4f3"


def inputs_and_labels(root, p):
    path = root / p["raw"]
    if sha(path) != p["raw_sha256"]:
        raise ValueError("Raw v3 digest mismatch")
    with (
        tarfile.open(path) as tar,
        np.load(
            io.BytesIO(tar.extractfile("trajectory.npz").read()), allow_pickle=False
        ) as z,
    ):
        keep = z["call_step"] + HORIZON <= len(z["action"])
        t = z["call_step"][keep]
        return (
            t,
            z["phase"][keep],
            z["state"][t],
            z["action"][t[:, None] + np.arange(HORIZON)],
        )


def metrics(pred, truth):
    delta = pred[:, :EXECUTE] - truth[:, :EXECUTE]
    return {
        "windows": len(delta),
        "joint_mae_rad": float(np.abs(delta[..., :6]).mean()),
        "gripper_mae": float(np.abs(delta[..., 6]).mean()),
        "four_step_cumulative_joint_mae_rad": float(
            np.abs(delta[..., :6].sum(1)).mean()
        ),
        "gripper_open_closed_agreement": float(
            ((pred[:, :EXECUTE, 6] <= 0.5) == (truth[:, :EXECUTE, 6] <= 0.5)).mean()
        ),
    }


def onset(frames, chunks):
    ticks = frames[:, None] + np.arange(EXECUTE)
    closed = chunks[:, :EXECUTE, 6] <= 0.5
    return int(ticks[closed].min()) if closed.any() else None


@torch.inference_mode()
def diagnose(cache, fit, output):
    base = Path("/volume/datasets/act-bolt-v1") / V3
    if sha(base / "manifest.json") != V3:
        raise ValueError("v3 manifest mismatch")
    manifest = json.loads((base / "manifest.json").read_bytes())
    frozen = json.loads(Path(__file__).with_name("parents.json").read_bytes())
    if manifest["source_index_sha256"] != INDEX or any(
        sorted(p["parent"] for p in manifest["parents"] if p["split"] == split)
        != parents
        for split, parents in frozen.items()
    ):
        raise ValueError("v3 parent identity mismatch")
    done = json.loads((fit / "done.json").read_bytes())
    winner = fit / f"step-{done['best']['step']:05d}"
    model, transform = restore(winner, "cpu")
    if sha(winner / "model.safetensors") != done["best"]["model_sha256"]:
        raise ValueError("Winner identity mismatch")
    train_counts, totals, states, labels = {}, Counter(), [], []
    dev = []
    for p in manifest["parents"]:
        frames, phase, state, target = inputs_and_labels(base, p)
        if p["split"] == "train":
            counts = Counter(phase.tolist())
            train_counts[p["parent"]] = counts
            totals.update(counts)
            states.append(state)
            labels.append(target)
        else:
            dev.append((p, frames, phase, state, target))
    train_state, train_action = map(np.concatenate, (states, labels))
    center = np.median(train_action.reshape(-1, 7), axis=0)
    scale = transform.state_std.numpy()
    actuals, phases, predictions, closure = [], [], {}, []
    for p, frames, phase, state, truth in dev:
        with np.load(
            cache / "validation" / f"{p['seed']}.npz", allow_pickle=False
        ) as z:
            np.testing.assert_array_equal(frames, z["frames"])
            np.testing.assert_array_equal(state, z["state"])
            np.testing.assert_array_equal(truth, z["action"])
            rgb = torch.from_numpy(z["images"])
        chunks = []
        for pix, prop in zip(
            rgb.split(8), torch.from_numpy(state).split(8), strict=True
        ):
            chunks.append(transform.predict(model, transform.batch(pix, prop)).numpy())
        predicted = np.concatenate(chunks)
        nearest = (
            np.square((state[:, None] - train_state[None]) / scale).mean(-1).argmin(-1)
        )
        controls = {
            "ACT": predicted,
            "state_1nn": train_action[nearest],
            "constant_train_median": np.broadcast_to(center, truth.shape),
        }
        for key, arr in controls.items():
            predictions.setdefault(key, []).append(arr)
        teacher_tick = onset(frames, truth)
        first = onset(frames, predicted)
        around = (
            np.abs(frames - teacher_tick) <= 12
            if teacher_tick is not None
            else np.zeros(len(frames), dtype=bool)
        )
        closure.append(
            {
                "parent": p["parent"],
                "teacher_first_closed_tick": teacher_tick,
                "ACT_first_closed_tick": first,
                "delta_ticks": first - teacher_tick
                if first is not None and teacher_tick is not None
                else None,
                "near_close": [
                    {
                        "frame": int(frames[i]),
                        "phase": str(phase[i]),
                        "true_grip": truth[i, :EXECUTE, 6].tolist(),
                        "predicted_grip": predicted[i, :EXECUTE, 6].tolist(),
                    }
                    for i in np.flatnonzero(around)
                ],
            }
        )
        actuals.append(truth)
        phases.append(phase)
    truth = np.concatenate(actuals)
    phase = np.concatenate(phases)
    scores = {}
    for key, values in predictions.items():
        values = np.concatenate(values)
        scores[key] = {
            "all": metrics(values, truth),
            "phase": {
                k: metrics(values[phase == k], truth[phase == k])
                for k in sorted(set(phase))
            },
        }
    result = {
        "v3": V3,
        "selected": done["best"],
        "phase_source": "post-teacher phase at the starting call; diagnostic only",
        "close_definition": "earliest absolute simulated tick with gripper <= 0.5 among first four commands at fresh calls",
        "train_windows_by_parent_phase": train_counts,
        "train_windows_by_phase": totals,
        "validation_first_four_window_weighted": scores,
        "validation_close_onset": closure,
        "visual_probe": probe(winner, cache / "validation"),
    }
    output.mkdir(exist_ok=False, parents=True)
    (output / "diagnostics.json").write_text(json.dumps(result, indent=2) + "\n")
    print("DIAGNOSED", output, {k: v["all"] for k, v in scores.items()}, flush=True)


if __name__ == "__main__":
    diagnose(*map(Path, sys.argv[1:]))
