"""Two-demonstration overfit, independent-parent movement diagnostics, and native paired rollouts."""

import gc
import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from training.fastener_phase.policy import (
    FastenerPolicy,
    PHASES,
    PhaseMetric,
    features,
    native,
)
from training.fastener_phase.prepare import TRAIN, VALID
from training.flux_pilot_step import UPSTREAM_REVISION
from training.modal_pilot import PINNED_FLUX_BASE_SHA
from training.playground_fit import save_json
from training.playground_fit_data import sha256


def simulate(mode, seed, output, inputs, model=None):
    cmd = [
        sys.executable,
        "-u",
        "/team/training/fastener_phase/engine.py",
        mode,
        str(seed),
        str(output),
        str(inputs),
        "360",
    ]
    env = dict(
        os.environ,
        PYTHONPATH="/classical:/team:/current/engine:/opt/engine-deps",
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        __EGL_VENDOR_LIBRARY_FILENAMES="/scratch/nvidia-egl.json",
    )
    times, result = [], None
    with subprocess.Popen(
        cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as proc:
        try:
            for line in proc.stdout:
                if not line.startswith("{"):
                    continue
                data = json.loads(line)
                if "result" in data:
                    result = data["result"]
                    break
                tick = time.monotonic()
                wire = model.act(data)
                times.append(time.monotonic() - tick)
                proc.stdin.write(json.dumps(wire) + "\n")
                proc.stdin.flush()
        finally:
            if result is None:
                proc.kill()
        if proc.wait() or result is None:
            raise RuntimeError(f"Engine failed for {mode} {seed}")
    if times:
        result.update(
            model_s=sum(times),
            act_ms_p50=1000 * np.median(times),
            act_ms_p95=1000 * np.quantile(times, 0.95),
        )
    print("TRIAL", json.dumps(result), flush=True)
    return result


def observations(path):
    with gzip.open(path, "rt") as f:
        for line in f:
            yield json.loads(line)


def read_panel(output, inputs):
    panel = []
    for seed in TRAIN + VALID:
        folder = output / f"teacher-{seed}"
        trace = json.loads(gzip.decompress((folder / "trace.json.gz").read_bytes()))
        if not json.loads((folder / "result.json").read_text())["success"]:
            raise ValueError(f"Teacher failed on admission, seed {seed}")
        meta = json.loads((inputs / f"{seed}.json").read_text())
        for obs in observations(folder / "observations.jsonl.gz"):
            t = obs["step"]
            commands = [r["applied"] for r in trace[t : t + 6]]
            if not commands:
                continue
            phase = meta["phase"][t].split(".")[-1]
            panel.append(
                dict(
                    seed=seed,
                    step=t,
                    phase="approach" if phase == "detect" else phase,
                    grip=obs["proprio"]["gripper"],
                    target=np.array(commands),
                    obs=obs,
                )
            )
    return panel


def fit(rows, xs):
    torch.manual_seed(731)
    x = torch.stack(xs)
    mean, std = x.mean(0), x.std(0).clamp_min(0.0001)
    x = ((x - mean) / std).clamp(-8, 8)
    net = PhaseMetric(x.shape[1])
    lengths = torch.tensor([len(r["target"]) for r in rows])
    commands = torch.stack(
        [
            torch.from_numpy(
                np.pad(r["target"], ((0, 6 - len(r["target"])), (0, 0)), mode="edge")
            )
            for r in rows
        ]
    )
    phase = torch.tensor([PHASES.index(r["phase"]) for r in rows])
    # Oracle distances are in applied event units; grip transitions weigh as much as an arm move.
    targets = commands.float().mean(1) / torch.tensor([0.03] * 6 + [1.0])
    costs = torch.cdist(targets, targets, p=1) / 7
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.0001)
    checkpoints = {}
    for i in range(400):
        keys = net.embed(x)
        logits = (keys @ keys.T) / 0.045
        logits = logits.masked_fill(torch.eye(len(x), dtype=torch.bool), -1e4)
        imitation = (logits.softmax(1) * costs).sum(1).mean()
        loss = (
            imitation
            + F.cross_entropy(net.phase(keys) * 6, phase)
            + F.smooth_l1_loss(net.direction(keys), targets)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i in (0, 99, 199, 399):
            checkpoints[i + 1] = float(loss.detach())
    export = dict(
        mean=mean,
        std=std,
        keys=net.embed(x).detach(),
        commands=commands,
        lengths=lengths,
    )
    export.update({"net." + k: v for k, v in net.state_dict().items()})
    return export, dict(
        trainable=sum(p.numel() for p in net.parameters()), loss=checkpoints
    )


def unpack(wire):
    return np.array([[*a["values"], a["gripper"]] for a in wire.get("actions", [wire])])


def evaluate(rows, predictors, xs):
    records = []
    for row, x in zip(rows, xs, strict=True):
        target = row["target"]
        hold = np.tile([0.0] * 6 + [row["grip"]], (6, 1))
        projections = {"hold": hold}
        for name, policy in predictors.items():
            projections[name] = unpack(policy.decode(x[: len(policy.mean)]))
        measurements = {}
        for name, raw in projections.items():
            # The final demonstration chunk can be short. Compare on the common horizon and log coverage.
            n = min(len(raw), len(target))
            pred, truth = raw[:n], target[:n]
            a, b = pred[:, :6].flatten(), truth[:, :6].flatten()
            denom = np.linalg.norm(a) * np.linalg.norm(b)
            measurements[name] = dict(
                rows=n,
                joint_mae_rad=float(np.abs(a - b).mean()),
                grip_mae=float(np.abs(pred[:, 6] - truth[:, 6]).mean()),
                first_grip=float(pred[0, 6]),
                direction_cosine=(float(a @ b / denom) if denom > 1e-10 else None),
                predicted_norm_rad=float(np.linalg.norm(a)),
                teacher_norm_rad=float(np.linalg.norm(b)),
            )
        records.append(
            dict(
                seed=row["seed"],
                step=row["step"],
                phase=row["phase"],
                teacher_grip=float(target[0, -1]),
                metrics=measurements,
            )
        )
    return records


def main(output, inputs):
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=False)
    Path("/scratch/nvidia-egl.json").write_text(
        '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}'
    )
    manifest = json.loads((inputs / "manifest.json").read_text())
    if any(sha256(inputs / f) != d for f, d in manifest.items()):
        raise ValueError("Changed frozen demonstration")
    episodes = []

    def trial(mode, seed, policy=None):
        r = simulate(mode, seed, output, inputs, policy)
        if any(
            (x["reset"], x["reset_rgb"]) != (r["reset"], r["reset_rgb"])
            for x in episodes
            if x["seed"] == seed
        ):
            raise ValueError("Paired physical reset mismatch")
        episodes.append(r)
        save_json(output / "episodes.json", episodes)

    for seed in TRAIN + VALID:
        trial("teacher", seed)
    rows = read_panel(output, inputs)
    train = [r for r in rows if r["seed"] in TRAIN]
    states = np.array([[*r["obs"]["proprio"]["joint_pos"], r["grip"]] for r in train])
    actions = np.concatenate([r["target"] for r in train])
    bounds = {
        kind + "_normalization": {
            "q01": np.quantile(v, 0.01, axis=0).tolist(),
            "q99": np.quantile(v, 0.99, axis=0).tolist(),
        }
        for kind, v in [("state", states), ("action", actions)]
    }
    base = Path("/flux/models") / PINNED_FLUX_BASE_SHA
    tick = time.monotonic()
    trunk = native(base, bounds)
    load_s = time.monotonic() - tick
    tick = time.monotonic()
    xs = [features(trunk, r["obs"]) for r in rows]
    encode_s = time.monotonic() - tick
    print("FEATURES", len(xs), encode_s, flush=True)
    predictors, fit_info = {}, {}
    for name, width in [("flux", len(xs[0])), ("state", 8)]:
        tensors, fit_info[name] = fit(
            train,
            [x[:width] for r, x in zip(rows, xs, strict=True) if r["seed"] in TRAIN],
        )
        path = output / ("head.safetensors" if name == "flux" else "state.safetensors")
        save_file(tensors, str(path))
        policy = FastenerPolicy()
        policy.trunk = trunk if name == "flux" else None
        policy.restore(load_file(str(path)))
        predictors[name] = policy
    recipe = dict(
        base=PINNED_FLUX_BASE_SHA,
        upstream=UPSTREAM_REVISION,
        bounds=bounds,
        head_sha256=sha256(output / "head.safetensors"),
        train=list(TRAIN),
        valid=list(VALID),
        data_manifest_sha256=sha256(inputs / "manifest.json"),
    )
    save_json(output / "recipe.json", recipe)
    save_json(output / "commands.json", evaluate(rows, predictors, xs))
    probes = []
    for seed in TRAIN + (10038,):
        for old in json.loads(
            gzip.decompress((inputs / f"archive-{seed}.json.gz").read_bytes())
        ):
            i = next(
                i
                for i, r in enumerate(rows)
                if r["seed"] == seed and r["step"] == old["step"]
            )
            archived = features(trunk, old)
            live = rows[i]["obs"]
            swap = dict(
                live, goal=next(r["obs"]["goal"] for r in rows if r["seed"] != seed)
            )
            swapped = features(trunk, swap)
            policy = predictors["flux"]
            probes.append(
                dict(
                    seed=seed,
                    step=old["step"],
                    state_max_abs=float((archived[:7] - xs[i][:7]).abs().max()),
                    goal_match={
                        k: live["goal"][k] == old["goal"][k] for k in live["goal"]
                    },
                    current_match={
                        k: live["images"][k] == old["images"][k] for k in live["images"]
                    },
                    archived_head=unpack(policy.decode(archived)).tolist(),
                    live_head=unpack(policy.decode(xs[i])).tolist(),
                    goal_swap_head=unpack(policy.decode(swapped)).tolist(),
                    goal_swap_feature_l2=float((swapped - xs[i]).norm()),
                )
            )
    save_json(output / "probes.json", probes)
    # Reconstruct the actual specialist entry and scene-independent snapshot before physical evaluation.
    reference = unpack(predictors["flux"].act(rows[0]["obs"]))
    gate = Path("/scratch/fastener-snapshot")
    gate.mkdir()
    (gate / base.name).symlink_to(base)
    for f in ["recipe.json", "head.safetensors"]:
        (gate / f).symlink_to(output / f)
    os.environ["RC_WEIGHTS_DIR"] = str(gate)
    del policy, trunk, predictors["flux"]
    gc.collect()
    torch.cuda.empty_cache()
    restored = FastenerPolicy()
    tick = time.monotonic()
    restored.load()
    reload_s = time.monotonic() - tick
    reconstructed = unpack(restored.act(rows[0]["obs"]))
    if not np.array_equal(reference, reconstructed):
        raise ValueError("Cold reload changed the served command")
    save_json(
        output / "report.json",
        dict(
            **recipe,
            model_class=type(restored.trunk).__module__
            + "."
            + type(restored.trunk).__name__,
            fit=fit_info,
            native_load_s=load_s,
            feature_extraction_s=encode_s,
            reload_s=reload_s,
            reload_max_abs=0.0,
            windows_by_seed={
                s: sum(r["seed"] == s for r in rows) for s in TRAIN + VALID
            },
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
            device=torch.cuda.get_device_name(),
        ),
    )
    for seed in TRAIN + VALID:
        for mode, model in [
            ("flux", restored),
            ("state", predictors["state"]),
            ("hold", None),
            ("classical", None),
        ]:
            trial(mode, seed, model)
    os.execv(
        sys.executable,
        [sys.executable, "-u", "/team/scripts/selftest.py", "--weights", str(gate)],
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
