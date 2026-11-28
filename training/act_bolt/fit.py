"""Optimise LeRobot ACT on every frozen training parent and export checked snapshots."""

import importlib.metadata
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from .model import ARCH, Inputs, build, restore, sha
from .spec import BATCH, CHECKPOINTS, HORIZON, IMAGE, INDEX, SEED, UPDATES

DEVICE = "cuda"


def dump(p, obj):
    tmp = p.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def dataset(folder, parents):
    files = sorted(folder.glob("*.npz"))
    if sorted("bolt_to_tray:" + p.stem for p in files) != parents:
        raise ValueError("Cached membership mismatch")
    columns = {}
    for p in files:
        with np.load(p, allow_pickle=False) as z:
            if not np.all(z["seeds"] == int(p.stem)):
                raise ValueError("Cached seed mismatch")
            for k in ("images", "state", "action", "seeds"):
                columns.setdefault(k, []).append(z[k])
    return {
        k: torch.from_numpy(np.concatenate(v)).to(DEVICE) for k, v in columns.items()
    }


def evaluate(model, transform, data):
    scores, unit = [], []
    for seed in data["seeds"].unique():
        err = []
        for i in torch.where(data["seeds"] == seed)[0].split(BATCH):
            batch = transform.batch(data["images"][i], data["state"][i])
            pred = transform.predict(model, batch)
            err.append((pred - data["action"][i]).abs())
        delta = torch.cat(err)
        scores.append(float((delta / transform.action_std).mean()))
        unit.append(
            {
                "seed": int(seed),
                "windows": len(delta),
                "joint_mae_rad": float(delta[..., :6].mean()),
                "gripper_mae": float(delta[..., 6].mean()),
                "channel_mae": delta.mean((0, 1)).tolist(),
            }
        )
    return {"score": float(np.mean(scores)), "parents": unit}


def export(root, step, model, inputs, stats, val, metrics):
    dest = root / f"step-{step:05d}"
    dest.mkdir(exist_ok=False)
    dump(dest / "config.json", ARCH)
    save_file(
        {k: x.detach().cpu().contiguous() for k, x in model.state_dict().items()},
        str(dest / "model.safetensors"),
    )
    report = {
        "step": step,
        "model_sha256": sha(dest / "model.safetensors"),
        "config_sha256": sha(dest / "config.json"),
        "stats": stats,
        "index_sha256": INDEX,
        "validation": metrics,
        "runtime": IMAGE,
    }
    dump(dest / "export.json", report)
    reference = inputs.batch(val["images"][:1], val["state"][:1])
    restored, transform = restore(dest, DEVICE)
    expect = inputs.predict(model, reference)
    actual = transform.predict(restored, reference)
    torch.testing.assert_close(actual, expect, rtol=0, atol=0)
    return dest, report


def selftest(dest):
    result = subprocess.run(
        [sys.executable, "/team/scripts/selftest.py", "--weights", str(dest)],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    (dest / "selftest.txt").write_text(result.stdout + result.stderr)
    if result.returncode or not result.stdout.strip().endswith("ALL PASS"):
        raise ValueError(
            f"Selftest failed: {result.stdout[-1500:]} {result.stderr[-1200:]}"
        )


def run(cache, root):
    start = time.monotonic()
    root.mkdir(exist_ok=False, parents=True)
    torch.manual_seed(SEED)
    if (
        torch.cuda.device_count() != 1
        or "RTX PRO 6000" not in torch.cuda.get_device_name()
    ):
        raise ValueError("Unexpected allocation")
    parents = json.loads(Path(__file__).with_name("parents.json").read_bytes())
    ready = json.loads((cache / "READY.json").read_bytes())
    if {k: sorted(v) for k, v in ready.items()} != parents:
        raise ValueError("Incomplete cache")
    train = dataset(cache / "train", parents["train"])
    val = dataset(cache / "validation", parents["validation"])
    stats = {}
    for key in ("state", "action"):
        rows = train[key].reshape(-1, 7)
        stats[key + "_mean"] = rows.mean(0).tolist()
        stats[key + "_std"] = rows.std(0, unbiased=False).clamp_min(0.001).tolist()
    inputs = Inputs(stats, DEVICE)
    model = build(DEVICE, ARCH)
    init = Path("/opt/rc/torch/hub/checkpoints/resnet18-f37072fd.pth")
    if not sha(init).startswith("f37072fd"):
        raise ValueError("ImageNet init mismatch")
    pretrained = torch.load(init, weights_only=True, map_location="cpu")
    backbone = model.model.backbone
    backbone.load_state_dict(
        {k: pretrained[k] for k in backbone.state_dict()}, strict=True
    )
    opt = torch.optim.AdamW(
        model.get_optim_params(),
        lr=ARCH["optimizer_lr"],
        weight_decay=ARCH["optimizer_weight_decay"],
        fused=True,
    )
    info = {
        "index": INDEX,
        "gpu": torch.cuda.get_device_name(),
        "train_windows": len(train["state"]),
        "validation_windows": len(val["state"]),
        "train_parents": len(parents["train"]),
        "val_parents": len(parents["validation"]),
        "init_sha256": sha(init),
        "parameters": sum(p.numel() for p in model.parameters()),
        "dependencies": {
            k: importlib.metadata.version(k)
            for k in (
                "torch",
                "torchvision",
                "lerobot",
                "safetensors",
                "numpy",
                "pillow",
            )
        },
        "untrained": evaluate(model, inputs, val),
    }
    dump(root / "fit.json", info)
    print("FIT START", json.dumps(info), flush=True)
    gradients = {}
    history = []
    best = None
    order = torch.empty(0, dtype=torch.int64, device=DEVICE)
    losses = []
    for step in range(1, UPDATES + 1):
        if len(order) < BATCH:
            order = torch.cat(
                (order, torch.randperm(len(train["state"]), device=DEVICE))
            )
        idx, order = order[:BATCH], order[BATCH:]
        batch = inputs.batch(train["images"][idx], train["state"][idx])
        batch["action"] = (
            train["action"][idx] - inputs.action_mean
        ) / inputs.action_std
        batch["action_is_pad"] = torch.zeros(
            (BATCH, HORIZON), dtype=torch.bool, device=DEVICE
        )
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss, _ = model(batch)
        loss.backward()
        if step == 1:
            for name in (
                "model.backbone.conv1.weight",
                "model.encoder_robot_state_input_proj.weight",
                "model.action_head.weight",
            ):
                param = model.get_parameter(name)
                gradients[name] = {
                    "gradient_l2": float(param.grad.norm()),
                    "initial": param.detach().clone(),
                }
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step == 1:
            for name, g in gradients.items():
                g["retained_delta_l2"] = float(
                    (model.get_parameter(name).detach() - g.pop("initial")).norm()
                )
                if min(g.values()) <= 0 or not all(map(math.isfinite, g.values())):
                    raise ValueError("Missing parameter update")
            info["first_update"] = gradients
            dump(root / "fit.json", info)
        losses.append(float(loss.detach()))
        timed_out = time.monotonic() - start > 6300
        if step in CHECKPOINTS or timed_out:
            metrics = evaluate(model, inputs, val)
            dest, report = export(root, step, model, inputs, stats, val, metrics)
            if best is None or metrics["score"] < best["score"]:
                best = {
                    "step": step,
                    "score": metrics["score"],
                    "model_sha256": report["model_sha256"],
                }
            history.append(
                {
                    "step": step,
                    "validation": metrics,
                    "mean_train_loss": float(np.mean(losses)),
                    "elapsed_s": time.monotonic() - start,
                }
            )
            losses.clear()
            dump(root / "progress.json", {"history": history, "best": best})
            if step == CHECKPOINTS[0]:
                selftest(dest)
            print(
                "EXPORTED", dest, report["model_sha256"], metrics["score"], flush=True
            )
        if timed_out:
            break
    winner = root / f"step-{best['step']:05d}"
    selftest(winner)
    from .participant import Participant

    sys.path.insert(0, "/team/scripts")
    from selftest import sample_observation

    os.environ["RC_WEIGHTS_DIR"] = str(winner)
    part = Participant()
    t = time.monotonic()
    part.load()
    torch.cuda.synchronize()
    startup = time.monotonic() - t
    packet = sample_observation()
    part.act(packet)
    latencies = []
    for _ in range(100):
        t = time.monotonic()
        part.act(packet)
        latencies.append(time.monotonic() - t)
    dump(
        root / "done.json",
        {
            "best": best,
            "steps": step,
            "startup_s": startup,
            "act_ms_p50_p95_p99": (
                np.percentile(latencies, [50, 95, 99]) * 1000
            ).tolist(),
            "peak_train_memory_bytes": torch.cuda.max_memory_allocated(),
            "elapsed_s": time.monotonic() - start,
        },
    )
    print("DONE", (root / "done.json").read_text(), flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
