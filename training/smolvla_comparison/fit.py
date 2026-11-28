"""Predeclared 160 updates of pretrained SmolVLA on the exact native FLUX panel."""

import argparse
import importlib.metadata
import json
import tarfile
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from model import PROJECTIONS, batch, digest, image_tiles, load, predict, restore
from safetensors.torch import save_file

PANEL = "fee7a908eafa12c39017ca2842c207e938a213e725843fc8f09b883e61fb00b0"
INDEX = "9d3e8f386e91cea2c74a1e609fb22ceac2ea7fa905789cf0a0d69f60c97d85a5"


def run(assets, panel, fit, dest, device, steps):
    torch.manual_seed(1729)
    if digest(panel) != PANEL:
        raise ValueError("unexpected native FLUX panel")
    wanted = json.loads(fit.read_bytes())["parents"]
    splits = {"train": [], "validation": []}
    with tempfile.TemporaryDirectory() as temp, tarfile.open(panel) as archive:
        root = Path(temp)
        archive.extractall(root, filter="data")
        manifest = json.loads((root / "manifest.json").read_bytes())
        if manifest["source"]["index_sha256"] != INDEX:
            raise ValueError("wrong index")
        for row in manifest["windows"]:
            f = root / row["file"]
            if digest(f) != row["sha256"] or row["variant"] != "clean":
                raise ValueError("panel row mismatch")
            with np.load(f, allow_pickle=False) as arr:
                splits[row["split"]].append(
                    (row, image_tiles(arr), arr["state"], arr["action"])
                )
    train, val = splits["train"], splits["validation"]
    parents = [v[0]["seed"] for v in train]
    assert sorted(parents) == sorted(wanted) and len(set(parents)) == 100
    assert Counter(v[0]["family"] for v in train) == {
        "bolt": 34,
        "washer": 33,
        "fixture": 33,
    }
    assert len(val) == 6 and not set(parents).intersection(v[0]["seed"] for v in val)
    assert not {25161000, 25161001, 25161016, 25161017}.intersection(
        v[0]["seed"] for v in train + val
    )
    stats = {}
    for name, values in (
        ("state", np.stack([v[2] for v in train])),
        ("action", np.concatenate([v[3] for v in train])),
    ):
        stats[name + "_mean"] = values.mean(axis=0)
        stats[name + "_std"] = values.std(axis=0).clip(1e-5)
    start = time.monotonic()
    model = load(assets, device)
    load_s = time.monotonic() - start
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.0003
    )
    rng = np.random.default_rng(1729)
    order = []
    losses = []

    def error(model):
        guesses = [
            predict(model, tiles, state, row["instruction"], stats)
            for row, tiles, state, _ in val
        ]
        return (
            np.abs(np.array(guesses) - np.array([v[3] for v in val]))
            .mean((0, 1))
            .tolist()
        )

    before = error(model)
    for i in range(steps):
        if not order:
            order = rng.permutation(len(train)).tolist()
        samples = [train[order.pop()] for _ in range(4)]
        rows, tiles, states, actions = zip(*samples)
        data = batch(model, tiles, states, [r["instruction"] for r in rows], stats)
        data["action"] = torch.as_tensor(
            (np.stack(actions) - stats["action_mean"]) / stats["action_std"],
            device=device,
        )
        opt.zero_grad()
        loss, _ = model(data)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite fit")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        if i % 25 == 0:
            print("updates", i + 1, losses[-1], flush=True)
    dest.mkdir(parents=True, exist_ok=False)
    path = dest / "projection.safetensors"
    save_file(
        {
            n: p.detach().cpu()
            for n, p in model.named_parameters()
            if n.startswith(PROJECTIONS)
        },
        str(path),
    )
    report = {
        "stats": {k: v.tolist() for k, v in stats.items()},
        "updates": steps,
        "batch_size": 4,
        "epochs": steps * 4 / 100,
        "loss": losses,
        "parents": parents,
        "validation": [v[0]["seed"] for v in val],
        "val_before_mae": before,
        "val_after_mae": error(model),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total": sum(p.numel() for p in model.parameters()),
        "panel_sha256": PANEL,
        "index_sha256": INDEX,
        "hardware": torch.cuda.get_device_name() if device == "cuda" else device,
        "load_s": load_s,
        "deps": {
            k: importlib.metadata.version(k)
            for k in (
                "lerobot",
                "transformers",
                "torch",
                "torchvision",
                "safetensors",
                "num2words",
                "numpy",
                "pillow",
            )
        },
        "projection_sha256": digest(path),
    }
    (dest / "export.json").write_text(json.dumps(report, indent=2))
    row, tiles, state, _ = val[0]
    ref = predict(model, tiles, state, row["instruction"], stats)
    del model, opt
    other, stats = restore(assets, dest, device)
    reloaded = predict(other, tiles, state, row["instruction"], stats)
    if not np.allclose(ref, reloaded, atol=1e-6, rtol=0):
        raise ValueError("reload differs")
    report.update(
        reload_max_abs=float(np.abs(ref - reloaded).max()),
        elapsed_s=time.monotonic() - start,
    )
    (dest / "export.json").write_text(json.dumps(report, indent=2))
    print("RELOAD PASS", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ("assets", "panel", "fit", "dest"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--steps", type=int, default=160)
    run(**vars(cli.parse_args()))
