"""Paired fine-tunes from the identical original ACT state and normalization."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from training.act_bolt.fit import dataset, dump, evaluate, export, selftest
from training.act_bolt.model import ARCH, restore, sha
from training.act_bolt.spec import BATCH, HORIZON, SEED

CHECKPOINT = "520a842a76111cd40dc9ce1745bc9d41564c8865caf3153bcf307ca6ffc16443"
ORIGINAL = Path("/volume/runs/act-bolt")
UPDATES = 500


def corrections(folder, parents):
    columns = {}
    admissions = []
    for parent in parents:
        seed = int(parent.split(":")[1])
        path = folder / f"{seed}.json"
        if not path.exists():
            if (folder / f"{seed}.error.json").is_file():
                continue
            raise ValueError(f"Unaccounted parent {seed}")
        row = json.loads(path.read_bytes())
        if row["parent"] != parent or row["seed"] != seed:
            raise ValueError("Correction parent mismatch")
        if not row["admitted"]:
            continue
        npz = folder / f"{seed}.npz"
        if row["stop"] or row["lift_m"] < 0.055 or sha(npz) != row["windows_sha256"]:
            raise ValueError("Failed admission check")
        with np.load(npz, allow_pickle=False) as z:
            if not (
                np.all(z["seeds"] == seed)
                and np.all(z["frames"] >= row["correction_step"])
                and z["action"].shape == (row["windows"], HORIZON, 7)
                and np.isfinite(z["action"]).all()
            ):
                raise ValueError("Invalid corrective windows")
            for k in ("images", "state", "action"):
                columns.setdefault(k, []).append(z[k])
        admissions.append(row)
    return {
        k: torch.from_numpy(np.concatenate(v)).cuda() for k, v in columns.items()
    }, admissions


def run(root, arm):
    if arm not in ("control", "corrected"):
        raise ValueError("Unknown fit arm")
    device = "cuda"
    init = ORIGINAL / "standalone01a/step-10000"
    if sha(init / "model.safetensors") != CHECKPOINT:
        raise ValueError("Wrong starting weights")
    parents = json.loads(Path("/team/training/act_bolt/parents.json").read_bytes())
    cache = ORIGINAL / "prep02a/windows"
    original = dataset(cache / "train", parents["train"])
    dev = dataset(cache / "validation", parents["validation"])
    correction, lineage = corrections(root / "corrections", parents["train"])
    model, inputs = restore(init, device)
    stats = json.loads((init / "export.json").read_bytes())["stats"]
    out = root / arm
    out.mkdir(exist_ok=False)
    dump(out / "lineage.json", lineage)
    opt = torch.optim.AdamW(
        model.get_optim_params(),
        lr=ARCH["optimizer_lr"],
        weight_decay=ARCH["optimizer_weight_decay"],
        fused=True,
    )
    torch.manual_seed(SEED)
    gen = torch.Generator(device=device).manual_seed(SEED)
    extra = torch.Generator(device=device).manual_seed(SEED + 1)
    losses = []
    for _ in range(UPDATES):
        oi = torch.randint(
            len(original["state"]), (BATCH,), generator=gen, device=device
        )
        rows = {k: original[k][oi] for k in ("images", "state", "action")}
        if arm == "corrected":
            ci = torch.randint(
                len(correction["state"]), (8,), generator=extra, device=device
            )
            for k, tensor in rows.items():
                tensor[-8:] = correction[k][ci]
        batch = inputs.batch(rows["images"], rows["state"])
        batch["action"] = (rows["action"] - inputs.action_mean) / inputs.action_std
        batch["action_is_pad"] = torch.zeros(
            (BATCH, HORIZON), dtype=torch.bool, device=device
        )
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            loss, _ = model(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
    model.eval()
    val = evaluate(model, inputs, dev)
    dest, report = export(out, UPDATES, model, inputs, stats, dev, val)
    selftest(dest)
    from .snapshot import check_guard

    check_guard(dest)
    meta = {
        "arm": arm,
        "model_sha256": report["model_sha256"],
        "initial": CHECKPOINT,
        "updates": UPDATES,
        "original_windows": len(original["state"]),
        "correction_windows": len(correction["state"]),
        "correction_parents": len(lineage),
        "dev": val,
        "mean_loss": float(np.mean(losses)),
    }
    dump(out / "result.json", meta)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
