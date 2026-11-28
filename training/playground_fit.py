"""Fit and compare an immutable 16-step UR12e FLUX projection on independent scene parents."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import json
import math
from pathlib import Path
import random
import time

from training.flux_pilot_step import CAMERAS, PROJECTION, UPSTREAM_REVISION, _align_attention_dtypes, _configure
from training.modal_pilot import PINNED_FLUX_BASE_SHA, PINNED_POLICY_IMAGE
from training.playground_fit_data import HORIZON, check_groups, sha256

SEED = 42
INVENTORY_SHA = "a21a55995a699671e96cdd18e42b31b182b767e06f1c114ce39ea3a2df78fdbc"


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def load_policy(weights_dir, checkpoint_dir, device="cuda", trained=True):
    """Reconstruct the pinned trunk and original task head, optionally apply the fitted overlay."""
    import torch
    from flux_action.policy import FluxActionPolicy
    from safetensors.torch import load_file

    weights_dir, checkpoint_dir = Path(weights_dir), Path(checkpoint_dir)
    recipe = json.loads((checkpoint_dir / "recipe.json").read_text())
    if (recipe["base"] != PINNED_FLUX_BASE_SHA or recipe["upstream"] != UPSTREAM_REVISION
            or recipe["inventory_sha256"] != sha256(weights_dir / "inventory.json")
            or recipe["inventory_sha256"] != INVENTORY_SHA):
        raise ValueError("Base or upstream identity mismatch")
    torch.manual_seed(recipe["seed"])
    cfg = _configure(weights_dir, recipe["bounds"], recipe["seed"])
    cfg.chunk_size = cfg.n_action_steps = HORIZON
    cfg.validate_training()
    cfg.validate_inference()
    policy = FluxActionPolicy(cfg).to(device)
    _align_attention_dtypes(policy.video_vae)
    if trained:
        overlay = checkpoint_dir / "projection.safetensors"
        if sha256(overlay) != recipe["projection_sha256"]:
            raise ValueError("Projection overlay digest mismatch")
        value = load_file(str(overlay))
        if set(value) != {PROJECTION}:
            raise ValueError("Projection overlay has incorrect keys")
        with torch.no_grad():
            policy.get_parameter(PROJECTION).copy_(value[PROJECTION])
    return policy.eval()


def read_manifest(roots):
    import numpy as np
    windows, sources, arrays = [], [], {}
    for root in roots:
        manifest = json.loads((root / "manifest.json").read_text())
        sources.append({"sha256": sha256(root / "manifest.json"), **manifest["source"]})
        for w in manifest["windows"]:
            path = root / w["file"]
            if path.parent != root or path.name in arrays or sha256(path) != w["sha256"]:
                raise ValueError("Invalid, duplicate or altered source window")
            with np.load(path, allow_pickle=False) as data:
                arrays[path.name] = {k: data[k] for k in data.files}
            windows.append(w)
    check_groups(windows)
    return windows, sources, arrays


def train_bounds(windows, arrays):
    import numpy as np
    train = [arrays[w["file"]] for w in windows if w["split"] == "train"]
    bounds = {}
    for channel in ("state", "action"):
        values = np.concatenate([w[channel].reshape(-1, 7) for w in train])
        q01, q99 = np.quantile(values, [0.01, 0.99], axis=0)
        bounds[channel + "_normalization"] = {"q01": q01.tolist(), "q99": q99.tolist()}
    return bounds


def make_batch(w, arrays):
    import torch
    data = arrays[w["file"]]
    state = torch.from_numpy(data["state"]).view(1, 1, 7)
    batch = {key: torch.from_numpy(data[key])[None] for key in CAMERAS}
    return dict(batch, state=state, command_history=state, task=[w["instruction"]],
                action=torch.from_numpy(data["action"])[None], window_seed=torch.tensor([int(w["sha256"][:15], 16)]))


def predict(policy, batch):
    obs = {key: batch[key][:, 0].to(policy.device) for key in CAMERAS}
    obs.update(state=batch["state"][:, 0].to(policy.device), task=batch["task"])
    return policy.predict_action_chunk(obs).float().cpu().numpy()[0]


def evaluate(policy, windows, arrays):
    import numpy as np
    policy.eval()
    records = []
    for w in windows:
        batch = make_batch(w, arrays)
        pred = predict(policy, batch)
        if pred.shape != (HORIZON, 7) or not np.isfinite(pred).all():
            raise ValueError("Invalid native FLUX chunk")
        error = np.abs(pred - arrays[w["file"]]["action"])
        records.append({"parent": w["parent"], "source": w["source"], "task": w["task"], "variant": w["variant"],
                        "file": w["file"], "joint_mae_rad": float(error[:, :6].mean()),
                        "gripper_mae": float(error[:, 6].mean()),
                        "joint_over_limit_fraction": float((np.abs(pred[:, :6]) > 0.05).mean()),
                        "grip_out_of_range_fraction": float(((pred[:, 6] < 0) | (pred[:, 6] > 1)).mean())})
    return records


def aggregate(records):
    import numpy as np
    groups = defaultdict(list)
    for record in records:
        for group in ("all", record["source"], record["source"] + "/" + record["task"],
                      record["source"] + "/" + record["variant"]):
            groups[group].append(record)
    result = {}
    for label, rows in groups.items():
        parents = sorted({r["parent"] for r in rows})
        result[label] = {"parents": len(parents), "windows": len(rows)}
        for metric in ("joint_mae_rad", "gripper_mae", "joint_over_limit_fraction", "grip_out_of_range_fraction"):
            result[label][metric] = float(np.mean([np.mean([r[metric] for r in rows if r["parent"] == parent])
                                                  for parent in parents]))
    return result


def run(weights_dir, inputs, output, epochs):
    import numpy as np
    import torch
    from safetensors.torch import save_file
    if not 1 <= epochs <= 6:
        raise ValueError("Bounded fit supports one to six epochs")
    start = time.perf_counter()
    windows, sources, arrays = read_manifest(inputs)
    train = [w for w in windows if w["split"] == "train"]
    valid = [w for w in windows if w["split"] == "validation"]
    output.mkdir(parents=True, exist_ok=False)
    recipe = {"seed": SEED, "base": PINNED_FLUX_BASE_SHA, "upstream": UPSTREAM_REVISION,
              "inventory_sha256": INVENTORY_SHA, "horizon": HORIZON, "bounds": train_bounds(train, arrays)}
    save_json(output / "recipe.json", recipe)
    save_json(output / "sources.json", {"sources": sources, "windows": windows})
    stage = {}
    def mark(name, tick):
        torch.cuda.synchronize()
        stage[name] = time.perf_counter() - tick
        print(json.dumps({"stage": name, "seconds": stage[name]}), flush=True)
    tick = time.perf_counter()
    policy = load_policy(weights_dir, output, trained=False)
    mark("cold_load", tick)
    tick = time.perf_counter()
    baseline = evaluate(policy, valid, arrays)
    mark("baseline_validation", tick)
    tick = time.perf_counter()
    policy.train()
    policy.requires_grad_(False)
    projection = policy.get_parameter(PROJECTION)
    projection.requires_grad_(True)
    initial = projection.detach().float().clone()
    prepared = {}
    for w in train:
        batch = make_batch(w, arrays)
        prepared[w["file"]] = policy.prepare(batch)
    mark("encode_training_windows", tick)
    tick = time.perf_counter()
    optimizer = torch.optim.AdamW([projection], lr=0.00025, weight_decay=0.0)
    rng = random.Random(SEED)
    losses = []
    for epoch in range(epochs):
        rng.shuffle(train)
        epoch_losses = []
        for w in train:
            optimizer.zero_grad(set_to_none=True)
            loss, info = policy({}, prepared=prepared[w["file"]])
            value = float(loss.detach())
            if int(info["n_valid_windows"]) != 1 or not math.isfinite(value):
                raise ValueError("Nonfinite loss or dropped training window")
            loss.backward()
            torch.nn.utils.clip_grad_norm_([projection], 1.0, error_if_nonfinite=True)
            optimizer.step()
            epoch_losses.append(value)
        losses.append(float(np.mean(epoch_losses)))
        print(json.dumps({"epoch": epoch+1, "loss": losses[-1]}), flush=True)
    mark("optimizer_updates", tick)
    delta_l2 = float((projection.detach().float() - initial).norm())
    if not delta_l2 > 0 or not math.isfinite(delta_l2):
        raise ValueError("Projection did not receive a finite update")
    overlay = output / "projection.safetensors"
    save_file({PROJECTION: projection.detach().cpu().contiguous()}, str(overlay))
    recipe["projection_sha256"] = sha256(overlay)
    save_json(output / "recipe.json", recipe)
    probe = make_batch(valid[0], arrays)
    reference = predict(policy.eval(), probe)
    config = policy.config.to_dict()
    trainables = projection.numel()
    del policy, projection, initial, prepared, optimizer, loss
    gc.collect()
    torch.cuda.empty_cache()
    tick = time.perf_counter()
    restored = load_policy(weights_dir, output)
    mark("cold_reconstruction", tick)
    reloaded = predict(restored, probe)
    if not np.array_equal(reference, reloaded):
        raise ValueError(f"Cold reload prediction mismatch: max {np.abs(reference - reloaded).max()}")
    tick = time.perf_counter()
    after = evaluate(restored, valid, arrays)
    mark("reloaded_validation", tick)
    detail = {"baseline": baseline, "after": after}
    save_json(output / "validation.json", detail)
    result = dict(recipe, image=PINNED_POLICY_IMAGE, gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), cuda=torch.version.cuda, steps=epochs*len(train),
                  optimizer="AdamW", learning_rate=0.00025, grad_clip_l2=1.0, epochs=epochs,
                  trainable_name=PROJECTION, trainable_parameters=trainables, update_l2=delta_l2,
                  epoch_flow_losses=losses, validation_aggregation="mean over windows within parent, then parents",
                  baseline=aggregate(baseline), reloaded=aggregate(after), reload_prediction_max_abs=0.0,
                  counts=dict(Counter("/".join((w["split"], w["source"], w["task"])) for w in windows)),
                  source_manifest_sha256=sha256(output / "sources.json"), config=config, seconds=stage,
                  elapsed_s=time.perf_counter()-start, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
    pending = output / ".report.json.tmp"
    save_json(pending, result)
    pending.rename(output / "report.json")
    print(json.dumps({"baseline":result["baseline"]["all"], "after":result["reloaded"]["all"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    run(args.weights_dir, args.input, args.output, args.epochs)
