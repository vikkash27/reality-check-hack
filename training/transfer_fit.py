"""Adapt the final shared FLUX attention blocks on the exact one-step serving trajectory."""

import argparse
import gc
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from training.flux_goals import CANVAS, STREAMS
from training.flux_pilot_step import (
    PROJECTION,
    UPSTREAM_REVISION,
    _align_attention_dtypes,
    _configure,
)
from training.modal_pilot import PINNED_FLUX_BASE_SHA, PINNED_POLICY_IMAGE
from training.playground_fit import INVENTORY_SHA, SEED, save_json
from training.playground_fit_calibration import phase_metrics
from training.playground_fit_data import HORIZON, sha256
from training.transfer_fit_data import read


class LowRankAttention(nn.Module):
    """Float32 low-rank update alongside the frozen native attention projection."""

    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        width = base.weight.shape[1]
        self.down = nn.Linear(width, rank, bias=False, device=base.weight.device)
        self.up = nn.Linear(
            rank, base.weight.shape[0], bias=False, device=base.weight.device
        )
        nn.init.zeros_(self.up.weight)
        self._requires_bf16_input = getattr(base, "_requires_bf16_input", False)

    def forward(self, x):
        original = self.base(x)
        return original + self.up(self.down(x.float())).to(original.dtype)


def load(weights, recipe, export=None):
    from flux_action.policy import FluxActionPolicy

    if (
        recipe["base"] != PINNED_FLUX_BASE_SHA
        or recipe["upstream"] != UPSTREAM_REVISION
        or weights.name != PINNED_FLUX_BASE_SHA
        or sha256(weights / "inventory.json") != INVENTORY_SHA
    ):
        raise ValueError("Pinned base/upstream identity mismatch")
    torch.manual_seed(SEED)
    cfg = _configure(weights, recipe["bounds"], SEED)
    cfg.chunk_size = cfg.n_action_steps = HORIZON
    cfg.camera_keys = STREAMS
    cfg.canvas_hw = CANVAS
    cfg.validate_inference()
    cfg.validate_training()
    model = FluxActionPolicy(cfg).to("cuda").eval()
    _align_attention_dtypes(model.video_vae)
    model.requires_grad_(False)
    for block in model.dit.single_blocks[-2:]:
        block.attn_out = LowRankAttention(block.attn_out, recipe["rank"])
    model.get_parameter(PROJECTION).requires_grad_(True)
    if export:
        restore(model, export)
    return model


def parameters(model):
    return {k: v for k, v in model.named_parameters() if v.requires_grad}


def restore(model, directory):
    index = json.loads((directory / "export.json").read_text())
    file = directory / "adapter.safetensors"
    if sha256(file) != index["sha256"]:
        raise ValueError("Export digest mismatch")
    copy_parameters(model, load_file(str(file)))


def copy_parameters(model, values):
    live = parameters(model)
    if live.keys() != values.keys():
        raise ValueError("Trainable parameter names differ")
    with torch.no_grad():
        for name, p in live.items():
            p.copy_(values[name])


def observation(row, array, device):
    return {
        **{k: torch.from_numpy(array[k]).to(device) for k in STREAMS},
        "state": torch.from_numpy(array["state"])[None].to(device),
        "task": [row["instruction"]],
    }


@torch.no_grad()
def conditioning(model, obs):
    from flux_action.processing import history

    window = history.observation_window(obs, model.config)
    return history.pack_conditioning(
        model.video_vae,
        model._cameras(window)[0],
        window["state"],
        window["command_history"],
        model.config,
    )


def differentiable_action(model, cond, obs):
    # The native sampler is decorated with no_grad for inference. Reuse its identical
    # implementation while retaining the graph through the two trainable shared blocks.
    targets = model._sample.__wrapped__(
        model, cond, obs["task"][0], model.config.inference_seed
    )
    return model._targets_to_actions(targets, obs["state"][0])


def fit(model, rows, arrays, steps, cache):
    opt = torch.optim.AdamW(parameters(model).values(), lr=0.00025, weight_decay=0.0)
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[(r["source"], r["family"])][r["parent"]].append(r)
    rng = random.Random(SEED)
    parents = [group for families in groups.values() for group in families.values()]
    coverage = [rng.choice(group) for group in parents]
    if len(coverage) > steps:
        raise ValueError("Update budget cannot cover every admitted parent")
    rng.shuffle(coverage)
    visited = set()
    drawn = defaultdict(int)
    losses, started = [], time.monotonic()
    for step in range(steps):
        family = rng.choice(sorted(groups))
        parent = rng.choice(sorted(groups[family]))
        row = (
            coverage[step]
            if step < len(coverage)
            else rng.choice(groups[family][parent])
        )
        visited.add(row["file"])
        drawn[row["parent"]] += 1
        name = row["file"]
        obs = observation(row, arrays[name], model.device)
        if name not in cache:
            cache[name] = conditioning(model, obs)
        pred = differentiable_action(model, cache[name], obs)
        target = torch.from_numpy(arrays[name]["action"]).to(pred)
        e = (pred - target) / pred.new_tensor([0.025] * 6 + [0.5])
        joint = nn.functional.smooth_l1_loss(
            e[:, :6], torch.zeros_like(e[:, :6]), beta=0.2
        )
        grip = nn.functional.smooth_l1_loss(
            e[:, 6], torch.zeros_like(e[:, 6]), beta=0.2
        )
        loss = joint + grip
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            parameters(model).values(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        losses.append(float(loss.detach()))
        if step % 50 == 0 or step + 1 == steps:
            print(
                json.dumps(
                    {
                        "step": step + 1,
                        "loss": np.mean(losses[-50:]),
                        "elapsed": time.monotonic() - started,
                    }
                ),
                flush=True,
            )
    elapsed = time.monotonic() - started
    return {
        "updates": steps,
        "seconds": elapsed,
        "windows_per_second": steps / elapsed,
        "first_20_mean_loss": np.mean(losses[:20]),
        "last_20_mean_loss": np.mean(losses[-20:]),
        "drawn_windows": len(visited),
        "draws_by_parent": dict(drawn),
    }


def predictions(model, rows, arrays):
    return [
        model.predict_action_chunk(observation(r, arrays[r["file"]], model.device))[0]
        .cpu()
        .numpy()
        for r in rows
    ]


def metrics(rows, arrays, pred):
    panels = defaultdict(list)
    for i, r in enumerate(rows):
        panels["all"].append(i)
        panels[f"{r['source']}/{r['panel']}/{r['family']}"].append(i)
    return {
        p: phase_metrics([rows[i] for i in ids], arrays, [pred[i] for i in ids])["all"]
        for p, ids in panels.items()
    }


def export(model, directory, start, recipe):
    directory.mkdir(exist_ok=False)
    values = {k: v.detach().cpu().contiguous() for k, v in parameters(model).items()}
    changes = {
        k: float((v.float() - start[k].float()).norm()) for k, v in values.items()
    }
    if any(not np.isfinite(v) or v <= 0 for v in changes.values()):
        raise ValueError(f"Missing trainable update {changes}")
    path = directory / "adapter.safetensors"
    save_file(values, str(path))
    index = dict(
        recipe,
        sha256=sha256(path),
        change_l2=changes,
        trainable_parameters=sum(v.numel() for v in values.values()),
    )
    save_json(directory / "export.json", index)
    return index


def run(args):
    from training.transfer_fit_rollout import paired

    began = time.monotonic()
    roots = [args.legacy] + ([args.novel] if args.novel else [])
    import tarfile
    import tempfile

    with tempfile.TemporaryDirectory() as staging:
        folders = []
        for root in roots:
            if root.suffix == ".tar":
                folder = Path(staging) / root.stem
                with tarfile.open(root) as tar:
                    tar.extractall(folder, filter="data")
                folders.append(folder)
            else:
                folders.append(root)
        rows, arrays, sources = read(folders)
    train = [r for r in rows if r["split"] == "train"]
    valid = [r for r in rows if r["split"] == "validation"]
    if args.novel and not any(r["source"] == "transfer" for r in train):
        raise ValueError("Mixed condition needs physical transfer training examples")
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "sources.json", {"sources": sources, "windows": rows})
    # Fixed physical action bounds and common legacy train-only state scaling
    # isolate the effect of the new training data.
    state = np.stack(
        [arrays[r["file"]]["state"] for r in train if r["source"] == "legacy"]
    )
    q = np.quantile(state, [0.01, 0.99], axis=0)
    recipe = {
        "base": PINNED_FLUX_BASE_SHA,
        "upstream": UPSTREAM_REVISION,
        "rank": 16,
        "seed": SEED,
        "camera_order": STREAMS,
        "canvas_hw": CANVAS,
        "horizon": HORIZON,
        "image": PINNED_POLICY_IMAGE,
        "bounds": {
            "action_normalization": {
                "q01": [-0.05] * 6 + [0.0],
                "q99": [0.05] * 6 + [1.0],
            },
            "state_normalization": {"q01": q[0].tolist(), "q99": q[1].tolist()},
        },
    }
    started = time.monotonic()
    model = load(args.weights, recipe)
    print("Loaded native FLUX", flush=True)
    start = {k: v.detach().cpu().clone() for k, v in parameters(model).items()}
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cold_load_seconds": time.monotonic() - started,
        "metrics": {},
        "fits": {},
        "sources_sha256": sha256(args.output / "sources.json"),
        "image": PINNED_POLICY_IMAGE,
    }
    stationary = []
    for r in valid:
        ar = arrays[r["file"]]
        hold = np.zeros_like(ar["action"])
        hold[:, 6] = ar["state"][6]
        stationary.append(hold)
    report["metrics"]["stationary"] = metrics(valid, arrays, stationary)
    report["metrics"]["prefit"] = metrics(
        valid, arrays, predictions(model, valid, arrays)
    )
    first = train[0]
    obs = observation(first, arrays[first["file"]], model.device)
    with torch.no_grad():
        a = model.predict_action_chunk(obs)[0]
        b = differentiable_action(model, conditioning(model, obs), obs)
        if not torch.equal(a, b):
            raise ValueError(
                f"Train/serve action mismatch {float((a - b).abs().max())}"
            )
    report["training_serving_probe_max_abs"] = 0.0
    variants = {"legacy": [r for r in train if r["source"] == "legacy"]}
    if args.novel:
        variants["mixed"] = train
    cache = {}
    for variant, subset in variants.items():
        copy_parameters(model, start)
        print("Fitting " + variant, flush=True)
        result = fit(model, subset, arrays, args.steps, cache)
        idx = export(model, args.output / variant, start, recipe)
        result.update(
            rows=len(subset),
            parents=len({r["parent"] for r in subset}),
            export=idx["sha256"],
        )
        report["fits"][variant] = result
        pred = predictions(model, valid, arrays)
        report["metrics"][variant] = metrics(valid, arrays, pred)
        save_json(args.output / "progress.json", report)
    reference = pred[0]
    del model, cache
    gc.collect()
    torch.cuda.empty_cache()
    tick = time.monotonic()
    restored = load(args.weights, recipe, args.output / variant)
    act = predictions(restored, valid[:1], arrays)[0]
    report["cold_reload_seconds"] = time.monotonic() - tick
    report["cold_reload_max_abs"] = float(np.abs(act - reference).max())
    if not np.array_equal(act, reference):
        raise ValueError("Cold export diverges from the training policy")
    # Challenge the six-view conditioning with another parent's achieved goal.
    donor = next(r for r in valid if r["parent"] != valid[0]["parent"])
    swapped = dict(arrays[valid[0]["file"]])
    for k in STREAMS[3:]:
        swapped[k] = arrays[donor["file"]][k]
    alternate = (
        restored.predict_action_chunk(observation(valid[0], swapped, restored.device))[
            0
        ]
        .cpu()
        .numpy()
    )
    report["goal_swap_probe"] = {
        "source": valid[0]["file"],
        "donor": donor["file"],
        "max_abs_per_channel": np.abs(act - alternate).max(0).tolist(),
    }
    report["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
    report["elapsed_before_rollouts_s"] = time.monotonic() - began
    save_json(args.output / "fit.json", report)
    if args.rollout:
        report["rollouts"] = paired(restored, args.output, start, variant, args.rollout)
    report["elapsed_seconds"] = time.monotonic() - began
    save_json(args.output / "report.json", report)
    print("DONE " + str(args.output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ["weights", "legacy", "novel", "output"]:
        parser.add_argument("--" + k, type=Path, required=k != "novel")
    parser.add_argument("--steps", type=int, default=280)
    parser.add_argument("--rollout", choices=("transfer",))
    args = parser.parse_args()
    run(args)
    # Release the training process' CUDA context before a fresh official model self-test.
    import os
    import sys

    name = "mixed" if args.novel else "legacy"
    directory = args.output / name
    gate = Path("/scratch/transfer-check-weights")
    gate.mkdir(exist_ok=False)
    (gate / args.weights.name).symlink_to(args.weights, target_is_directory=True)
    for f in ("adapter.safetensors", "export.json"):
        (gate / f).symlink_to(directory / f)
    os.execv(
        sys.executable,
        [sys.executable, "-u", "/team/scripts/selftest.py", "--weights", str(gate)],
    )
