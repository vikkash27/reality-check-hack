"""Fit the independent VLA without importing any teacher or phase controller."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from pure_policy import HORIZON, INPUTS, JOINT_CAP, VIEWS, features, resized


def read(file):
    data = file.read_bytes()
    return data, sha256(data).hexdigest()


def load(receipt, cache, expanded, suite):
    original, original_sha = read(receipt)
    extra, extra_sha = read(expanded / "manifest.json")
    records = json.loads(original)["parent_receipts"]
    if len(records) != 300 or dict(Counter(r["family"] for r in records)) != dict(bolt=101, washer=99, fixture=100):
        raise ValueError("Expected exactly the frozen original successful parents")
    sealed = {c["seed"] for c in json.loads(suite.read_text())["cases"]}
    starts, labels, prefixes = [], [], []
    original_parents = {row["seed"] for row in records}
    extra_parents = set()
    for row in records:
        path = cache / f'{row["seed"]}.npz'
        _, checksum = read(path)
        if checksum != row["cache_sha256"]:
            raise ValueError(f"Training byte identity differs: {path.name}")
        with np.load(path, allow_pickle=False) as data:
            starts.append(features(data["images"], data["state"], row["instruction"]))
            labels.append(data["action"][:, :HORIZON])
            count = len(data["state"])
            prefixes.extend(np.arange(count) < (count + 3) // 4)
    for row in json.loads(extra)["windows"]:
        if row["split"] != "train" or row["source"] != "sim_applied":
            continue
        path = expanded / row["file"]
        _, checksum = read(path)
        if checksum != row["sha256"]:
            raise ValueError(f"Expanded window byte identity differs: {path.name}")
        with np.load(path, allow_pickle=False) as data:
            images = [resized(Image.fromarray(data["images." + key][0].transpose(1, 2, 0)))
                      for key in (*VIEWS, *("goal_" + view for view in VIEWS))]
            starts.append(features(np.asarray([images]), [data["state"]], row["instruction"]))
            labels.append(data["action"][None, :HORIZON])
            prefixes.append(False)
        extra_parents.add(row["seed"])
    if original_parents & extra_parents or sealed & (original_parents | extra_parents):
        raise ValueError("A scene parent crosses fit and evaluation")
    y = np.concatenate(labels)
    if (y.shape[1:] != (HORIZON, 7) or not np.isfinite(y).all()
            or np.abs(y[..., :6]).max() > .050001 or np.any((y[..., 6] < 0) | (y[..., 6] > 1))):
        raise ValueError("Training labels violate the commanded action convention")
    return np.concatenate(starts), y, np.asarray(prefixes), dict(original_parents=len(original_parents), expanded_parents=len(extra_parents),
                                             original_receipt_sha256=original_sha, expanded_manifest_sha256=extra_sha,
                                             scorecard_sha256=read(suite)[1], terminal_parent_overlap=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("receipt", "cache", "expanded", "suite", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--prefix-weight", type=float, default=1.,
                        help="Training loss weight for the first quarter of each original teacher demonstration")
    args = parser.parse_args()
    if not np.isfinite(args.prefix_weight) or args.prefix_weight <= 0 or args.epochs < 1:
        parser.error("prefix weight and epoch count must be positive")
    torch.set_num_threads(4)
    torch.manual_seed(72191)
    start = perf_counter()
    x, y, prefix, source = load(args.receipt, args.cache, args.expanded, args.suite)
    inputs, targets = torch.from_numpy(x), torch.from_numpy(y)
    weights = torch.from_numpy(np.where(prefix, args.prefix_weight, 1.).astype(np.float32))
    layers = nn.ModuleList([nn.Linear(INPUTS, 160), nn.Linear(160, 96), nn.Linear(96, HORIZON * 7)])
    init = sha256(b"".join(p.detach().numpy().tobytes() for p in layers.parameters())).hexdigest()
    optimizer = torch.optim.AdamW(layers.parameters(), lr=.001)
    print("FIT_INPUT", len(x), source, flush=True)
    history = []
    for epoch in range(args.epochs):
        losses = []
        for batch in torch.randperm(len(inputs)).split(256):
            target = targets[batch]
            pred = layers[2](F.relu(layers[1](F.relu(layers[0](inputs[batch]))))).reshape(-1, HORIZON, 7)
            if args.prefix_weight == 1.:
                joint = F.smooth_l1_loss(torch.tanh(pred[:, :, :6]), target[:, :, :6] / .05, beta=.10)
                grip = F.binary_cross_entropy_with_logits(pred[:, :, 6], target[:, :, 6])
                loss = joint + .10 * grip
            else:
                joint = F.smooth_l1_loss(torch.tanh(pred[:, :, :6]), target[:, :, :6] / .05,
                                         beta=.10, reduction="none").mean((1, 2))
                grip = F.binary_cross_entropy_with_logits(pred[:, :, 6], target[:, :, 6],
                                                          reduction="none").mean(1)
                loss = ((joint + .10 * grip) * weights[batch]).sum() / weights[batch].sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)))
        print("FIT_EPOCH", epoch + 1, history[-1], flush=True)
    args.output.mkdir(parents=True)
    path = args.output / "policy.npz"
    np.savez_compressed(path, **{f"{i}_{kind}": getattr(layer, kind).detach().numpy()
                               for i, layer in enumerate(layers) for kind in ("weight", "bias")})
    config = dict(format="scratch-action-v1", inputs=INPUTS, horizon=HORIZON,
                  joint_cap_rad=JOINT_CAP, sha256=read(path)[1])
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    report = dict(**source, initialization_sha256=init, initialized_from="random PyTorch linear layers",
                  optimizer="AdamW", seed=72191, samples=len(x), rows=len(x) * HORIZON,
                  prefix_weight=args.prefix_weight, prefix_samples=int(prefix.sum()),
                  history=history, params=sum(p.numel() for p in layers.parameters()),
                  seconds=perf_counter() - start, **config)
    (args.output / "fit.json").write_text(json.dumps(report, indent=2) + "\n")
    print("EXPORTED", config, flush=True)


if __name__ == "__main__":
    main()
