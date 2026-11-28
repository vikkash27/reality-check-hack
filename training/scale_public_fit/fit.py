"""Train low-rank updates on genuine FLUX patch weights and two same-data CPU baselines."""

import argparse
import base64
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from .data import FAMILIES
from .model import MODES, context, digest, infer, patches


def tensors(stem):
    d = json.loads(stem.read_bytes())
    from .stem import BASE, SHA

    if (d["base"], d["vae_sha256"]) != (BASE, SHA):
        raise ValueError("unexpected FLUX revision")

    def tensor(name):
        x = d["tensors"]["model.encoder.patch_embed.proj." + name]
        if x["dtype"] != "BF16":
            raise ValueError("expected BF16 patch tensor")
        a = np.frombuffer(base64.b64decode(x["data"]), dtype="<u2")
        return torch.tensor((a.astype("<u4") << 16).view("<f4").reshape(x["shape"]))

    return tensor("weight").reshape(256, 48), tensor("bias")


def parents(index, cache, milestone):
    if milestone == 0:
        return sorted(cache.glob("*.npz"))
    quota = {100: (34, 33, 33), 300: (100, 100, 100), 1000: (334, 333, 333)}[milestone]
    groups = {family: [] for family in FAMILIES}
    seen = set()
    for shard in json.loads(index.read_bytes())["shards"]:
        for ep in shard["episodes"]:
            if ep["initial_hash"] in seen:
                raise ValueError("duplicate reset in published manifest")
            seen.add(ep["initial_hash"])
            if (
                ep["split"] == "train"
                and len(groups[ep["family"]]) < quota[FAMILIES.index(ep["family"])]
            ):
                if not (cache / (shard["sha256"] + ".json")).exists():
                    raise ValueError("verified cache is incomplete")
                groups[ep["family"]].append(cache / (str(ep["seed"]) + ".npz"))
    files = [f for group in groups.values() for f in group]
    if len(files) != milestone or len(set(files)) != milestone:
        raise ValueError("milestone is incomplete")
    return files


class Net(nn.Module):
    def __init__(self, mode, base):
        super().__init__()
        self.mode = mode
        self.register_buffer("weight", base[0])
        self.register_buffer("bias", base[1])
        self.down = nn.Parameter(torch.randn(4, 48) * 0.04)
        self.up = nn.Parameter(torch.zeros(256, 4))
        self.readout = nn.Linear(256, 8)
        width = 24 + {"flux": 720, "rgb": 270, "state": 0}[mode]
        self.one = nn.Linear(width, 128)
        self.two = nn.Linear(128, 96)
        self.out = nn.Linear(96, 42)

    def kernel(self):
        w = self.readout.weight
        return w @ (
            self.weight + self.up @ self.down
        ), w @ self.bias + self.readout.bias

    def forward(self, raw, ctx):
        if self.mode != "state":
            p = raw.float() / 127.5 - 1
            if self.mode == "flux":
                k, b = self.kernel()
                z = (p @ k.T + b).relu()
            else:
                z = p.reshape(*p.shape[:-1], 3, 16).mean(-1)
            z = z.reshape(len(p), 6, 3, 2, 5, 2, -1).mean((3, 5))
            z = torch.cat([z[:, :3], z[:, 3:] - z[:, :3]], dim=1)
            ctx = torch.cat([ctx, z.flatten(1)], dim=1)
        raw = self.out(self.two(self.one(ctx).relu()).relu()).reshape(-1, 6, 7)
        return torch.cat([raw[:, :, :6].tanh(), raw[:, :, 6:].sigmoid()], dim=-1)

    def export(self):
        k, b = self.kernel()
        data = dict(
            kernel=k,
            bias=b,
            lora_up=self.up,
            lora_down=self.down,
            readout_weight=self.readout.weight,
            readout_bias=self.readout.bias,
        )
        for key in ("one", "two", "out"):
            layer = getattr(self, key)
            data.update({key + "_w": layer.weight, key + "_b": layer.bias})
        return dict(
            mode=self.mode, **{k: v.detach().cpu().numpy() for k, v in data.items()}
        )


def train(files, stem, dest, epochs=14, device="cpu"):
    dest.mkdir(parents=True, exist_ok=False)
    imgs, contexts, acts = [], [], []
    for f in files:
        with np.load(f, allow_pickle=False) as a:
            imgs.append(a["images"])
            acts.append(a["action"])
            contexts.append(
                context(
                    a["state"],
                    a["frame"],
                    [FAMILIES.index(str(a["family"]))] * len(a["state"]),
                )
            )
    probe = imgs[0][:2].copy()
    raw = torch.from_numpy(patches(np.concatenate(imgs)).copy())
    del imgs
    ctx = torch.from_numpy(np.concatenate(contexts))
    y = torch.from_numpy(np.concatenate(acts))
    y[:, :, :6] /= 0.05
    if not torch.isfinite(y).all() or y.abs().max() > 1.0001:
        raise ValueError("invalid event labels")
    report = dict(
        parents=[int(p.stem) for p in files],
        parent_cache_sha256=[digest(p) for p in files],
        windows=len(y),
        device=device,
        torch=torch.__version__,
        epochs=epochs,
        stem_sha256=digest(stem),
        modes={},
    )
    for mode in MODES:
        run_device = device if mode == "flux" else "cpu"
        start = time.monotonic()
        torch.manual_seed(1729)
        model = Net(mode, tensors(stem)).to(run_device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0015)
        losses = []
        for epoch in range(epochs):
            total = 0.0
            for ids in torch.randperm(len(y)).split(128):
                pred = model(
                    raw[ids].to(run_device) if mode != "state" else None,
                    ctx[ids].to(run_device),
                )
                target = y[ids].to(run_device)
                loss = (pred[:, :, :6] - target[:, :, :6]).square().mean() + 0.5 * (
                    pred[:, :, 6] - target[:, :, 6]
                ).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.detach().item() * len(ids)
            losses.append(total / len(y))
        weights = model.export()
        with torch.no_grad():
            reference = (
                model(raw[:2].to(run_device), ctx[:2].to(run_device)).cpu().numpy()
            )
        reference[:, :, :6] *= 0.05
        parity = float(
            np.max(np.abs(reference - infer(weights, probe, ctx[:2].numpy())))
        )
        if parity > 0.0001:
            raise ValueError(f"training/runtime parity {parity}")
        file = dest / (mode + ".npz")
        np.savez_compressed(file, **weights)
        report["modes"][mode] = dict(
            seconds=time.monotonic() - start,
            device=run_device,
            fit_losses=losses,
            weights_sha256=digest(file),
            forward_max_error=parity,
            lora_update_l2=float(
                np.linalg.norm(weights["lora_up"] @ weights["lora_down"])
            ),
        )
        print(mode, len(files), len(y), losses[-1], flush=True)
    (dest / "fit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("index", "cache", "stem", "dest"):
        cli.add_argument(key, type=Path)
    cli.add_argument("milestone", type=int)
    cli.add_argument("--device", default="cpu")
    a = cli.parse_args()
    torch.set_num_threads(1)
    train(parents(a.index, a.cache, a.milestone), a.stem, a.dest, device=a.device)
