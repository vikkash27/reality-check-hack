"""Train on immutable successful demonstrations, withholding the regression parent."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from spatial_policy import HORIZON, image_features, visual_input, words

PARTITIONS = ("original300", "new20", "reviewed")
MANIFEST_SHA = "33e9a45030675c5489d82d833f8c3aafcc561492d97b7867980471898bf06f9e"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(root, excluded):
    manifest = json.loads((root / "manifest.json").read_text())
    if digest(root / "manifest.json") != MANIFEST_SHA:
        raise ValueError("Unexpected data manifest")
    xs, ts, qs, ys, closes, masks, transitions, groups = [], [], [], [], [], [], [], set()
    near_without_reset = 0
    for name in PARTITIONS:
        info = manifest["partitions"][name]
        path = root / info["file"]
        if digest(path) != info["sha256"]:
            raise ValueError("Changed partition " + name)
        with np.load(path, allow_pickle=False) as z:
            images, state, action = z["images"], z["state"], z["action"]
            frame, group, seeds, texts = z["frame"], z["scene_group"], z["seed"], z["instruction"]
        if excluded & set(seeds.tolist()) or groups & set(group.tolist()):
            raise ValueError("Scene overlap")
        groups.update(group.tolist())
        now, goal = [], []
        for lo in range(0, len(state), 128):
            now.append(image_features(images[lo:lo + 128, :3]))
            goal.append(image_features(images[lo:lo + 128, 3:]))
        now, goal = np.concatenate(now), np.concatenate(goal)
        reset = now.copy()
        close_state = np.zeros_like(state[:, :6])
        before_close = np.zeros(len(state), dtype=bool)
        near_close = np.zeros(len(state), dtype=bool)
        for parent in np.unique(group):
            ix = np.flatnonzero(group == parent)
            first = ix[frame[ix].argmin()]
            # Training-only auxiliary label: measured joints at the first near-closed
            # gripper command. The fitted feature must locate it before the approach.
            grip_ix = ix[action[ix, 0, 6] <= .1]
            if len(grip_ix):
                grasp = grip_ix[frame[grip_ix].argmin()]
                mask = ix[frame[ix] <= frame[grasp]]
                close_state[mask] = state[grasp, :6]
                before_close[mask] = True
                near_close[ix] = np.abs(frame[ix] - frame[grasp]) <= 24
            if frame[first] == 0:
                reset[ix] = now[first]
            else:
                near_without_reset += len(ix)
        closes.append(close_state)
        masks.append(before_close)
        transitions.append(near_close)
        xs.append(visual_input(now, goal, reset))
        ts.append(np.stack([words(str(t)) for t in texts]))
        qs.append(state)
        ys.append(action[:, :HORIZON])
    return [np.concatenate(p) for p in (xs, ts, qs, ys, closes, masks, transitions)], len(groups), near_without_reset


class Network(nn.Module):
    def __init__(self, visual_dim):
        super().__init__()
        self.vision = nn.Linear(visual_dim, 144)
        self.fuse = nn.Linear(144 + 7 + 128, 256)
        self.hidden = nn.Linear(256, 192)
        self.action = nn.Linear(192, 7 * HORIZON)

    def forward(self, x, q, t):
        visual = self.vision(x)
        x = visual.relu()
        x = self.fuse(torch.cat([x, q, t], dim=1)).relu()
        return self.action(self.hidden(x).relu()).reshape(-1, HORIZON, 7), visual[:, :6]


def fit(args):
    torch.set_num_threads(3)
    torch.manual_seed(74124)
    start = time.monotonic()
    (v, txt, q, y, close, before_close, near_close), parents, missing = read(args.data, {7792101})
    vm, vs = v.mean(0), v.std(0).clip(.025)
    sm, ss = q.mean(0), q.std(0).clip(.05)
    close = (close - sm[:6]) / ss[:6]
    q = (q - sm) / ss
    v = np.clip((v - vm) / vs, -8, 8)
    v, txt, q, y = [torch.from_numpy(a.astype(np.float32)).to(args.device) for a in (v, txt, q, y)]
    joint_scale = torch.from_numpy(ss[:6]).to(args.device)
    transitions = torch.from_numpy(near_close).to(args.device)
    mask = torch.from_numpy(before_close).to(args.device)
    close = torch.from_numpy(close).to(args.device)
    model = Network(v.shape[1]).to(args.device)
    initial = sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0007)
    history = []
    for epoch in range(args.epochs):
        for idx in torch.randperm(len(q), device=args.device).split(128):
            sample = q[idx]
            target = y[idx]
            if args.state_jitter:
                # Proprioceptive deviations near the teacher state give a corrective
                # target over eight ticks. Cameras and gripper labels stay observed.
                noise = torch.randn_like(sample[:, :6]).clamp(-2, 2) * args.state_jitter
                sample = sample.clone()
                sample[:, :6] += noise / joint_scale
                target = target.clone()
                target[:, :, :6] = (target[:, :, :6] - noise[:, None] / 8).clamp(-.05, .05)
            pred, desired_close = model(v[idx], sample, txt[idx])
            if args.close_weight == 1:
                loss = F.smooth_l1_loss(pred[..., :6].tanh(), target[..., :6] / .05, beta=.10)
                loss += .12 * F.binary_cross_entropy_with_logits(pred[..., 6], target[..., 6])
            else:
                joints = F.smooth_l1_loss(pred[..., :6].tanh(), target[..., :6] / .05,
                                         beta=.10, reduction="none").mean((1, 2))
                grip = F.binary_cross_entropy_with_logits(pred[..., 6], target[..., 6], reduction="none").mean(1)
                importance = 1 + (args.close_weight - 1) * transitions[idx].float()
                loss = ((joints + .12 * grip) * importance).sum() / importance.sum()
            if args.grasp_auxiliary and mask[idx].any():
                loss += args.grasp_auxiliary * F.smooth_l1_loss(desired_close[mask[idx]], close[idx][mask[idx]])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        history.append(float(loss.detach().cpu()))
        if epoch % 5 == 0:
            print(epoch + 1, history[-1], flush=True)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    file = out / "weights.npz"
    np.savez_compressed(file, **{k: w.detach().cpu().numpy() for k, w in model.named_parameters()},
                        vm=vm, vs=vs, sm=sm, ss=ss)
    cfg = dict(format="spatial-motion-v1", sha256=digest(file))
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    evidence = dict(**cfg, initialization_sha256=initial, data_manifest_sha256=MANIFEST_SHA,
                    source_partitions=PARTITIONS, parents=parents, samples=len(q),
                    windows_with_no_reset=missing, grasp_auxiliary=args.grasp_auxiliary, state_jitter=args.state_jitter,
                    close_weight=args.close_weight, close_windows=int(near_close.sum()),
                    labelled_approach_windows=int(before_close.sum()), excluded_seeds=[7792101], epochs=args.epochs,
                    seconds=time.monotonic()-start, history=history, device=args.device)
    (out / "fit.json").write_text(json.dumps(evidence, indent=2))
    print(json.dumps(evidence), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--grasp-auxiliary", type=float, default=0.)
    parser.add_argument("--state-jitter", type=float, default=0.)
    parser.add_argument("--close-weight", type=float, default=1.)
    fit(parser.parse_args())
