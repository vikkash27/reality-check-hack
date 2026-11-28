"""Fit direct action chunks from audited successful simulated windows."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from .model import DirectPolicy, load_policy, tokenize


def load_data(root, partitions, device):
    manifest = json.loads((root / "manifest.json").read_text())
    arrays = {k: [] for k in ("images", "state", "action", "tokens")}
    groups, phases, sources, digests = [], [], [], {}
    for name in partitions:
        part = manifest["partitions"][name]
        path = root / part["file"]
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != part["sha256"]:
            raise ValueError(f"Changed data {path}")
        meta_path = root / part["row_metadata"]
        digests[name] = [digest, sha256(meta_path.read_bytes()).hexdigest()]
        meta = json.loads(meta_path.read_text())
        with np.load(path, allow_pickle=False) as z:
            for key in ("images", "state", "action"):
                arrays[key].append(z[key])
            texts = z["instruction"].tolist()
            group = z["scene_group"].tolist()
            if list(zip(group, texts, z["frame"].tolist())) != [(r["scene_group"], r["instruction"], r["frame"]) for r in meta]:
                raise ValueError("Row metadata misaligned")
            if set(groups).intersection(group):
                raise ValueError("Partitions overlap")
            groups.extend(group)
            dictionary = {t: tokenize(t) for t in set(texts)}
            arrays["tokens"].append(np.array([dictionary[t] for t in texts], dtype=np.int64))
            phases.extend(r["sampling_phase"] for r in meta)
            sources.extend([name] * len(group))
    batch = {k: torch.from_numpy(np.concatenate(v)).to(device) for k, v in arrays.items()}
    return batch, np.array(groups), np.array(phases), np.array(sources), digests


def error(pred, target):
    return F.smooth_l1_loss(pred[..., :6] / .05, target[..., :6] / .05, beta=.1) + F.binary_cross_entropy(pred[..., 6], target[..., 6])


def fit(root, out, partitions, steps, batch_size, seed, device):
    start = time.monotonic()
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)
    torch.set_float32_matmul_precision("high")
    data, groups, phases, sources, digests = load_data(root, partitions, device)
    hardware = torch.cuda.get_device_name() if device == "cuda" else device
    n = len(groups)

    def initialize():
        torch.manual_seed(seed)
        model = DirectPolicy().to(device)
        with torch.no_grad():
            # Shared control-arm normalisation makes the paired intervention data-only.
            base = data["state"][:11271]
            model.state_mean.copy_(base.mean(0))
            model.state_scale.copy_(base.std(0).clamp_min(.05))
        return model

    def forward(model, ids):
        ids = torch.as_tensor(ids, device=device)
        return error(model(data["images"][ids], data["tokens"][ids], data["state"][ids]), data["action"][ids])

    probe = initialize()
    probe_opt = torch.optim.AdamW(probe.parameters(), lr=.002, fused=(device == "cuda"))
    probe_ids = np.linspace(0, n - 1, 12, dtype=int)
    first = float(forward(probe, probe_ids).detach())
    for _ in range(65):
        probe_opt.zero_grad(set_to_none=True)
        loss = forward(probe, probe_ids)
        loss.backward()
        probe_opt.step()
    last = float(forward(probe, probe_ids).detach())
    print(json.dumps(dict(event="wiring", initial=first, final=last, gpu=hardware)), flush=True)
    if not last < first * .75:
        raise RuntimeError("Wiring probe failed")
    del probe, probe_opt
    model = initialize()
    init_hash = sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
    opt = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.001, fused=(device == "cuda"))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00015)
    # Half a batch cycles through all windows. Half is sampled uniformly across observed phase bins.
    strata = [np.flatnonzero(phases == p) for p in sorted(set(phases))]
    perm = np_rng.permutation(n)
    cursor = 0
    seen = np.zeros(n, dtype=int)
    logs = []
    out.mkdir(parents=True, exist_ok=False)
    train_start = time.monotonic()
    for step in range(1, steps + 1):
        uniform = []
        while len(uniform) < batch_size // 2:
            take = min(batch_size // 2 - len(uniform), n - cursor)
            uniform.extend(perm[cursor:cursor + take])
            cursor += take
            if cursor == n:
                perm = np_rng.permutation(n)
                cursor = 0
        extra = [np_rng.choice(strata[s]) for s in np_rng.integers(len(strata), size=batch_size - len(uniform))]
        ids = np.array(uniform + extra)
        np.add.at(seen, ids, 1)
        opt.zero_grad(set_to_none=True)
        loss = forward(model, ids)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step()
        scheduler.step()
        if step == 1 or step % 200 == 0 or step == steps:
            record = dict(step=step, loss=float(loss.detach()), elapsed=time.monotonic() - train_start)
            print(json.dumps(record), flush=True)
            logs.append(record)
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()
    seconds = time.monotonic() - train_start
    weights = out / "model.pt"
    torch.save({"format": "pure-vla-1", "model": model.state_dict()}, weights)
    loaded = load_policy(weights, device)
    x, t, s = (data[k][:1] for k in ("images", "tokens", "state"))
    with torch.no_grad():
        pred = model(x, t, s)
        torch.testing.assert_close(loaded(x, t, s), pred, atol=0, rtol=0)
        novel = torch.tensor([tokenize("Carry the loose threaded piece into the receptacle.")], device=device)
        text_change = float((loaded(x, novel, s) - pred).abs().max())
        alternative = x.clone()
        alternative[:, 3:] = data["images"][-1:, 3:]
        goal_change = float((loaded(alternative, t, s) - pred).abs().max())
    used = seen > 0
    report = dict(format="pure-vla-1", model_sha256=sha256(weights.read_bytes()).hexdigest(),
                  initial_parameter_sha256=init_hash, seed=seed, steps=steps, batch=batch_size,
                  gpu=hardware, torch=str(torch.__version__), cuda=torch.version.cuda,
                  params=sum(p.numel() for p in model.parameters()), precision="fp32 with TF32 matmul" if device == "cuda" else "fp32",
                  peak_gpu_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None, samples_per_second=steps * batch_size / seconds,
                  fit_seconds=seconds, worker_seconds=time.monotonic() - start,
                  seen_windows=int(used.sum()), seen_groups=len(set(groups[used])), digests=digests,
                  window_sources=dict(Counter(sources[used])), phase_population=dict(Counter(phases[used])),
                  sampled_by_phase={p: int(seen[phases == p].sum()) for p in sorted(set(phases))},
                  smoke_overfit=[first, last], offline_exact_reload=True, logs=logs,
                  novel_text_max_command_change=text_change, cross_scene_goal_max_command_change=goal_change)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--parts", nargs="+", required=True)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--seed", type=int, default=78211)
    p.add_argument("--device", choices=["cuda", "mps", "cpu"], default="cuda")
    args = p.parse_args()
    fit(args.root, args.output, args.parts, args.steps, args.batch, args.seed, args.device)
