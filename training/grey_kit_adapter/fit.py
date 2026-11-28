"""Fit equal-parent continuous heads and verify the frozen pairs under one allocation."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from training.flux_goals import GOALS, STREAMS
from training.flux_pilot_step import UPSTREAM_REVISION
from training.grey_kit_adapter.model import Heading, feature, native, wire_batch
from training.grey_kit_adapter.prepare import sha, write
from training.modal_pilot import PINNED_FLUX_BASE_SHA


def fit(x, y, ids, parents, width):
    ix = [i for i, p in enumerate(ids) if p in parents]
    weights = torch.tensor([1 / ids.count(ids[i]) for i in ix])
    weights = weights / weights.sum()
    x, y = x[ix, :width], y[ix]
    torch.manual_seed(731)
    net = Heading(width)
    net.center.copy_((weights[:, None] * x).sum(0))
    net.scale.copy_(
        (weights[:, None] * (x - net.center).square()).sum(0).sqrt().clamp_min(0.001)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.01)
    initial = {k: v.clone().detach() for k, v in net.named_parameters()}
    losses = []
    for update in range(180):
        pred = net(x)
        loss = (weights * ((pred - y) / 0.025).square().mean(-1)).sum()
        opt.zero_grad()
        loss.backward()
        if update == 0:
            gradients = {k: float(v.grad.norm()) for k, v in net.named_parameters()}
        opt.step()
        if update in {0, 179}:
            losses.append(float(loss.detach()))
    changes = {
        k: float((v.detach() - initial[k]).norm()) for k, v in net.named_parameters()
    }
    assert all(
        np.isfinite(v) and v > 0 for v in [*gradients.values(), *changes.values()]
    )
    return net.eval(), {
        "loss": losses,
        "first_gradient_norms": gradients,
        "change_norms": changes,
        "parents": parents,
        "windows": len(ix),
        "trainable": sum(v.numel() for v in net.parameters()),
    }


def metrics(rows, targets, preds):
    per_parent = {}
    for p in sorted({r["parent"] for r in rows}):
        mask = np.array([r["parent"] == p for r in rows])
        actual = targets[mask]
        truth = actual.mean(1)
        pred = preds[mask]
        moving = np.linalg.norm(truth, axis=1) > 0.005
        a, b = pred[moving], truth[moving]
        norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        # A zero prediction has no direction. Report its cosine as zero by convention.
        cos = (a * b).sum(1) / np.maximum(norms, 1e-12)
        errors = np.abs(pred[:, None, :] - actual).mean(axis=(1, 2))
        per_parent[p] = {
            "windows": int(mask.sum()),
            "moving": int(moving.sum()),
            "mae": float(errors.mean()),
            "moving_mae": float(errors[moving].mean()) if moving.any() else None,
            "moving_cos": float(cos.mean()) if moving.any() else None,
        }
    macro = {
        k: float(np.mean([v[k] for v in per_parent.values() if v[k] is not None]))
        for k in ("mae", "moving_mae", "moving_cos")
    }
    return {"macro": macro, "per_parent": per_parent}


def rollout(case, arm, head, trunk, root):
    env = dict(
        os.environ,
        PYTHONPATH="/classical:/team:/current/engine:/opt/engine-deps",
        RC_WEIGHTS_DIR=str(root),
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        __EGL_VENDOR_LIBRARY_FILENAMES="/scratch/nvidia-egl.json",
        RC_SAFETY_STOP="measure",
    )
    args = [
        sys.executable,
        "-u",
        "-m",
        "training.grey_kit_adapter.engine",
        *map(str, case),
        arm,
    ]
    with subprocess.Popen(
        args, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as proc:
        result = None
        try:
            for line in proc.stdout:
                if not line.startswith("{"):
                    continue
                data = json.loads(line)
                if "result" in data:
                    result = data["result"]
                    break
                obs = data["observation"]
                with torch.inference_mode():
                    pred = head(
                        feature(trunk, wire_batch(obs), obs["step"], obs["instruction"])
                    )
                proc.stdin.write(json.dumps(pred.tolist()) + "\n")
                proc.stdin.flush()
        finally:
            if result is None:
                proc.kill()
        if proc.wait() or result is None:
            raise RuntimeError(f"Physical trial failed for {case} {arm}")
    return result


def main(inputs, out):
    torch.set_num_threads(2)
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    panel = json.loads((inputs / "panel.json").read_text())
    rows = panel["rows"]
    arrays = []
    for r in rows:
        path = inputs / r["file"]
        if sha(path) != r["sha256"]:
            raise ValueError("Window digest changed")
        with np.load(path, allow_pickle=False) as arr:
            arrays.append({k: arr[k] for k in (*STREAMS, "state", "action")})
    base = Path("/flux/models") / PINNED_FLUX_BASE_SHA
    trunk = native(base)
    load_s = time.monotonic() - start
    print("Native FLUX loaded", load_s, flush=True)
    assert not any(p.requires_grad for p in trunk.parameters())
    tick = time.monotonic()
    x = torch.stack(
        [feature(trunk, a, r["frame"], r["instruction"]) for r, a in zip(rows, arrays)]
    ).clone()
    valid = [i for i, r in enumerate(rows) if r["split"] == "validation"]
    vrows = [rows[i] for i in valid]
    vparents = panel["validation"]
    swaps, donors = [], []
    for i in valid:
        r = rows[i]
        donor = vparents[(vparents.index(r["parent"]) + 1) % len(vparents)]
        j = next(j for j in valid if rows[j]["parent"] == donor)
        swap = {**arrays[i], **{k: arrays[j][k] for k in GOALS}}
        donors.append(donor)
        swaps.append(feature(trunk, swap, r["frame"], r["instruction"]))
    swapped = torch.stack(swaps)
    encode_s = time.monotonic() - tick
    targets = np.stack([a["action"][:6, :6] for a in arrays])
    y = torch.from_numpy(targets.mean(1))
    ids = [r["parent"] for r in rows]
    nets, training, offline = {}, {}, {}
    for n in (2, 10, len(panel["train"])):
        parents = panel["train"][:n]
        for name, width in (("flux", 136), ("state", 8)):
            label = f"{name}{n}"
            net, training[label] = fit(x, y, ids, parents, width)
            path = out / f"{label}.safetensors"
            save_file(net.state_dict(), str(path))
            reload = Heading(width).eval()
            reload.load_state_dict(load_file(str(path)))
            with torch.no_grad():
                assert torch.equal(net(x), reload(x))
                pred = reload(x[valid]).numpy()
                offline[label] = metrics(vrows, targets[valid], pred)
                seen = [i for i, parent in enumerate(ids) if parent in parents]
                training[label]["fit_metrics"] = metrics(
                    [rows[i] for i in seen], targets[seen], reload(x[seen]).numpy()
                )
                if name == "flux":
                    alt = reload(swapped).numpy()
                    offline[label + "_shuffled"] = metrics(vrows, targets[valid], alt)
                    offline[label + "_shuffled"]["mean_abs_output_change_rad"] = float(
                        abs(alt - pred).mean()
                    )
            nets[label] = reload
    offline["hold"] = metrics(vrows, targets[valid], np.zeros_like(targets[valid, 0]))
    final = f"flux{len(panel['train'])}"
    snapshot = out / "snapshot"
    snapshot.mkdir()
    shutil.copyfile(out / (final + ".safetensors"), snapshot / "heading.safetensors")
    for name in ("config.json", "calibration.npz"):
        shutil.copyfile(Path("/calibration") / name, snapshot / name)
    recipe = {
        "base": base.name,
        "upstream": UPSTREAM_REVISION,
        "head_sha256": sha(snapshot / "heading.safetensors"),
        "dataset": panel["manifest_sha256"],
        "panel_sha256": sha(inputs / "panel.json"),
    }
    write(snapshot / "grey-kit.json", recipe)
    report = {
        "recipe": recipe,
        "training": training,
        "offline": offline,
        "rows": [(r["parent"], r["frame"], r["split"]) for r in rows],
        "shuffle_donors": donors,
        "native_load_s": load_s,
        "feature_s": encode_s,
        "device": torch.cuda.get_device_name(),
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
        "trainable_native_parameters": 0,
    }
    write(out / "report.json", report)
    print("Head and offline comparisons saved", time.monotonic() - start, flush=True)
    Path("/scratch/nvidia-egl.json").write_text(
        '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}'
    )
    gate = Path("/scratch/grey-kit-snapshot")
    gate.mkdir()
    (gate / base.name).symlink_to(base)
    for path in snapshot.iterdir():
        (gate / path.name).symlink_to(path)
    episodes = []
    for case in panel["physical"]:
        for arm in ("classical", final, "flux2"):
            row = rollout(case, arm, nets.get(arm), trunk, snapshot)
            same = [ep for ep in episodes if ep["seed"] == row["seed"]]
            if any(
                (ep["reset"], ep["observation_sha256"])
                != (row["reset"], row["observation_sha256"])
                for ep in same
            ):
                raise RuntimeError("Unmatched physical reset or initial perception")
            if arm != "classical" and not row["predictions"]:
                raise RuntimeError("Hybrid failed to exercise actual model")
            episodes.append(row)
            write(out / "episodes.json", episodes)
            print("Rollout", arm, row["seed"], row["success"], row["score"], flush=True)
    if time.monotonic() - start < 340:
        seen = ("bolt_to_tray", 861400, "office")
        for arm in (final, "flux2"):
            record = rollout(seen, arm, nets[arm], trunk, gate)
            record["split"] = "train"
            episodes.append(record)
            write(out / "episodes.json", episodes)
    # Replace this process to free the fitted trunk; the official script loads from the snapshot afresh.
    sys.stdout.flush()
    os.execv(
        sys.executable,
        [sys.executable, "-u", "/team/scripts/selftest.py", "--weights", str(gate)],
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
