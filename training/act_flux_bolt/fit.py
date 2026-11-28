import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from training.act_bolt.fit import dataset, dump, evaluate
from training.act_bolt.model import ARCH, sha
from training.act_bolt.spec import BATCH, CHECKPOINTS, HORIZON, SEED, UPDATES

from .model import Inputs, build, restore
from .spec import BASE, DATA, ROLES, RUN


def fit():
    torch.manual_seed(SEED)
    cache = RUN / "cache"
    root = RUN / "fit"
    ready = json.loads((cache / "complete.json").read_bytes())
    if ready["source"] != DATA or ready["base"] != BASE:
        raise ValueError("Cache identity mismatch")
    for name, value in ready["files"].items():
        if sha(cache / name) != value:
            raise ValueError("Feature cache mismatch")
        base = Path("/volume/runs/act-bolt/prep02a/windows") / name
        with np.load(base) as reference, np.load(cache / name) as hybrid:
            for key in ("state", "action", "seeds", "frames"):
                np.testing.assert_array_equal(reference[key], hybrid[key])
    root.mkdir(exist_ok=False)
    parents = json.loads(Path("/team/training/act_bolt/parents.json").read_bytes())
    train, val = [dataset(cache / k, parents[k]) for k in ("train", "validation")]
    if (len(train["state"]), len(val["state"])) != (3942, 161):
        raise ValueError("Window count mismatch")
    stats = {}
    for key in ("state", "action"):
        flat = train[key].reshape(-1, 7)
        stats[key + "_mean"] = flat.mean(0).tolist()
        stats[key + "_std"] = flat.std(0, unbiased=False).clamp_min(0.001).tolist()
    reference_root = Path("/volume/runs/act-bolt/standalone01a/step-10000")
    if (
        sha(reference_root / "model.safetensors")
        != "520a842a76111cd40dc9ce1745bc9d41564c8865caf3153bcf307ca6ffc16443"
    ):
        raise ValueError("Wrong plain ACT checkpoint")
    reference_stats = json.loads((reference_root / "export.json").read_bytes())["stats"]
    for key, values in stats.items():
        np.testing.assert_allclose(values, reference_stats[key], rtol=1e-6, atol=1e-7)
    inputs = Inputs(stats, "cuda")
    model = build("cuda")
    optimizer = torch.optim.AdamW(
        model.get_optim_params(),
        lr=ARCH["optimizer_lr"],
        weight_decay=ARCH["optimizer_weight_decay"],
        fused=True,
    )
    order = torch.empty(0, dtype=torch.long, device="cuda")
    scores = []
    start = time.monotonic()
    info = {
        "untrained": evaluate(model, inputs, val),
        "train_windows": 3942,
        "validation_windows": 161,
        "data": DATA,
        "cache_sha256": sha(cache / "complete.json"),
        "gpu": torch.cuda.get_device_name(),
        "parameters": sum(p.numel() for p in model.parameters()),
        "torch": torch.__version__,
    }
    dump(root / "run.json", info)
    best = None
    losses = []
    for step in range(1, UPDATES + 1):
        if len(order) < BATCH:
            order = torch.cat(
                (order, torch.randperm(len(train["state"]), device="cuda"))
            )
        i, order = order[:BATCH], order[BATCH:]
        batch = inputs.batch(train["images"][i], train["state"][i])
        batch["action"] = (train["action"][i] - inputs.action_mean) / inputs.action_std
        batch["action_is_pad"] = torch.zeros(
            (BATCH, HORIZON), device="cuda", dtype=torch.bool
        )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = model(batch)
        loss.backward()
        if step == 1:
            names = [
                "model.encoder_img_feat_input_proj.weight",
                "model.encoder_robot_state_input_proj.weight",
                "model.action_head.weight",
            ]
            params = {k: model.get_parameter(k) for k in names}
            first = {k: p.detach().clone() for k, p in params.items()}
            grads = {k: float(p.grad.norm()) for k, p in params.items()}
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
        if step == 1:
            delta = {
                k: float((p.detach() - first[k]).norm()) for k, p in params.items()
            }
            if not all(
                x > 0 and math.isfinite(x) for x in [*grads.values(), *delta.values()]
            ):
                raise ValueError("Missing ACT gradient/update")
            info.update(gradient_norms=grads, update_norms=delta)
            dump(root / "run.json", info)
        if step in CHECKPOINTS:
            metrics = evaluate(model, inputs, val)
            dest = root / f"step-{step:05d}"
            dest.mkdir()
            save_file(model.state_dict(), str(dest / "model.safetensors"))
            record = {
                "step": step,
                "stats": stats,
                "arch": ARCH,
                "model_sha256": sha(dest / "model.safetensors"),
                "data": DATA,
                "validation": metrics,
            }
            dump(dest / "export.json", record)
            scores.append(
                {
                    "step": step,
                    "validation": metrics,
                    "mean_loss": np.mean(losses),
                    "seconds": time.monotonic() - start,
                    "sha": record["model_sha256"],
                }
            )
            losses.clear()
            if best is None or metrics["score"] < best["validation"]["score"]:
                best = scores[-1]
            dump(root / "progress.json", {"history": scores, "best": best})
            print(
                "CHECKPOINT",
                step,
                metrics["score"],
                round(time.monotonic() - start),
                flush=True,
            )
    winner = root / f"step-{best['step']:05d}"
    model, inputs = restore(winner)
    with torch.inference_mode():
        x, state = val["images"], val["state"]
        mean = train["images"].float().mean(0)
        np.save(winner / "train_mean.npy", mean.cpu().numpy())
        changes = {}
        for variant in ("zero", "mean", "swap_views", "swap_samples"):
            different = {
                "zero": lambda t: torch.zeros_like(t),
                "mean": lambda t: mean.expand_as(t),
                "swap_views": lambda t: t.flip(1),
                "swap_samples": lambda t: t.roll(1, 0),
            }[variant]
            effects = []
            for i in torch.arange(len(x), device="cuda").split(BATCH):
                y = inputs.predict(model, inputs.batch(x[i], state[i]))
                altered = inputs.predict(model, inputs.batch(different(x[i]), state[i]))
                effects.append((y[:, :4] - altered[:, :4]).abs())
            d = torch.cat(effects)
            changes[variant] = {
                "joint_mae_rad": float(d[:, :, :6].mean()),
                "gripper_mae": float(d[:, :, 6].mean()),
                "maximum": float(d.max()),
            }
            if not changes[variant]["maximum"] > 0:
                raise ValueError("ACT insensitive to " + variant)
    dump(
        root / "selection.json",
        {
            "best": best,
            "changes": changes,
            "elapsed": time.monotonic() - start,
            "peak": torch.cuda.max_memory_allocated(),
        },
    )
    package_and_check(winner)


def package_and_check(winner):
    from .encoder import SpatialEncoder
    from .participant import Participant

    sys.path.insert(0, "/team/scripts")
    from selftest import sample_observation

    for name in ("inventory.json", "video_vae.safetensors"):
        shutil.copyfile(Path("/volume/models") / BASE / name, winner / name)
    shutil.copytree("/team/calibration", winner / "geometry")
    encoder = SpatialEncoder(winner)
    cache = RUN / "cache"
    live = (
        encoder.batch([(cache / (r + ".jpg")).read_bytes() for r in ROLES])
        .cpu()
        .numpy()
    )
    cached = np.load(cache / "parity.npy")
    np.testing.assert_array_equal(live, cached)
    del encoder
    torch.cuda.empty_cache()
    from .package import pack

    archive = winner.parent / "participant.zip"
    files = pack("/team", archive)
    dump(winner.parent / "participant-files.json", files)
    with tempfile.TemporaryDirectory() as copy:
        with zipfile.ZipFile(archive) as src:
            src.extractall(copy)
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-m",
                "rc_runtime",
                "--selfcheck",
                "--submission",
                copy,
            ],
            env={**os.environ, "RC_WEIGHTS_DIR": str(winner)},
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        (winner / "loader-selfcheck.txt").write_text(result.stdout + result.stderr)
        result.check_returncode()
        for name in ("scripts", "examples"):
            shutil.copytree(Path("/team") / name, Path(copy) / name)
        checked = subprocess.run(
            [
                sys.executable,
                str(Path(copy) / "scripts/selftest.py"),
                "--weights",
                str(winner),
            ],
            cwd=copy,
            env={**os.environ, "PYTHONPATH": copy},
            check=False,
            capture_output=True,
            text=True,
            timeout=240,
        )
        (winner / "selftest.txt").write_text(checked.stdout + checked.stderr)
        if checked.returncode or not checked.stdout.strip().endswith("ALL PASS"):
            raise RuntimeError((checked.stdout + checked.stderr)[-2500:])
    os.environ["RC_WEIGHTS_DIR"] = str(winner)
    t = time.monotonic()
    policy = Participant()
    policy.load()
    torch.cuda.synchronize()
    startup = time.monotonic() - t
    packet = sample_observation()
    timings = []
    for j in range(51):
        # Fresh episode prevents the wrapper's legitimate same-step retry cache from masking inference.
        t = time.monotonic()
        policy.act(dict(packet, episode_id=str(j)))
        timings.append(time.monotonic() - t)
    dump(
        winner / "runtime.json",
        {
            "startup_s": startup,
            "reset_call_ms_p50_p95_p99": (
                1000 * np.percentile(timings[1:], [50, 95, 99])
            ).tolist(),
            "selftest": (winner / "selftest.txt").read_text().strip().splitlines()[-1],
            "cache_live_max_error": float(np.abs(live - cached).max()),
            "snapshot_files": {
                str(p.relative_to(winner)): sha(p)
                for p in winner.rglob("*")
                if p.is_file()
            },
        },
    )


if __name__ == "__main__":
    fit()
