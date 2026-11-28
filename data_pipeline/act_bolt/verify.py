"""Read a published release from another sandbox with LeRobot 0.7 and ACT."""

import importlib.metadata
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .dataset import DecisionDataset
from .raw import ROLES, file_sha, require, starts


def smoke_act(row, horizon):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    inputs = {"observation.state": PolicyFeature(FeatureType.STATE, (7,))}
    inputs.update(
        {
            "observation.images." + r: PolicyFeature(FeatureType.VISUAL, (3, 360, 640))
            for r in ROLES
        }
    )
    config = ACTConfig(
        input_features=inputs,
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
        chunk_size=horizon,
        n_action_steps=4,
        pretrained_backbone_weights=None,
        dim_model=64,
        n_heads=4,
        n_encoder_layers=1,
        dim_feedforward=128,
        n_vae_encoder_layers=1,
        device="cpu",
    )
    torch.manual_seed(42)
    policy = ACTPolicy(config)
    with torch.no_grad():
        loss, _ = policy({k: v.unsqueeze(0) for k, v in row.items()})
    require(torch.isfinite(loss).item(), "ACT forward failed")
    return loss.item()


def verify(volume, revision):
    root = volume / "datasets/act-bolt-v1" / revision
    require(file_sha(root / "manifest.json") == revision, "Manifest digest mismatch")
    manifest = json.loads((root / "manifest.json").read_bytes())
    for name, sha in manifest["files"].items():
        require(file_sha(root / name) == sha, "Bad published file " + name)
    report = {
        "lerobot": importlib.metadata.version("lerobot"),
        "release": revision,
        "splits": {},
    }
    require(report["lerobot"] == "0.7.0", "Wrong reader version")
    for split in ("train", "validation"):
        data = DecisionDataset(root / "lerobot" / split, goals=True)
        parents = [p for p in manifest["parents"] if p["split"] == split]
        require(
            len(data) == sum(p["windows8"] for p in parents), "Window count mismatch"
        )
        sample_idx = 0
        probes = 0
        for p in parents:
            with (
                tarfile.open(root / p["raw"]) as tar,
                np.load(io.BytesIO(tar.extractfile("trajectory.npz").read())) as tr,
            ):
                eligible = starts(tr["call_step"], p["steps"], 8)
                # Check first and last complete chunk for every parent, with all 6 images.
                for local in sorted({0, len(eligible) - 1}):
                    t = eligible[local]
                    row = data[sample_idx + local]
                    np.testing.assert_array_equal(
                        row["action"], tr["action"][t : t + 8]
                    )
                    np.testing.assert_array_equal(
                        row["observation.state"], tr["state"][t]
                    )
                    for role in ROLES:
                        for tag, prefix in [(str(t), ""), ("goal", "goal_")]:
                            jpg = tar.extractfile(f"{tag}-{role}.jpg").read()
                            with Image.open(io.BytesIO(jpg)) as im:
                                pixels = np.asarray(im).transpose(2, 0, 1)
                            actual = row["observation.images." + prefix + role]
                            np.testing.assert_array_equal(
                                (actual.numpy() * 255).round().astype("uint8"),
                                pixels,
                            )
                    probes += 1
                    if split == "train" and probes == 1:
                        report["act_forward_loss"] = smoke_act(row, 8)
                sample_idx += len(eligible)
        report["splits"][split] = {
            "parents": len(parents),
            "steps": sum(p["steps"] for p in parents),
            "fresh_calls": sum(p["calls"] for p in parents),
            "windows8": len(data),
            "probes": probes,
        }
        print(split, report["splits"][split], flush=True)
    print("VERIFIED", json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    verify(Path(sys.argv[1]), sys.argv[2])
