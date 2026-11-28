"""Run the pinned FLUX KinoVAE encoder on a Mac. Only its single-frame attention kernel is replaced."""

import argparse
import hashlib
import io
import json
import sys
import types
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

SOURCE_SHA = "5161f2bb96979bd436a429c59738679dbb17d638181cc713c847a981d768902a"
WEIGHT_SHA = "db1c3211548371cf42c7230d52b5a99df5072f246d6bdfdc8fee99208ef58f01"


@lru_cache(maxsize=8)
def neighbours(height, width, kh, kw, device):
    # NATTEN shifts the window at edges rather than padding with nonexistent keys.
    row = (torch.arange(height) - kh // 2).clamp(0, height - kh)[
        :, None
    ] + torch.arange(kh)
    col = (torch.arange(width) - kw // 2).clamp(0, width - kw)[:, None] + torch.arange(
        kw
    )
    return (
        (row[:, None, :, None] * width + col[None, :, None, :])
        .reshape(height, width, kh * kw)
        .to(device)
    )


def attention2d(q, k, v, kernel_size, attention_kwargs=None):
    batch, h, w, heads, d = q.shape
    kh, kw = kernel_size
    indices = neighbours(h, w, kh, kw, q.device)
    flat_k = k.reshape(batch, h * w, heads, d)
    flat_v = v.reshape(batch, h * w, heads, d)
    rows = []
    for start in range(0, h, 8):
        idx = indices[start : start + 8]
        local_k = flat_k[:, idx]
        dots = (q[:, start : start + 8].unsqueeze(3) * local_k).sum(-1)
        probs = torch.softmax(dots.float() * d**-0.5, dim=3).to(v.dtype)
        rows.append((probs.unsqueeze(-1) * flat_v[:, idx]).sum(3))
    return torch.cat(rows, dim=1)


class Encoder:
    def __init__(self, weights, source, device="mps"):
        self.device = device
        source = Path(source)
        code = source.read_bytes()
        if hashlib.sha256(code).hexdigest() != SOURCE_SHA:
            raise ValueError("unexpected FLUX architecture")
        # Import the read-only upstream architecture without installing the CUDA extension on macOS.
        module = types.ModuleType("washer_flux_video_vae")
        module.__package__ = "flux_action.models"
        sys.modules[module.__name__] = module
        import_line = b"from natten.functional import na2d, na3d"
        assert code.count(import_line) == 1
        module.na2d = attention2d
        exec(
            compile(code.replace(import_line, b""), str(source), "exec"),
            module.__dict__,
        )
        module._natten_backends[5] = "flex-fna"
        params = module.ViTNormInferenceParams()
        with torch.device("meta"):
            self.net = module.EncoderSwin3D(
                2 * params.z_dim,
                params.patch_size,
                params.embed_dim,
                params.enc_depths,
                params.temporal,
                params.num_heads,
                params.window_size,
                causal=params.enc_causal,
                qk_norm=params.qk_norm,
                patch_norm=params.patch_norm,
            )
        weights = Path(weights) / "video_vae.safetensors"
        with weights.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHT_SHA:
                raise ValueError("unexpected FLUX weights")
        with safe_open(weights, framework="pt") as f:
            prefix = "model.encoder."
            self.net.load_state_dict(
                {
                    k.removeprefix(prefix): f.get_tensor(k)
                    for k in f.keys()
                    if k.startswith(prefix)
                },
                strict=True,
                assign=True,
            )
            self.mean = f.get_tensor("model.z_normalizer.running_mean").float().numpy()
            self.var = f.get_tensor("model.z_normalizer.running_var").float().numpy()
        self.net = self.net.to(device, dtype=torch.bfloat16).eval()

    @torch.inference_mode()
    def batch(self, frames):
        results = []
        for jpg in frames:
            with Image.open(io.BytesIO(jpg)) as im:
                rgb = np.asarray(im.convert("RGB"))
            if rgb.shape != (360, 640, 3):
                raise ValueError("incorrect schema 3 wrist image")
            x = torch.from_numpy(
                np.pad(rgb, ((0, 24), (0, 0), (0, 0)), mode="edge")
            ).permute(2, 0, 1)[None]
            x = (x.float() / 127.5 - 1).to(self.device, dtype=torch.bfloat16)
            z = (
                self.net(x[:, :, None])[0, :96, 0]
                .permute(1, 2, 0)
                .float()
                .cpu()
                .numpy()
            )
            normalized = (z - self.mean) / np.sqrt(self.var)
            if normalized.shape != (12, 20, 96) or not np.isfinite(normalized).all():
                raise ValueError("bad native embedding")
            results.append(normalized.astype(np.float16))
        return results


def extract(root, source):
    import time

    model = Encoder(root / "native", source)
    maps = root / "maps"
    maps.mkdir(exist_ok=True)
    # The prospect is encoded by the actual HTTP call after fitting.
    probe = json.loads((root / "scripted/923101/result.json").read_text())[
        "observation"
    ]["sha256"]
    for p in sorted((root / "gpu-input/rgb").glob("*.jpg")):
        target = maps / (p.stem + ".npy")
        if p.stem == probe or target.exists():
            continue
        t = time.monotonic()
        values = model.batch([p.read_bytes()])[0]
        with target.open("xb") as out:
            np.save(out, values, allow_pickle=False)
        print(p.stem, round(time.monotonic() - t, 3), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("source", type=Path)
    a = cli.parse_args()
    extract(a.root, a.source)
