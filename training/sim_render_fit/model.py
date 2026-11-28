"""RGB-only per-pixel part scoring. No simulator, camera role or mask input."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch import nn

RADII = (2, 5, 12, 24)
INPUTS = 3 * (1 + len(RADII) + 8)


def features(rgb, locations=None):
    """RGB intensities, local contrast and directional contrast at two scales."""
    h, w, channels = rgb.shape
    if channels != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB")
    index = np.arange(h * w) if locations is None else locations
    y, x = np.divmod(index, w)
    raw = rgb[y, x].astype(np.float32)
    output = [raw / 127.5 - 1]
    image = Image.fromarray(rgb)
    for radius in RADII:
        blurred = np.asarray(image.filter(ImageFilter.BoxBlur(radius)))
        centre = blurred[y, x].astype(np.float32)
        output.append((raw - centre) / 64)
        if radius in (2, 5):
            shift = 3 * radius
            for dy, dx in ((0, shift), (0, -shift), (shift, 0), (-shift, 0)):
                neighbor = blurred[np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1)]
                output.append((centre - neighbor) / 64)
    return np.concatenate(output, axis=1)


def network():
    return nn.Sequential(
        nn.Linear(INPUTS, 48), nn.ReLU(), nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 1)
    )


def bin_ids(rgb):
    bins = rgb.astype(np.int32) // 16
    return bins[..., 0] * 256 + bins[..., 1] * 16 + bins[..., 2]


def load_model(path):
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return data["probabilities"]
    model = network()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.eval()


@torch.inference_mode()
def predict(model, rgb, prepared=None):
    if isinstance(model, np.ndarray):
        return model[bin_ids(rgb)] >= 0.5
    values = features(rgb) if prepared is None else prepared
    batches = torch.from_numpy(values).split(32768)
    logits = torch.cat([model(batch) for batch in batches]).numpy()
    return logits.reshape(rgb.shape[:2]) >= 0
