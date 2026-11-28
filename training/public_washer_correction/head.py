"""Fixed ridge readout of one wrist frame and measured grasp state."""

import hashlib
import io
import json

import numpy as np
from PIL import Image

from .controller import bounded

FEATURES = {"flux": 3 * 5 * 96, "rgb": 12 * 20 * 3, "rgb_only": 12 * 20 * 3}
RIDGE = 0.12


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def visual(kind, sample, encode):
    if kind in ("rgb", "rgb_only"):
        with Image.open(io.BytesIO(sample["jpeg"])) as image:
            if image.size != (640, 360):
                raise ValueError("wrong wrist resolution")
            pooled = np.asarray(
                image.convert("RGB").resize((20, 12), Image.Resampling.BOX)
            )
    else:
        latent = encode(sample)
        if latent.shape != (12, 20, 96) or not np.isfinite(latent).all():
            raise ValueError("invalid native KinoVAE map")
        pooled = latent.astype(np.float64).reshape(3, 4, 5, 4, 96).mean(axis=(1, 3))
    return pooled.ravel().astype(np.float64)


def state(sample):
    return np.array(
        [sample["gripper"], np.cos(sample["heading"]), np.sin(sample["heading"])]
    )


class ReleaseOffsetRidge:
    def __init__(self, kind, mean, scale, coefficients, bias):
        if kind not in FEATURES:
            raise ValueError("unknown readout")
        self.kind, self.mean, self.scale = kind, mean, scale
        self.coefficients, self.bias = coefficients, bias
        n = FEATURES[kind] + 3
        if (
            mean.shape != (n,)
            or scale.shape != (n,)
            or coefficients.shape != (n, 2)
            or bias.shape != (2,)
            or np.min(scale) <= 0
            or not all(np.isfinite(a).all() for a in (mean, scale, coefficients, bias))
        ):
            raise ValueError("invalid readout tensors")

    @classmethod
    def fit(cls, kind, images, states, labels):
        x = np.concatenate([images, states], axis=1)
        n = images.shape[1]
        mean, scale = x.mean(axis=0), x.std(axis=0)
        # Equal per-channel visual variance, with a floor for nearly constant cells.
        scale[:n] = np.maximum(scale[:n], np.median(scale[:n]) * 0.1 + 1e-6) * np.sqrt(
            n
        )
        scale[n:] = np.maximum(scale[n:], 0.02) * 5
        x = (x - mean) / scale
        bias = labels.mean(axis=0)
        dual = np.linalg.solve(x @ x.T + RIDGE * np.eye(len(x)), labels - bias)
        return cls(kind, mean, scale, x.T @ dual, bias)

    def predict(self, image, measured):
        x = np.r_[image, measured]
        return bounded(((x - self.mean) / self.scale) @ self.coefficients + self.bias)

    def save(self, path):
        with path.open("xb") as f:
            np.savez_compressed(
                f,
                kind=self.kind,
                mean=self.mean,
                scale=self.scale,
                coefficients=self.coefficients,
                bias=self.bias,
            )

    @classmethod
    def load(cls, path, sha):
        if digest(path) != sha:
            raise ValueError("head digest mismatch")
        with np.load(path, allow_pickle=False) as z:
            return cls(
                str(z["kind"]), z["mean"], z["scale"], z["coefficients"], z["bias"]
            )


def cache(root):
    def encode(sample):
        if hashlib.sha256(sample["jpeg"]).hexdigest() != sample["sha256"]:
            raise ValueError("JPEG key mismatch")
        return np.load(root / "maps" / (sample["sha256"] + ".npy"), allow_pickle=False)

    return encode


def picker(head, mode, encode):
    def pick(sample):
        values = visual(head.kind, sample, encode)
        if mode == "zero":
            values = np.zeros_like(values)
        elif mode == "random":
            seed = int(sample["sha256"][:16], 16)
            values = np.random.default_rng(seed).normal(
                values.mean(), max(values.std(), 1e-6), values.shape
            )
        return head.predict(
            values, np.zeros(3) if head.kind == "rgb_only" else state(sample)
        )

    return pick


def load_picker(root, mode, encoder=None):
    meta = json.loads((root / "frozen.json").read_text())
    if mode == "train_mean":
        offset = np.mean(
            [p["target_local_m"] for p in meta["parents"] if "target_local_m" in p],
            axis=0,
        )
        return lambda sample: bounded(offset), {
            "cls": "TrainingMeanOffset",
            "offset": offset.tolist(),
        }
    kind = mode if mode in ("rgb", "rgb_only") else "flux"
    sha = meta["heads"][kind]
    head = ReleaseOffsetRidge.load(root / (kind + ".npz"), sha)
    if head.kind != kind:
        raise ValueError("head class input mismatch")
    return picker(head, mode, encoder if encoder is not None else cache(root)), dict(
        cls=type(head).__name__, kind=kind, sha256=sha, input=FEATURES[kind] + 3
    )
