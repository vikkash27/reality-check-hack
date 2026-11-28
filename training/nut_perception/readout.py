"""Observation-only source/posture selection for the pinned grey-kit backbone."""
import base64
from dataclasses import replace
import hashlib
from pathlib import Path

import numpy as np


def image_key(jpeg):
    return hashlib.sha256(base64.b64decode(jpeg)).hexdigest()


class CachedMaps:
    """Exact native inference replay, indexed only by the JPEG's content digest."""
    def __init__(self, directory):
        self.directory = Path(directory)

    def __call__(self, jpeg):
        grid = np.load(self.directory / (image_key(jpeg) + ".npy"), allow_pickle=False)
        if grid.shape != (12, 20, 96) or not np.isfinite(grid).all():
            raise ValueError("invalid native spatial grid")
        return grid.astype(np.float32)


def sample(grid, uv):
    # Native patches are centered at (15.5 + 32*i, 15.5 + 32*j).
    uv = np.clip((uv - 15.5) / 32, [0, 0], [19, 11])
    lo = np.floor(uv).astype(int)
    hi = np.minimum(lo + 1, [19, 11])
    x, y = uv - lo
    return ((1-y) * ((1-x)*grid[lo[1], lo[0]] + x*grid[lo[1], hi[0]])
            + y * ((1-x)*grid[hi[1], lo[0]] + x*grid[hi[1], hi[0]]))


def features(obs, candidates, encode):
    current, goal = [encode(obs[group]["right"]) for group in ("images", "goal")]
    rows = []
    for candidate in candidates:
        center = candidate.pixels.mean(axis=0)
        vectors = []
        for offset in ((0, 0), (-16, 0), (16, 0), (0, -16), (0, 16)):
            c, g = sample(current, center + offset), sample(goal, center + offset)
            vectors.extend((c, c - g, np.abs(c - g)))
        rows.append(np.concatenate(vectors))
    return np.asarray(rows, dtype=np.float32)


class Head:
    """Separate regularized source and posture regressions for each requested size."""
    def __init__(self, archive):
        with np.load(archive, allow_pickle=False) as f:
            self.weights = dict(f)

    def predict(self, size, x):
        w = self.weights
        return ((x - w[f"mu{size}"]) / w[f"std{size}"]) @ w[f"w{size}"] + w[f"b{size}"]


def fit(x, y):
    # Solve in example space. Each target gets its own training subset.
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=float)
    mu, std = x.mean(0), np.maximum(x.std(0), .1)
    z = (x-mu)/std
    bias = y.mean()
    alpha = np.linalg.solve(z @ z.T + x.shape[1]*.2*np.eye(len(x)), y-bias)
    return mu, std, z.T @ alpha, bias


def scores(head, size, x):
    # Source and pose have different normalization since pose uses matched nuts.
    return tuple(head.predict(f"{size}_{field}", x) for field in ("source", "flat"))


def select(obs, selector, mode, head=None, encode=None):
    import kit_choice as kit
    from fixture import perception
    from fastener_goals import grounding

    size = int(selector[1:])
    origin_yaw = perception._fixture(obs["goal"]["wrist"])
    if origin_yaw is None:
        return [], [], "fixture unobserved"
    origin, yaw = origin_yaw
    inventory, camera = grounding.inventory(obs, outlines=kit.kit_models())
    if not inventory:
        return [], inventory, "no source proposal"
    if mode == "rgb":
        index = max(range(len(inventory)), key=lambda i: (
            inventory[i].changed, -abs(inventory[i].size - size)))
        flat = None
    else:
        x = features(obs, inventory, encode)
        if mode == "zero":
            x = np.zeros_like(x)
        rank, posture = scores(head, size, x)
        index = int(np.argmax(rank))
        flat = bool(posture[index] >= .5)
    source = replace(inventory[index], kind="nut", size=size)
    target = kit.pocket_evidence(obs, camera, origin, yaw, size)
    if target is None:
        return [], inventory, "goal pocket unconfirmed"
    pose = perception._fit(source.pixels, camera, "nut", "side", obs, nut_size=size)
    if flat is not None:
        pose["pose"] = "lying" if flat else "on_edge"
    placement = grounding.Placement("nut", f"hex_m{size}", pose, source, target,
                                    yaw + np.pi / 6, perception.TOP)
    return [placement], inventory, None


def install(mode, head=None, encode=None):
    import kit_choice as kit
    original = kit.nut_placement

    def route(obs, selector):
        if selector in ("m24", "m36"):
            return select(obs, selector, mode, head, encode)
        return original(obs, selector)
    kit.nut_placement = route
