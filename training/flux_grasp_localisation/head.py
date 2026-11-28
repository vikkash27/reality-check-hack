"""Three local token detectors vote for one grasp point using public camera geometry."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


def centres(height, width):
    # Native tokens are 32 px across. The small ACT input is uniformly resized.
    pitch = 640 / width
    xy = np.indices((height, width))[::-1].transpose(1, 2, 0)
    return ((xy + 0.5) * pitch - 0.5).astype("f")


def rgb_grid(jpeg):
    import io

    from PIL import Image

    with Image.open(io.BytesIO(jpeg)) as img:
        pixels = np.asarray(img.convert("RGB"))
    if pixels.shape != (360, 640, 3):
        raise ValueError("Expected 640 x 360 RGB")
    image = Image.fromarray(np.pad(pixels, ((0, 24), (0, 0), (0, 0)), mode="edge"))
    pooled = np.asarray(image.resize((160, 48), Image.Resampling.BOX))
    return (
        pooled.reshape(12, 4, 20, 8, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(12, 20, 96)
        .astype("f")
        / 255
    )


@dataclass
class Detector:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    refined: np.ndarray

    @classmethod
    def fit(cls, grids, coords):
        _n, h, w, c = grids.shape
        pitch = 640 / w
        delta = (coords[:, None, None, :] - centres(h, w)) / pitch
        delta = np.nan_to_num(delta, nan=1000).reshape(-1, 2)
        d2 = (delta**2).sum(axis=1)
        positive = d2 <= 1.0
        if positive.sum() < 3:
            raise ValueError("Insufficient in-view training points")
        x = grids.reshape(-1, c).astype("d")
        mean = x.mean(0)
        scale = np.maximum(x.std(0), 0.01)
        design = np.column_stack(((x - mean) / scale, np.ones(len(x))))
        # Ridge with total positive and background weights balanced.
        y = np.exp(-d2 / 0.65)
        weights = 1 + positive * (len(x) / positive.sum())

        def solve(features, target, weights):
            cross = features.T * weights
            lhs = cross @ features
            reg = 0.025 * weights.sum() * np.eye(lhs.shape[0])
            reg[-1, -1] = 0
            return np.linalg.solve(lhs + reg, cross @ target)

        scores = solve(design, y, weights)
        offsets = solve(
            design[positive], delta[positive], np.maximum(0.05, y[positive])
        )
        return cls(mean, scale, scores, offsets)

    def heat(self, grid):
        import cv2

        h, w, c = grid.shape
        features = (grid.reshape(-1, c) - self.mean) / self.scale
        logits = features @ self.coefficients[:-1] + self.coefficients[-1]
        shifts = np.clip(features @ self.refined[:-1] + self.refined[-1], -1, 1)
        positions = centres(h, w).reshape(-1, 2) + (640 / w) * shifts
        # Preserve sub-token votes on a 4 px canvas. Votes outside the camera are discarded.
        heat = np.zeros((90, 160), dtype="f")
        cells = np.rint((positions - 1.5) / 4).astype(int)
        inside = (
            (cells[:, 0] >= 0)
            & (cells[:, 0] < 160)
            & (cells[:, 1] >= 0)
            & (cells[:, 1] < 90)
        )
        strength = np.exp(np.clip(10 * (logits - logits.max()), -40, 0))
        np.add.at(heat, (cells[inside, 1], cells[inside, 0]), strength[inside])
        heat = cv2.GaussianBlur(heat, (0, 0), max(1.5, 640 / w / 16))
        prob = heat / max(float(heat.max()), 1e-12)
        v, u = np.unravel_index(int(np.argmax(prob)), prob.shape)
        return prob, [4 * u + 1.5, 4 * v + 1.5]


@lru_cache(maxsize=1)
def workspace():
    axes = (
        np.arange(0.30, 0.951, 0.007),
        np.arange(-0.70, -0.03, 0.007),
        np.arange(0.012, 0.125, 0.010) - 0.187,
    )
    return (
        np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3).astype("f")
    )


def projection(points, camera):
    eye, axes, focal = camera
    xyz = (points - eye) @ axes
    depth = xyz[:, 2]
    uv = xyz[:, :2] / np.where(abs(depth[:, None]) > 1e-8, depth[:, None], 1e-8) * [
        focal,
        -focal,
    ] + [319.5, 179.5]
    cells = np.rint((uv - 1.5) / 4).astype(int)
    inside = (
        (depth > 0)
        & (cells[:, 0] >= 0)
        & (cells[:, 0] < 160)
        & (cells[:, 1] >= 0)
        & (cells[:, 1] < 90)
    )
    return cells.clip([0, 0], [159, 89]), inside


@lru_cache(maxsize=1)
def fixed_cameras():
    # Nominal values from the public pack's cell.json; episode jitter is unknown.
    from kinematics import right_camera

    x = np.array([-0.57209, 0.82018, -0.00376])
    y = np.array([-0.09034, -0.05846, 0.99419])
    left = (
        np.array([1.0258, 0.3027, 0.0043]),
        np.column_stack((x, y, -np.cross(x, y))),
        180 / np.tan(np.deg2rad(54.9 / 2)),
    )
    return left, right_camera()


@lru_cache(maxsize=1)
def fixed_projections():
    return tuple(projection(workspace(), c) for c in fixed_cameras())


def locate(detectors, grids, ee, quat):
    from kinematics import wrist_camera

    cloud = workspace()
    wrist = wrist_camera({"ee_pos": np.asarray(ee), "ee_quat": quat})
    projection_maps = (projection(cloud, wrist), *fixed_projections())
    scores = np.zeros(len(cloud))
    peaks = []
    for detector, grid, (cells, inside) in zip(
        detectors, grids, projection_maps, strict=True
    ):
        heat, peak = detector.heat(grid)
        peaks.append(peak)
        # An occluded camera can cast a weak vote. All visible views count equally.
        evidence = np.zeros(len(cloud))
        evidence[inside] = heat[cells[inside, 1], cells[inside, 0]]
        scores += np.log(0.12 + evidence)
    point = cloud[scores.argmax()]
    return (point[:2] - np.asarray(ee)[:2]) * 1000, np.array(peaks)
