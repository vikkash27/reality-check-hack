"""Measure a jaw-held M16 against the coloured fixture during the wrist turn."""

import numpy as np
from kinematics import wrist_camera
from vision import decode


def tip_estimate(image):
    if image is None or image.shape != (360, 640, 3):
        return None
    # In the top-down wrist view the held shank is between the jaws.
    # Require grey-to-cyan transitions on both sides and an uncovered cap.
    crop = image[109:195, 310:370].astype(float)
    b, g, r = np.moveaxis(crop, -1, 0)
    chroma = np.minimum(b - r, g - r)
    widths, rows, right_edges = [], [], []
    cap_rows = []
    for v, values in enumerate(chroma):
        grey = np.flatnonzero(values < 27)
        if grey.size == 0:
            continue
        # A contour crossing the crop edge or two distinct dark objects is
        # ambiguous. Angled shadows are allowed if they remain cyan.
        if np.any(np.diff(grey) != 1):
            continue
        lo, hi = grey[0], grey[-1]
        if lo < 3 or hi > len(values) - 4 or not 7 <= hi - lo <= 30:
            continue
        left_bg = np.median(values[lo - 3 : lo])
        right_bg = np.median(values[hi + 1 : hi + 4])
        if min(left_bg, right_bg) < 48:
            continue
        cap_rows.append(v + 109)
        if hi - lo < 15:
            continue
        # Linear colour mixture at each antialiased silhouette boundary.
        left = np.interp(left_bg / 2, [values[lo], values[lo - 1]], [lo, lo - 1])
        right = np.interp(right_bg / 2, [values[hi], values[hi + 1]], [hi, hi + 1])
        widths.append(right - left)
        rows.append(v + 109)
        right_edges.append(right + 310)
    if len(rows) < 15:
        return None
    # A clean cap starts under a cyan patch, before the long parallel flanks.
    top = cap_rows[0] - 109
    if top < 3 or np.min(np.median(chroma[top - 3 : top, 21:38], axis=0)) < 42:
        return None
    cap = cap_rows[0] + 2.0
    rows = np.array(rows)
    right_edges = np.array(right_edges)
    good = (
        (rows >= cap + 3)
        & (rows <= cap + 30)
        & (np.abs(widths - np.median(widths)) < 1.6)
    )
    if good.sum() < 10:
        return None
    # For each right silhouette ray the shank centre lies one thread radius
    # inside the tangent in the palm YZ plane. The jaws constrain centre Y.
    eye, axes, focal = wrist_camera(
        {"ee_quat": [1.0, 0.0, 0.0, 0.0], "ee_pos": np.zeros(3)}
    )
    rays = (
        np.stack(
            [
                (right_edges[good] - 319.5) / focal,
                (179.5 - rows[good]) / focal,
                np.ones(good.sum()),
            ],
            axis=-1,
        )
        @ axes.T
    )
    slope = rays[:, 1] / rays[:, 2]
    y = 0.00065
    z = eye[2] + (y - eye[1] - 0.0081 * np.sqrt(1 + slope**2)) / slope
    # Pixel quantisation has larger metric error in a deep grasp. Require
    # the central 80 percent of flank samples to agree there.
    deep = np.median(z) > 0.146
    spread = np.diff(np.quantile(z, [0.1, 0.9]))[0] if deep else np.ptp(z)
    if spread > 0.013:
        return None
    depth = float(np.median(z))
    cap_ray = axes @ [0.0, (179.5 - cap) / focal, 1.0]
    x = eye[0] + cap_ray[0] * (depth - eye[2]) / cap_ray[2]
    return np.array([x, y, depth])


def update(skill, obs):
    """Latch once after two consistent views, before descent into the bore."""
    age = obs["step"] - skill.stage_step
    if skill.stage != "pivot" or age > 30 or hasattr(skill, "measured_tip"):
        return
    if not 0.10 < obs["proprio"]["gripper"] < 0.34:
        return
    sample = tip_estimate(decode(obs["images"]["wrist"]))
    if (
        sample is None
        or not (0.099 < sample[2] < 0.120 or 0.146 < sample[2] < 0.168)
        or not -0.078 < sample[0] < -0.038
    ):
        return
    previous = getattr(skill, "tip_sample", None)
    skill.tip_sample = sample
    if previous is not None and np.max(np.abs(previous - sample)) <= 0.004:
        skill.measured_tip = np.clip(
            (previous + sample) / 2,
            [-0.072, 0.0, 0.105],
            [-0.038, 0.002, 0.153 if sample[2] > 0.14 else 0.120],
        )
