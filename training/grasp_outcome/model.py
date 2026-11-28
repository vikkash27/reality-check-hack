"""CPU grasp classifier. Its feature interface accepts only public observations."""

import base64

import cv2
import numpy as np

NAMES = (
    "opening",
    "opening_change",
    "palm_rise",
    "right_visible",
    "source_present_pre",
    "source_present_post",
    "source_cleared",
    "wrist_neutral_post",
    "wrist_neutral_change",
    "wrist_change",
    "left_change",
)


def image(packet, group, role):
    jpg = np.frombuffer(base64.b64decode(packet[group][role]), dtype=np.uint8)
    return cv2.imdecode(jpg, cv2.IMREAD_COLOR)


def neutral_fraction(crop):
    return float(((np.ptp(crop, axis=2) < 30) & (crop.mean(axis=2) > 110)).mean())


def features(pre, post):
    from kinematics import TABLE_Z, right_camera

    a, b = pre["proprio"], post["proprio"]
    p, q = image(pre, "images", "right"), image(post, "images", "right")
    goal = image(post, "goal", "right")
    # Project the measured pre-close palm XY onto the source plane.
    eye, axes, focal = right_camera()
    local = (np.r_[a["ee_pos"][:2], TABLE_Z + 0.014] - eye) @ axes
    u, v = np.rint(local[:2] / local[2] * [focal, -focal] + [319.5, 179.5]).astype(int)
    roi = np.s_[max(0, v - 22) : max(0, v + 23), max(0, u - 28) : max(0, u + 29)]
    visible = float(np.ptp(q[::12, ::12].mean(axis=2)) >= 8)

    def present(im):
        crop = im[roi].astype(np.int16)
        if not crop.size:
            return 0.0
        residual = crop - goal[roi].astype(np.int16)
        return float(
            ((residual.mean(axis=2) > 24) & (np.ptp(crop, axis=2) < 55)).mean()
        )

    before, after = present(p), present(q) * visible
    w0, w1 = [image(obs, "images", "wrist")[95:265:2, 175:465:2] for obs in (pre, post)]
    l0, l1 = [image(obs, "images", "left")[::12, ::12] for obs in (pre, post)]

    def change(a, b):
        return np.abs(a.astype(np.int16) - b).mean() / 255.0

    return np.array(
        [
            b["gripper"],
            b["gripper"] - a["gripper"],
            b["ee_pos"][2] - a["ee_pos"][2],
            visible,
            before,
            after,
            (before - after) * visible,
            neutral_fraction(w1),
            neutral_fraction(w1) - neutral_fraction(w0),
            change(w0, w1),
            change(l0, l1),
        ]
    )


def fit(x, y):
    """Deterministic Newton solve of train-standardized ridge logistic regression."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if set(y) != {0.0, 1.0} or not np.isfinite(x).all():
        raise ValueError("Need finite inputs and both training classes")
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-6] = 1.0
    design = np.column_stack([np.ones(len(y)), (x - mean) / scale])
    coef = np.zeros(design.shape[1])
    penalty = np.diag([0.0, *np.ones(x.shape[1])])
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(design @ coef, -50, 50)))
        grad = design.T @ (p - y) + penalty @ coef
        hessian = design.T @ ((p * (1 - p))[:, None] * design) + penalty
        step = np.linalg.solve(hessian, grad)
        coef -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    return {"mean": mean.tolist(), "scale": scale.tolist(), "coef": coef.tolist()}


def probability(model, x):
    z = (np.asarray(x) - model["mean"]) / model["scale"]
    return float(
        1 / (1 + np.exp(-np.clip(model["coef"][0] + z @ model["coef"][1:], -50, 50)))
    )
