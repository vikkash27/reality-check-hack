"""Small supervised RBF classifier on public RGB and measured gripper/palm position."""
import numpy as np

VIEWS = ("wrist", "left", "right")
SKILLS = ("continue", "retry", "reobserve", "safe_hold")
FEATURES = ("opening", "palm_z", "wrist_live", "left_live", "right_live",
            "left_retained", "right_retained", "left_cleared", "right_cleared")
# Units are opening fraction, metres, and dimensionless image fractions.
SCALE = np.array([.18, .055, 1., 1., 1., 1., 1., 1., 1.])


def source_pixels(start, goal):
    """Cache bright neutral pixels on the tabletop that differ from the goal."""
    start, goal = start.astype(np.int16), goal.astype(np.int16)
    mask = (np.mean(start - goal, axis=2) > 20) & (np.ptp(start, axis=2) < 55)
    mask[:120] = False
    xy = np.nonzero(mask)
    return xy, start[xy], goal[xy]


def features(current, sources, opening, palm_z):
    live = [float(np.ptp(current[v][::8, ::8].mean(2)) >= 8) for v in VIEWS]
    retained, cleared = [], []
    for view, visible in zip(VIEWS[1:], live[1:]):
        xy, start, goal = sources[view]
        a = b = 0.
        if visible and len(start) >= 30:
            rgb = current[view][xy].astype(np.int16)
            ds = np.abs(rgb - start).mean(1)
            dg = np.abs(rgb - goal).mean(1)
            a = float(np.mean((ds < 28) & (ds + 10 < dg)))
            b = float(np.mean((dg < 28) & (dg + 10 < ds)))
        retained.append(a)
        cleared.append(b)
    return np.array([opening, palm_z, *live, *retained, *cleared])


def kernel(a, b):
    diff = (np.asarray(a)[:, None, :] - np.asarray(b)[None, :, :]) / SCALE
    return np.exp(-np.square(diff).sum(2) / 2)


def fit(x, labels):
    x = np.asarray(x)
    y = np.eye(len(SKILLS))[[SKILLS.index(label) for label in labels]]
    weights = np.linalg.solve(kernel(x, x) + .025 * np.eye(len(x)), y)
    return dict(features=list(FEATURES), skills=list(SKILLS), support=x.tolist(),
                coefficients=weights.tolist())


def predict(model, x):
    scores = kernel(x[None, :], model["support"]) @ model["coefficients"]
    return SKILLS[int(np.argmax(scores))]


def geometric(x, looked):
    opening, _, wrist, left, right, ls, rs, _, _ = x
    if opening > .17:
        return "continue"
    if left and right and min(ls, rs) >= .63:
        return "retry"
    if looked and wrist and max(ls, rs) >= .63:
        return "retry"
    return "safe_hold" if looked else "reobserve"
