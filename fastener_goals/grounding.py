"""Estimate source identities and goal fixture constraints from the public JPEGs."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from kinematics import TABLE_Z, on_plane
from tray import detect_tray
from vision import decode, fixture
from fixture import perception
from fixture.bolt_identity import footprint
from fixture.intent import PartSelector


@dataclass
class Candidate:
    kind: str
    size: int
    xy: np.ndarray
    length: float
    changed: float
    left_support: float
    error_px: float
    pixels: np.ndarray

    def summary(self):
        return dict(kind=self.kind, size=self.size, xy=self.xy.round(5).tolist(),
                    length_mm=round(1000 * self.length, 1), changed=round(self.changed, 3),
                    left_support=round(self.left_support, 3), error_px=round(self.error_px, 2))


@lru_cache(maxsize=1)
def models():
    """Public ISO outlines at each plausible tabletop orientation."""
    rows = []
    for kind, size, scale in [('bolt', 16, 1.), ('bolt', 24, 1.44), ('nut', 30, 1.)]:
        verts, _, _, heights = perception._templates(kind)
        rows.append((kind, size, verts[::3] * scale, TABLE_Z + (heights[::3] - TABLE_Z) * scale))
    angles = np.arange(24) * np.pi / 12
    ring = np.column_stack([.030 * np.cos(angles), .030 * np.sin(angles), np.zeros(24)])
    washer = np.vstack([ring + [0, 0, -.0025], ring + [0, 0, .0025]])
    rows.append(('washer', 33, washer[None], np.array([TABLE_Z + .0025])))
    return rows


def classify(pixels, camera, model_rows=None):
    # Compare silhouette widths in multiple directions. Translation is a nuisance
    # parameter. Projection retains foreshortening and fastener thickness.
    dirs = perception._DIRECTIONS[::2]
    uv = (pixels.min(0) + pixels.max(0)) / 2
    spans = np.ptp(pixels @ dirs.T, axis=0)
    best = None
    for kind, size, outlines, heights in (models() if model_rows is None else model_rows):
        centers = on_plane(uv, camera, heights)
        predicted = perception._project(outlines + centers[:, None], camera)
        widths = np.ptp(predicted @ dirs.T, axis=1)
        errors = np.abs(widths - spans).mean(1)
        idx = int(errors.argmin())
        if best is None or errors[idx] < best[0]:
            best = float(errors[idx]), kind, size, centers[idx, :2]
    return best


def _change(current, goal):
    return (current - goal).mean(2) > 19


def left_support(mask, xy):
    # The parked arm often obscures the low left camera. Treat this image as a
    # corroborating view only and allow for the public camera jitter.
    x = np.array([-.57209, .82018, -.00376])
    y = np.array([-.09034, -.05846, .99419])
    cam = np.array([1.0258, .3027, .0043]), np.column_stack([x, y, -np.cross(x, y)]), 180 / np.tan(np.deg2rad(54.9 / 2))
    u, v = np.rint(perception._project(np.r_[xy, TABLE_Z + .018], cam)).astype(int)
    patch = mask[max(0, v-15):max(0, v+16), max(0, u-15):max(0, u+16)]
    return float(patch.mean()) if patch.size else 0.


def inventory(obs, outlines=None):
    goal = obs['goal']
    camera = perception._side_camera(goal['right'], goal['wrist'])
    current = decode(obs['images']['right']).astype(np.int16)
    reference = decode(goal['right']).astype(np.int16)
    left = _change(decode(obs['images']['left']).astype(np.int16),
                   decode(goal['left']).astype(np.int16))
    neutral = (current.mean(2) > 110) & (np.ptp(current, axis=2) < 44)
    changed = _change(current, reference)
    candidates = []
    # Differencing can separate a leaning part from the fixture. The full mask
    # includes stationary decoys, which must participate in relative selectors.
    for mask in (neutral & changed, neutral & ~fixture(current)):
        for pixels in perception._components(mask, 48):
            points = on_plane(pixels, camera, TABLE_Z + .016)[:, :2]
            xy = points.mean(0)
            if not (.34 < xy[0] < 1.02 and -.64 < xy[1] < .28):
                continue
            width, length = footprint(points)
            if not (.011 < width < .10 and .024 < length < .16):
                continue
            error, kind, size, xy = classify(pixels, camera, outlines)
            if error > 4. or any(np.linalg.norm(row.xy - xy) < .024 for row in candidates):
                continue
            fraction = changed[pixels[:, 1], pixels[:, 0]].mean()
            candidates.append(Candidate(kind, size, xy, length, float(fraction),
                                        left_support(left, xy), error, pixels))
    return candidates, camera


def select(step, candidates, tray):
    choices = [c for c in candidates if c.kind == step.part.value]
    selector = step.selector
    absolute = {PartSelector.M16: 16, PartSelector.M24: 24, PartSelector.M30: 30}
    if selector in absolute:
        choices = [c for c in choices if c.size == absolute[selector]]
    elif selector in (PartSelector.SMALLER, PartSelector.LARGER) and choices:
        size = (min if selector == PartSelector.SMALLER else max)(c.size for c in choices)
        choices = [c for c in choices if c.size == size]
    elif selector in (PartSelector.NEARER_TRAY, PartSelector.FARTHER_TRAY) and choices:
        distances = [np.linalg.norm(c.xy - tray) for c in choices]
        target = (min if selector == PartSelector.NEARER_TRAY else max)(distances)
        choices = [c for c, d in zip(choices, distances) if abs(d - target) < .012]
    elif selector != PartSelector.NONE:
        return None
    moving = [c for c in choices if c.changed > .40]
    if len(moving) == 1:
        return moving[0]
    if len(moving) > 1:
        # A second tripod can resolve a right-view shadow/arm occlusion.
        corroborated = [c for c in moving if c.left_support > .15]
        if len(corroborated) == 1:
            return corroborated[0]
    return None


@dataclass
class Placement:
    kind: str
    seat: str
    part: dict
    source: Candidate
    target: np.ndarray
    yaw: float
    top: float


def ground(plan, obs):
    seats = perception.fixture_targets(obs)
    tray = detect_tray(None, None, goal_wrist=decode(obs['goal']['wrist']))
    if tray is None and seats is not None:
        from kit_choice import tray_from_registration
        tray = tray_from_registration(obs['goal']['wrist'])
    if seats is None or tray is None:
        return [], [], 'unobserved fixture'
    candidates, cam = inventory(obs)
    constraints = []
    for step in plan.steps:
        source = select(step, candidates, tray[0])
        if source is None:
            return [], candidates, 'unresolved ' + step.part.value
        kind, seat = step.part.value, step.seat.value
        if (kind, source.size, seat) == ('nut', 30, 'tray'):
            target, yaw = tray
            # Release over the low tray wall with clearance for the finger pads.
            top = TABLE_Z + .052
        elif (kind, source.size, seat) == ('nut', 30, 'hex_m30'):
            target, yaw, top = seats['pocket_xy'], seats['pocket_yaw'], seats['top_z']
        elif (kind, source.size, seat) == ('bolt', 16, 'bore_m16'):
            target, yaw, top = seats['hole_xy'], seats['fixture_yaw'], seats['top_z']
        else:
            return [], candidates, 'unsupported part size or destination'
        if any(c.source is source for c in constraints):
            return [], candidates, 'repeated source'
        pose = perception._fit(source.pixels, cam, kind, 'side', obs)
        constraints.append(Placement(kind, seat, pose, source, target, yaw, top))
    return constraints, candidates, None
