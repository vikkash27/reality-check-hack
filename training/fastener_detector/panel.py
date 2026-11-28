"""Immutable public-kit panels for the independent ML-03 detector experiment."""

from dataclasses import dataclass
import random

PACK_SHA = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
ADAPTIVE_SHA = "c11228afb56e525935cc41873a57bb8172a947c1"
CALIBRATION_SHA = "3aa6a607cc642162ffb4c6c0946070bb4abf1fed"
CAMERAS = ("wrist", "left", "right")
FAMILIES = ("bolt", "nut", "washer")
SPLITS = {
    "train": (7681100, 144, ("office", "workshop")),
    "dev": (7682100, 36, ("office", "workshop")),
    "final": (7683100, 48, ("industrial_bay", "real_cell")),
    "confirm": (7685100, 48, ("industrial_bay", "real_cell")),
}
B16, B24, B30 = "bolt_m16x50", "bolt_m24x70", "bolt_m30x100"
N24, N30, N36 = "nut_m24", "nut_m30", "nut_m36"
W20, W33 = "washer_m20", "washer_m33"
TRAIN_GROUPS = ((B16, N24, W33), (B24, N30, W33), (B30, N36, W33),
                (B16, N36, W20), (B24, N24, W20), (B30, N30, W20))
FINAL_GROUPS = ((B16, N30, W33, N30), (B24, N36, W20, B30), (B30, N24, W33, B24),
                (B16, N24, W20, W33), (B24, N30, W20, N36), (B30, N36, W20, W33))
CONFIRM_GROUPS = ((B16, N36, W33, B24), (B24, N24, W33, N30), (B30, N30, W33, N36),
                  (B16, N24, W20, N24), (B30, N24, W20, W33), (B24, N36, W33, N36))
FINISHES = {
    "neutral": None,
    "warm": ([.64, .52, .37], .38, .46),
    "dark": ([.35, .37, .40], .23, .30),
    "cool": ([.43, .51, .63], .31, .52),
    "bronze": ([.54, .34, .24], .42, .38),
    "graphite": ([.25, .27, .30], .19, .32),
}
POSITIONS = ((.867, -.095), (.685, -.286), (.480, -.345), (.823, -.385))
ALL_SEATS = ("tray", "hex_m24", "hex_m30", "hex_m36", "bore_m16", "bore_m24", "bore_m30")


@dataclass(frozen=True)
class Parent:
    seed: int
    room: str
    assets: tuple[str, ...]
    target_index: int
    poses: tuple[str, ...]
    finish: str
    parked_probe: bool


def panel(split):
    base, total, rooms = SPLITS[split]
    groups = {"final": FINAL_GROUPS, "confirm": CONFIRM_GROUPS}.get(split, TRAIN_GROUPS)
    finishes = ("neutral", "neutral", "bronze", "graphite") if split in {"final", "confirm"} else (
        "neutral", "neutral", "warm", "dark", "cool")
    for index in range(total):
        group = groups[index % len(groups)]
        repeat = index // len(groups)
        rng = random.Random(base + index)
        poses = []
        for j, asset in enumerate(group):
            choices = (("lying", "standing", "leaning") if asset.startswith("bolt") else
                       ("lying", "on_edge") if asset.startswith("nut") else ("lying",))
            poses.append(choices[(repeat+j+index) % len(choices)])
        if poses.count("leaning") > 1:
            poses[poses.index("leaning")] = "lying"
        yield Parent(base + index, rooms[(repeat+index) % len(rooms)], group, (repeat+index) % 3,
                     tuple(poses), rng.choice(finishes), (repeat+index) % 4 == 0)


def task(parent, retry):
    rng = random.Random(parent.seed + retry * 971827)
    locations = list(POSITIONS)
    rng.shuffle(locations)
    parts = []
    for index, (asset, pose) in enumerate(zip(parent.assets, parent.poses)):
        x, y = locations[index]
        parts.append(dict(id=f"p{index}", part=asset, spawn=dict(
            xy=[x + rng.uniform(-.023, .023), y + rng.uniform(-.018, .018)],
            jitter=[.007, .008], yaw_deg=rng.uniform(-180,180), yaw_jitter_deg=22, pose=pose,
        )))
    target = f"p{parent.target_index}"
    kind = parent.assets[parent.target_index].split("_")[0]
    return dict(task_id="fastener_detector", kind="tabletop", visibility="public",
                instructions=[f"Place the {kind} in the tray."], parts=parts,
                ordered=False, goals=[dict(part=target, seat="tray")],
                decoys=[dict(part=p["id"], not_in=list(ALL_SEATS)) for p in parts if p["id"] != target])
