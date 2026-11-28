"""Seeded team transfer scenarios. Geometry dimensions and poses are in world metres."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

VERSION = "transfer-world-v1"
# Hold out both complete source families and the geometry of manipulated team parts.
FAMILIES = {
    "development": {
        "bin_drop": ("block", "brick", "puck"),
        "platform_place": ("block", "brick", "puck"),
        "wrong_bin_recovery": ("block", "puck"),
        "color_sort": ("block", "puck"),
        "ordered_pair": ("block", "brick"),
        "size_selection": ("block", "puck"),
        "rod_alignment": ("rod",),
        "occluded_retrieval": ("block", "brick"),
    },
    "validation": {
        "sphere_capture": ("sphere",),
        "peg_socket": ("peg",),
    },
    "final": {
        "stack_cups": ("cup",),
        "barbell_cradle": ("barbell",),
    },
}
PACK_TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
COLORS = {
    "red": (0.84, 0.12, 0.09, 1),
    "blue": (0.08, 0.37, 0.86, 1),
    "yellow": (0.96, 0.70, 0.10, 1),
    "green": (0.12, 0.63, 0.31, 1),
    "violet": (0.57, 0.24, 0.74, 1),
    "white": (0.84, 0.86, 0.84, 1),
}
HEIGHT = {
    "block": 0.022,
    "brick": 0.018,
    "puck": 0.013,
    "rod": 0.012,
    "sphere": 0.024,
    "peg": 0.030,
    "cup": 0.025,
    "barbell": 0.018,
}
TEAL = (0.16, 0.62, 0.65, 1)
GREY = (0.48, 0.48, 0.51, 1)


@dataclass(frozen=True)
class Case:
    case_id: str
    split: str
    family: str
    source: str
    seed: int
    feasible: bool
    shape: str


def cases() -> tuple[Case, ...]:
    out = []
    index = 0
    for split, families in FAMILIES.items():
        for family, shapes in families.items():
            for variant in range(24):
                seed = 60000 + index * 100 + variant
                out.append(
                    Case(
                        f"{family}-{seed}",
                        split,
                        family,
                        "team",
                        seed,
                        variant != 23,
                        shapes[variant % len(shapes)],
                    )
                )
            index += 1
    for index, family in enumerate(PACK_TASKS):
        for seed in range(64000 + index * 100, 64012 + index * 100):
            shape = (
                ("bolt_m30x100" if seed % 2 == 0 else "washer_m33")
                if index == 0
                else "bolt_m16x50+nut_m30"
            )
            out.append(Case(f"{family}-{seed}", "development", family, "pack", seed, True, shape))
    return tuple(out)


@dataclass(frozen=True)
class Item:
    name: str
    shape: str
    color: str
    position: tuple
    yaw: float
    scale: float = 1.0

    @property
    def half_height(self):
        return HEIGHT[self.shape] * self.scale


@dataclass(frozen=True)
class Fixture:
    name: str
    kind: str
    xy: tuple
    rgba: tuple
    top: float  # height of supporting surface
    half: tuple = (0.060, 0.060)


@dataclass(frozen=True)
class Goal:
    object: str
    target: tuple
    tolerance: float
    support: str
    yaw: float | None = None
    upright: bool = False


@dataclass
class Layout:
    items: list[Item]
    fixtures: list[Fixture]
    goals: list[Goal]
    ordered: bool
    instruction: str
    table_tint: tuple
    brightness: float
    camera_shift: tuple


def layout(c: Case) -> Layout:
    if c.source != "team":
        raise ValueError("pack scenes are populated by the supplied engine")
    r = random.Random(c.seed)
    family, shape = c.family, c.shape
    colors = r.sample(list(COLORS), 4)
    x = r.uniform(0.51, 0.61)
    a = (x, r.uniform(-0.19, -0.135))
    b = (x + 0.157, a[1] + r.uniform(-0.018, 0.018))
    t = (r.uniform(0.52, 0.59), r.uniform(0.055, 0.112))
    u = (t[0] + 0.173, t[1] + r.uniform(-0.012, 0.012))
    # Counterbalance starts and destinations independently, so a fixed side cannot solve matching.
    if family in {"color_sort", "ordered_pair", "size_selection"} and c.seed % 4 >= 2:
        a, b = b, a
    if family in {"color_sort", "ordered_pair"} and c.seed % 8 >= 4:
        t, u = u, t
    items, fixtures, goals = [], [], []

    def spawn(name, form, color, xy, *, scale=1.0, floor=0.0):
        item = Item(
            name, form, color, (*xy, floor + HEIGHT[form] * scale), r.uniform(-math.pi, math.pi), scale
        )
        items.append(item)
        return item

    def seat(
        item,
        name,
        kind,
        xy,
        *,
        rgba=TEAL,
        half=(0.060, 0.060),
        top=0.005,
        tol=0.024,
        yaw=None,
        upright=False,
    ):
        fixtures.append(Fixture(name, kind, xy, rgba, top, half))
        goals.append(Goal(item.name, (*xy, top + item.half_height), tol, name, yaw, upright))

    wrong = family == "wrong_bin_recovery"
    scale = 0.80 if family == "size_selection" else 1.0
    first = spawn("item0", shape, colors[0], a, scale=scale, floor=0.005 if wrong else 0.0)
    noun = f"{first.color} {shape}"
    if family in {"bin_drop", "wrong_bin_recovery", "occluded_retrieval"}:
        seat(first, "target", "bin", t)
        instruction = f"Put the {noun} into the teal bin."
        if wrong:
            fixtures.append(Fixture("wrong", "bin", a, GREY, 0.005))
            instruction = f"Retrieve the {noun} from the grey bin and place it in the teal bin."
        if family == "occluded_retrieval":
            # Screen between the right tripod and the target; leaves the overhead grasp free.
            fixtures.append(
                Fixture("screen", "screen", (a[0] + 0.065, a[1]), GREY, 0.12, (0.006, 0.048))
            )
            instruction = f"Pick up the {noun} beside the screen and place it in the teal bin."
    elif family == "platform_place":
        seat(first, "target", "platform", t, top=0.046)
        instruction = f"Place the {noun} on the raised teal platform."
    elif family in {"color_sort", "ordered_pair"}:
        second = spawn("item1", shape, colors[1], b)
        seat(first, "target0", "bin", t, rgba=COLORS[first.color])
        seat(second, "target1", "bin", u, rgba=COLORS[second.color])
        instruction = "Sort both pieces into the bins of their own colours."
        if family == "ordered_pair":
            if c.seed % 2:
                goals.reverse()
            by_name = {item.name: item for item in items}
            one, two = (by_name[g.object].color for g in goals)
            instruction = f"Place the {one} piece in its matching bin first, then the {two} piece in its matching bin."
    elif family == "size_selection":
        spawn("item1", shape, colors[0], b, scale=1.28)
        seat(first, "target", "bin", t)
        instruction = f"Move only the smaller {shape} to the teal bin."
    elif family in {"rod_alignment", "barbell_cradle"}:
        seat(first, "target", "channel", t, half=(0.074, 0.026), yaw=0.0, tol=0.014)
        instruction = f"Lay the {noun} lengthwise between the teal rails."
    elif family == "sphere_capture":
        seat(first, "target", "cup", t, half=(0.047, 0.047), tol=0.019)
        instruction = f"Drop the {noun} inside the round teal cup."
    elif family == "peg_socket":
        seat(first, "target", "socket", t, half=(0.022, 0.022), tol=0.007, upright=True)
        instruction = f"Insert the {noun} upright in the teal socket."
    elif family == "stack_cups":
        # The two thick-rimmed open cups have the same footprint, so one can rest rim-to-rim
        # (upper base on lower rim); the lower cup is loose and must remain on its marked pad.
        base = spawn("item1", shape, colors[1], t, scale=0.79, floor=0.005)
        fixtures.append(Fixture("pad", "platform", t, GREY, 0.005))
        goals.append(Goal(base.name, (*t, 0.005 + base.half_height), 0.015, "pad", upright=True))
        goals.append(
            Goal(
                first.name,
                (*t, 0.005 + 2 * base.half_height + first.half_height),
                0.010,
                base.name,
                upright=True,
            )
        )
        instruction = f"Stack the {noun} on the {base.color} cup. Keep the lower cup on its pad."
    else:
        raise ValueError(family)
    # Movable clutter is split-local too. Never add an indistinguishable target/decoy.
    if c.seed % 3 != 0:
        other = (r.uniform(0.76, 0.80), r.uniform(-0.26, -0.20))
        if any(math.dist(other, item.position[:2]) < 0.09 for item in items):
            other = (other[0], -0.30)
        spawn("clutter0", shape, colors[2], other, scale=0.70)
    tint = r.uniform(0.29, 0.52)
    return Layout(
        items,
        fixtures,
        goals,
        family == "ordered_pair",
        instruction,
        (tint, tint * 0.95, tint * 0.88, 1.0),
        r.uniform(0.62, 0.95),
        tuple(r.uniform(-0.012, 0.012) for _ in range(6)),
    )
