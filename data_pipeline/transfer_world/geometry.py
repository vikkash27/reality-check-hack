"""Build the team tabletop overlay on the pack's assembled UR12e and Robotiq MjSpec."""

import math

from .catalog import COLORS


def build_model(scene, feasible, width, height):
    import mujoco as mj
    from rc_engine import cell, embodiment

    spec = embodiment.robot_spec()
    spec.body("base_link").pos = [0, 0, cell.BASE_Z]
    spec.visual.global_.offwidth = max(640, width)
    spec.visual.global_.offheight = max(480, height)
    spec.visual.quality.offsamples = 0
    world = spec.worldbody

    def geom(body, kind, pos, size, rgba, **options):
        body.add_geom(
            type=getattr(mj.mjtGeom, "mjGEOM_" + kind.upper()),
            pos=pos,
            size=list(size) + [0] * (3 - len(size)),
            rgba=rgba,
            density=500.0,
            friction=[1.1, 0.008, 0.0002],
            **options,
        )

    def box(body, pos, size, rgba):
        geom(body, "box", pos, size, rgba)

    # The base stands on a pedestal beside the top, as in the supplied cell.
    geom(
        world,
        "cylinder",
        [0.0, 0.0, cell.BASE_Z - 0.16],
        [0.085, 0.16],
        [0.30, 0.32, 0.34, 1],
        contype=0,
        conaffinity=0,
    )
    box(world, [0.0, 0.0, -0.53], [2.4, 2.4, 0.03], [0.31, 0.33, 0.34, 1])
    box(world, [0.64, 0, -0.04], [0.58, 0.64, 0.04], scene.table_tint)
    world.add_light(pos=[0.55, -0.60, 1.6], dir=[0, 0.3, -1], diffuse=[scene.brightness] * 3)
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    for i, (name, (xyz, axes, fovy)) in enumerate(cell.side_cameras().items()):
        pos = [v + j for v, j in zip(xyz, scene.camera_shift[i * 3 : i * 3 + 3])]
        world.add_camera(name=name, pos=pos, xyaxes=axes, fovy=fovy)
    for f in scene.fixtures:
        body = world.add_body(name=f.name, pos=[*f.xy, 0.0])
        hx, hy = f.half
        if f.kind in {"cup", "socket"}:
            # Inscribed facets preserve a genuine open cavity for contacts.
            r = hx
            geom(body, "cylinder", [0, 0, f.top / 2], [r + 0.005, f.top / 2], f.rgba)
            wall_h = 0.027 if f.kind == "cup" else 0.015
            for i in range(16):
                ang = 2 * math.pi * i / 16
                radius = r + 0.0025
                geom(
                    body,
                    "box",
                    [radius * math.cos(ang), radius * math.sin(ang), f.top + wall_h],
                    [0.0025, radius * math.tan(math.pi / 16) + 0.0005, wall_h],
                    f.rgba,
                    quat=[math.cos(ang / 2), 0, 0, math.sin(ang / 2)],
                )
        else:
            box(body, [0, 0, f.top / 2], [hx, hy, f.top / 2], f.rgba)
            if f.kind in {"channel", "bin"}:
                wall_h = 0.015 if f.kind == "channel" else 0.018
                for sign in (-1, 1):
                    box(body, [0, sign * (hy - 0.002), f.top + wall_h], [hx, 0.002, wall_h], f.rgba)
                    if f.kind == "bin":
                        box(body, [sign * (hx - 0.002), 0, f.top + wall_h], [0.002, hy, wall_h], f.rgba)
    for item in scene.items:
        pinned = not feasible and item.name == "item0"
        q = [math.cos(item.yaw / 2), 0.0, 0.0, math.sin(item.yaw / 2)]
        body = world.add_body(name=item.name, pos=item.position, quat=q, mocap=pinned)
        if not pinned:
            body.add_freejoint(name=item.name + "_free")
        s = item.scale
        h = item.half_height
        color = COLORS[item.color]
        if item.shape in {"block", "brick", "rod"}:
            hx, hy = {"block": (0.022, 0.022), "brick": (0.033, 0.019), "rod": (0.048, 0.011)}[
                item.shape
            ]
            box(body, [0, 0, 0], [s * hx, s * hy, h], color)
        elif item.shape in {"puck", "peg"}:
            radius = 0.026 if item.shape == "puck" else 0.013
            geom(body, "cylinder", [0, 0, 0], [radius * s, h], color)
        elif item.shape == "sphere":
            geom(body, "sphere", [0, 0, 0], [h], color)
        elif item.shape == "barbell":
            geom(
                body,
                "capsule",
                [0, 0, 0],
                [0.007 * s, 0.036 * s],
                color,
                quat=[0.70710678, 0, 0.70710678, 0],
            )
            for sign in (-1, 1):
                geom(body, "sphere", [sign * 0.036 * s, 0, 0], [h], color)
        elif item.shape == "cup":
            half = 0.030 * s
            wall = 0.003 * s
            box(body, [0, 0, -h + wall], [half, half, wall], color)
            for sign in (-1, 1):
                box(body, [sign * (half - wall), 0, wall], [wall, half, h - wall], color)
                box(body, [0, sign * (half - wall), wall], [half - 2 * wall, wall, h - wall], color)
        if pinned:
            # Visible black mounting plate; the part itself is a fixed mocap body.
            x, y, z = item.position
            geom(
                world,
                "cylinder",
                [x, y, z - h + 0.0005],
                [0.039 * s, 0.0015],
                [0.09, 0.09, 0.09, 1],
                contype=0,
                conaffinity=0,
            )
    return spec.compile()
