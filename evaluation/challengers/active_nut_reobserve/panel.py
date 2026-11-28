"""Public-kit layouts declared before implementing the active observation overlay."""
from evaluation.challengers.day2_camera_binding.panel import (
    FAR, NEAR, PUBLIC, SEATS, fastener, scenarios,
)

# Each tuple is seed, room, near XY, far XY, near pose, far pose, near model,
# far model and the third object's model. The new banks use disjoint parents.
DEVELOPMENT = (
    (7152101, "office", (.88, -.11), (.68, -.24), "lying", "lying", 30, 30, "washer_m33"),
    (7152102, "industrial_bay", (.86, -.09), (.72, -.30), "on_edge", "lying", 30, 30, "washer_m33"),
    (7152103, "workshop", (.83, -.15), (.64, -.27), "lying", "on_edge", 30, 30, "bolt_m16x50"),
    (7152104, "real_cell", (.91, -.10), (.72, -.28), "lying", "lying", 24, 30, "washer_m33"),
)

CONFIRMATION = (
    (7152291, "workshop", (.87, -.13), (.67, -.31), "lying", "lying", 30, 30, "bolt_m16x50"),
    (7152292, "real_cell", (.85, -.12), (.70, -.28), "on_edge", "lying", 30, 30, "washer_m33"),
    (7152293, "industrial_bay", (.90, -.11), (.71, -.27), "lying", "on_edge", 30, 30, "washer_m16"),
    (7152294, "office", (.84, -.16), (.67, -.27), "lying", "lying", 24, 36, "bolt_m16x50"),
    (7152295, "industrial_bay", (.89, -.17), (.71, -.31), "lying", "lying", 30, 24, "washer_m33"),
    (7152296, "workshop", (.84, -.10), (.65, -.25), "lying", "lying", 36, 30, "washer_m16"),
)


def task(spec, target, goal_seat="tray"):
    _, _, near, far, near_pose, far_pose, near_size, far_size, decoy = spec
    parts = [fastener("a", f"nut_m{near_size}", near), fastener("b", f"nut_m{far_size}", far),
             fastener("ring", decoy, (.57, -.38))]
    parts[0]["spawn"]["pose"] = near_pose
    parts[1]["spawn"]["pose"] = far_pose
    return dict(task_id="active_observation", kind="tabletop", visibility="public",
                instructions=[NEAR if target == "a" else FAR], parts=parts, ordered=False,
                goals=[dict(part=target, seat=goal_seat)],
                decoys=[dict(part=p["id"], not_in=SEATS) for p in parts if p["id"] != target])


def bank(name):
    if name == "regression":
        return [
            *[r for r in scenarios("fresh") if r[:3] == (7144204, "real_cell", "far")],
            *[r for r in scenarios("portability") if r[:3] == (7144251, "industrial_bay", "near")],
        ]
    specs = DEVELOPMENT if name == "development" else CONFIRMATION
    result = []
    for spec in specs:
        seed, room = spec[:2]
        result += [(seed, room, "near", task(spec, "a"), None, None),
                   (seed, room, "far", task(spec, "b"), None, None)]
    first, second = specs[:2]
    result += [(first[0], first[1], "swap-text", task(first, "a"), FAR, None),
               (first[0], first[1], "swap-goal", task(first, "a"), None, task(first, "b")),
               (second[0], second[1], "wrong-seat", task(second, "a"), None,
                task(second, "a", "hex_m30")),
               (first[0], first[1], "right-unavailable", task(first, "a"), None, None)]
    if name == "confirmation":
        result += [(seed, room, label, label, None, None) for seed, room, label in PUBLIC]
    return result
