"""Author only public-pack layouts. Variant labels and truth stay in the evaluator."""

DEVELOPMENT = [(7144101, "office"), (7144102, "real_cell")]
FRESH = [(7144201, "office"), (7144202, "workshop"),
         (7144203, "industrial_bay"), (7144204, "real_cell")]
PORTABILITY = [(7144251, "industrial_bay"), (7144252, "workshop")]
CONFIRMATION = range(7144300, 7144400)
PUBLIC = [(918164, "office", "bolt_to_tray"), (918166, "real_cell", "bolt_and_nut_to_fixture")]
SEATS = ["tray", "hex_m24", "hex_m30", "hex_m36", "bore_m16", "bore_m24", "bore_m30"]

NEAR = "Put the nut nearer the tray in the tray."
FAR = "Place the nut farther from the tray into the tray."


def fastener(name, kind, xy):
    return {"id": name, "part": kind, "spawn": {
        "xy": xy, "jitter": [.009, .010], "yaw_jitter_deg": 28, "pose": "lying",
    }}


def authored(layout, target, seat="tray"):
    # The two hex nuts have identical public meshes. A change of arrangement
    # swaps which named body starts near the fixture between adjacent parents.
    nearby_xy = ((.89, -.08), (.88, -.10), (.83, -.09), (.86, -.11))[layout]
    farther_xy = ((.69, -.25), (.70, -.30), (.72, -.29), (.67, -.23))[layout]
    sites = (farther_xy, nearby_xy) if layout % 2 == 0 else (nearby_xy, farther_xy)
    parts = [fastener("a", "nut_m30", sites[0]), fastener("b", "nut_m30", sites[1]),
             fastener("ring", "washer_m33", (.57, -.35))]
    nearby = "b" if layout % 2 == 0 else "a"
    return {
        "task_id": "camera_binding", "kind": "tabletop", "visibility": "public",
        "instructions": [NEAR if target == nearby else FAR], "parts": parts, "ordered": False,
        "goals": [{"part": target, "seat": seat}],
        "decoys": [{"part": row["id"], "not_in": SEATS} for row in parts if row["id"] != target],
    }


def scenarios(bank):
    rows = []
    for layout, (seed, room) in enumerate({
        "development": DEVELOPMENT, "fresh": FRESH, "portability": PORTABILITY,
    }[bank]):
        near = "b" if layout % 2 == 0 else "a"
        far = "b" if near == "a" else "a"
        rows.extend([
            (seed, room, "near", authored(layout, near), None, None),
            (seed, room, "far", authored(layout, far), None, None),
            (seed, room, "swap-text", authored(layout, near), FAR, None),
            (seed, room, "swap-goal", authored(layout, near), None, authored(layout, far)),
        ])
        if layout == 0:
            rows.append((seed, room, "wrong-seat", authored(layout, near), None,
                         authored(layout, near, "hex_m30")))
    if bank == "fresh":
        rows.extend((seed, room, task, task, None, None) for seed, room, task in PUBLIC)
    return rows
