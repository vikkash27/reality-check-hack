"""Frozen stock-geometry task specifications. All seed-bearing inputs stay with evaluation."""

FAMILIES = ("size", "order", "goal", "partial")
ROOMS = ("office", "workshop", "industrial_bay", "real_cell")
SEATS = ("bore_m16", "bore_m24", "bore_m30", "hex_m24", "hex_m30", "hex_m36", "tray")


def specification(parent, variant):
    family = parent["family"]
    flip = parent["index"] % 2
    poses = ["lying"] * 3
    if family == "size":
        sizes = ["bolt_m24x70", "bolt_m30x100", "washer_m16"]
        targets = [(flip, "tray")]
        wording = "longer" if flip else "shorter"
        instruction = f"Place the {wording} bolt in the tray. Leave the other pieces where they are."
    elif family == "order":
        sizes = ["bolt_m24x70", "nut_m24", "washer_m20"]
        poses = [
            "standing" if flip else "lying",
            "lying" if flip else "on_edge",
            "lying",
        ]
        targets = [(0, "bore_m24"), (1, "hex_m24")]
        words = [
            "insert the bolt into its matching hole",
            "seat the nut in its matching pocket",
        ]
        if flip:
            words.reverse()
            targets.reverse()
        instruction = f"First {words[0]}, then {words[1]}. Leave the washer in place."
    elif family == "goal":
        sizes = ["bolt_m24x70", "bolt_m16x50", "washer_m16"]
        targets = [(0, ("tray", "bore_m24")[variant])]
        instruction = "Move the larger bolt to the destination shown in the goal images. Leave everything else in place."
    elif family == "partial":
        sizes = ["bolt_m16x50", "nut_m36", "washer_m20"]
        targets = [(1, "hex_m36"), (0, "tray")]
        instruction = "Leave the seated nut in its pocket and put the bolt in the tray. Keep the washer in place."
    else:
        raise ValueError(family)
    ids = ["piece_a", "piece_b", "ring"]
    xy = parent["xy"]
    parts = [
        {
            "id": name,
            "part": kind,
            "spawn": {
                "xy": pos,
                "jitter": [0.008, 0.009],
                "yaw_jitter_deg": 28,
                "pose": pose,
            },
        }
        for name, kind, pos, pose in zip(ids, sizes, xy, poses)
    ]
    return {
        "task_id": "anonymous_tabletop",
        "kind": "tabletop",
        "visibility": "public",
        "instructions": [instruction],
        "parts": parts,
        "goals": [{"part": ids[i], "seat": s} for i, s in targets],
        "ordered": family == "order",
        "decoys": [
            {"part": name, "not_in": list(SEATS)}
            for i, name in enumerate(ids)
            if i not in dict(targets)
        ],
    }
