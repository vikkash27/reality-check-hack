"""Preregistered disjoint parent layouts and public-kit variants (ML-03)."""

from random import Random

SPLITS = {
    "train": (7614100, 12, ("office", "workshop")),
    "dev": (7614200, 6, ("workshop", "office")),
    "final": (7614300, 12, ("industrial_bay", "real_cell")),
}
BOLT_LENGTH = {16: 50, 24: 70, 30: 100}
SEATS = ("tray", "hex_m24", "hex_m30", "hex_m36", "bore_m16", "bore_m24", "bore_m30")
SEAT_WORDS = {
    "tray": "the catch tray",
    **{f"hex_m{size}": f"the M{size} hex pocket" for size in (24, 30, 36)},
    **{f"bore_m{size}": f"the M{size} round bolt hole" for size in (16, 24, 30)},
}


def parent_cases(split):
    first, count, rooms = SPLITS[split]
    for index in range(count):
        seed = first + index
        rng = Random(seed)
        family = ("twins", "nut_size", "bolt_size")[index % 3]
        kind = "bolt" if family == "bolt_size" else "nut"
        sizes = {
            "twins": (30, 30),
            "nut_size": (30, 36) if split == "final" else (24, 30),
            "bolt_size": (24, 30) if split == "final" else (16, 24),
        }[family]
        near = (.86 + rng.uniform(-.026, .027), -.096 + rng.uniform(-.018, .012))
        far = (.68 + rng.uniform(-.041, .041), -.29 + rng.uniform(-.027, .031))
        near_index = (index // 3) % 2
        positions = (near, far) if near_index == 0 else (far, near)
        parts = []
        for j, (name, size, xy) in enumerate(zip(("a", "b"), sizes, positions)):
            pose = ("standing" if (index + j) % 3 == 0 else "lying") if kind == "bolt" else "lying"
            part_id = f"{kind}_m{size}"
            if kind == "bolt":
                part_id += f"x{BOLT_LENGTH[size]}"
            parts.append({"id": name, "part": part_id, "spawn": {
                "xy": xy, "jitter": [.008, .012], "yaw_deg": rng.uniform(-180, 180),
                "yaw_jitter_deg": 27, "pose": pose,
            }})
        parts.append({"id": "decoy", "part": "washer_m33", "spawn": {
            "xy": [.49 + rng.uniform(-.015, .015), -.374 + rng.uniform(-.012, .012)],
            "yaw_deg": rng.uniform(-180, 180), "pose": "lying",
        }})
        selectors = ("nearer", "farther") if near_index == 0 else ("farther", "nearer")
        if family != "twins":
            selectors = ("smaller", "larger")
        source_a = "a" if (index // 6 + index % 3) % 2 == 0 else "b"
        source_b = "b" if source_a == "a" else "a"
        a_size = sizes["ab".index(source_a)]
        a_seat = f"{'hex' if kind == 'nut' else 'bore'}_m{a_size}"
        positives = [(source_a, a_seat), (source_b, "tray"), (source_a, "tray")]
        records = []
        for i, (part, seat) in enumerate(positives):
            selector = selectors["ab".index(part)]
            if selector in ("nearer", "farther"):
                noun = f"the metal nut {selector} {'to' if selector == 'nearer' else 'from'} the tray"
            else:
                noun = f"the physically {selector} metal {kind}"
            verb = ("Place", "Put", "Move")[(index + i) % 3]
            records.append(dict(id=f"{seed}-{i}", instruction=f"{verb} {noun} into {SEAT_WORDS[seat]}.",
                                kind=kind, selector=selector, source_prompt=noun,
                                seat_prompt=f"the metal {kind} already placed in or on {SEAT_WORDS[seat]}",
                                requested_seat=seat, goal_index=i, expected=[part, seat]))
        text_from, goal_from = (0, 1) if index % 2 == 0 else (2, 0)
        records.append({**records[text_from], "id": f"{seed}-3", "goal_index": goal_from,
                        "expected": None, "swap": "both" if index % 2 == 0 else "seat"})
        yield dict(seed=seed, room=rooms[(index // 3 + index % 3) % len(rooms)], family=family,
                   parts=parts, positives=positives, records=records)


def task_for(parent, goal_index):
    part, seat = parent["positives"][goal_index]
    return {
        "task_id": "moondream_grounding", "kind": "tabletop", "visibility": "public",
        "instructions": [parent["records"][goal_index]["instruction"]],
        "parts": parent["parts"], "ordered": False,
        "goals": [{"part": part, "seat": seat}],
        "decoys": [{"part": p["id"], "not_in": list(SEATS)} for p in parent["parts"] if p["id"] != part],
    }
