"""Construct new training variants only from measured positions of authorised parents."""

import json
from hashlib import sha256

FIT = "44cd49f53f5df8d9b8c60f8ce98f0068f1bad2579652d1c04216bc347a37b24b"
INDEX = "93b720d0cc71f576fad4442547696b8a7b518069af3d94b7c849f4c26633d660"
SEATS = ["tray", "hex_m24", "hex_m30", "hex_m36", "bore_m16", "bore_m24", "bore_m30"]
# Fresh, deliberately distinct authored source placements, unrelated to the training ledger.
DEV = [
    (1240367201, "workshop", [[0.79, -0.16], [0.69, -0.34], [0.59, -0.20]]),
    (1240367202, "office", [[0.73, -0.32], [0.83, -0.12], [0.60, -0.39]]),
    (1240367203, "real_cell", [[0.82, -0.21], [0.72, -0.39], [0.60, -0.28]]),
    (1240367204, "industrial_bay", [[0.76, -0.32], [0.86, -0.14], [0.59, -0.38]]),
]


def checked(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"checksum mismatch: {path}")
    return json.loads(raw)


def training(shared):
    seeds = checked(shared / "scale-fit-v1/fit-300/fit.json", FIT)["parents"]
    index = checked(shared / "scale-fit-v1/index-300.json", INDEX)
    assert len(set(seeds)) == 300
    available = {
        e["seed"]: e
        for s in index["shards"]
        for e in s["episodes"]
        if e["split"] == "train" and e["family"] == "fixture" and e["seed"] in seeds
    }
    rows = []
    for i, seed in enumerate(sorted(available)[:8]):
        e = available[seed]
        ledger = json.loads(
            (shared / f"scale-public/v1/ledger/{seed}.json").read_text()
        )
        assert all(
            ledger[k] == e[k]
            for k in (
                "seed",
                "split",
                "room",
                "initial_hash",
                "trajectory_sha256",
                "parent",
            )
        )
        assert ledger["admitted"] and ledger["replayed"]
        names = ["nut", "small_bolt", "large_bolt"]
        if i % 2:
            names[:2] = reversed(names[:2])
        xy = [ledger["scene"]["parts"][n]["xyz"][:2] for n in names]
        rows.append(
            dict(
                seed=seed, room=e["room"], xy=xy, origin=e, split="train", family="tray"
            )
        )
    return rows


def development():
    rows = [
        dict(
            seed=s,
            room=r,
            xy=xy,
            family="tray" if i < 3 else "pocket",
            split="development",
        )
        for i, (s, r, xy) in enumerate(DEV)
    ]
    return rows + [
        dict(seed=1240367205 + i, room="real_cell", family=name, split="development")
        for i, name in enumerate(["bolt_to_tray", "bolt_and_nut_to_fixture"])
    ]


def spec(case, variant):
    pocket = case["family"] == "pocket"
    coordinates = case["xy"]
    if case["split"] == "train":
        # Ledger coordinates are world metres; task JSON uses the reference fixture frame.
        from rc_engine.tasks.tabletop import LAYOUT_SHIFT

        coordinates = [
            [x - LAYOUT_SHIFT[0], y - LAYOUT_SHIFT[1]] for x, y in coordinates
        ]
    sizes = [24 if pocket else case.get("small_size", 30), 36]
    size = sizes[variant]
    kinds = [f"nut_m{n}" for n in sizes] + ["washer_m16"]
    names = ["first", "second", "ring"]
    text = f"Place the M{size} nut in " + (
        "its matching hex pocket." if pocket else "the tray."
    )
    seat = f"hex_m{size}" if pocket else "tray"
    return dict(
        task_id="source_swap",
        kind="tabletop",
        visibility="public",
        instructions=[text],
        parts=[
            dict(
                id=n,
                part=k,
                spawn=dict(xy=p, jitter=[0, 0], yaw_jitter_deg=24, pose="lying"),
            )
            for n, k, p in zip(names, kinds, coordinates)
        ],
        spawn_swap=False,
        goals=[dict(part=names[variant], seat=seat)],
        decoys=[dict(part=n, not_in=SEATS) for n in names if n != names[variant]],
    )
