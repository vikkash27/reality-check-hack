"""Fresh confirmation scenes fixed before the phase-aware checkpoint is scored."""

ROOMS = ("industrial_bay", "real_cell")


def scene(seed, parts, goals, text):
    return dict(
        task_id="molmo_confirmation",
        kind="tabletop",
        visibility="public",
        instructions=[text],
        parts=[
            dict(
                id=name,
                part=asset,
                spawn=dict(
                    xy=xy,
                    jitter=[0.007, 0.009],
                    yaw_deg=17 + seed % 67,
                    yaw_jitter_deg=13,
                    pose="lying",
                ),
            )
            for name, asset, xy in parts
        ],
        goals=[dict(part=part, seat=seat) for part, seat in goals],
        ordered=False,
    )


def scenarios():
    parts = (
        ("bolt_m24x70", "tray", "Place the bolt into the tray."),
        ("washer_m20", "tray", "Put the washer in the tray."),
        ("nut_m24", "tray", "Put the nut in the tray."),
        ("nut_m24", "hex_m24", "Seat the M24 nut in its matching hex pocket."),
    )
    for index, (asset, seat, text) in enumerate(parts):
        seed = 7798100 + index
        task = scene(
            seed,
            [("part", asset, (0.725 + index * 0.009, -0.284))],
            [("part", seat)],
            text,
        )
        yield dict(
            seed=seed, room=ROOMS[index % 2], group="single unseen size", task=task
        )
    yield dict(
        seed=7798104,
        room="industrial_bay",
        group="held-out two-part combination",
        task=scene(
            7798104,
            [
                ("bolt", "bolt_m16x50", (0.724, -0.276)),
                ("nut", "nut_m24", (0.884, -0.088)),
            ],
            [("bolt", "bore_m16"), ("nut", "hex_m24")],
            "Put the M24 nut in its matching pocket and the smaller bolt in its matching hole.",
        ),
    )
    yield dict(
        seed=7798105,
        room="real_cell",
        group="held-out cross-skill combination",
        task=scene(
            7798105,
            [
                ("washer", "washer_m20", (0.724, -0.276)),
                ("nut", "nut_m24", (0.884, -0.088)),
            ],
            [("washer", "tray"), ("nut", "hex_m24")],
            "Put the washer in the tray and seat the M24 nut in its matching hex pocket.",
        ),
    )
    yield dict(
        seed=7798150, room="office", group="public regression", task="bolt_to_tray"
    )
    yield dict(
        seed=7798152,
        room="real_cell",
        group="public regression",
        task="bolt_and_nut_to_fixture",
    )
