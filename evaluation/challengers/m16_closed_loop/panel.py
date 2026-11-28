"""Reserved fresh evaluation families 98172000 through 98172099, inclusive."""

ROOMS = ("office", "workshop", "real_cell", "industrial_bay")


def cases(panel):
    if panel == "development":
        return [
            ("public", k, "office", 0)
            for k in (0, 1, 2, 3, 22, 27, 35, 41, 64, 71, 10105, 10107)
        ]
    if panel == "depth":
        rows = [
            (order, 98172064 + i, ROOMS[i % 4], 0)
            for i in range(16)
            for order in ("crowded_bolt", "crowded_nut")
        ]
        rows.extend(
            (
                "nut_first" if i % 2 else "bolt_first",
                98172080 + i,
                ROOMS[i % 4],
                (-65, 85, 95, -45)[(i + i // 4) % 4],
            )
            for i in range(12)
        )
        rows.extend(("public", 98172092 + i, r, 0) for i, r in enumerate(ROOMS))
        rows.extend(("tray", 98172096 + i, r, 0) for i, r in enumerate(ROOMS))
        rows.extend(case for case in cases("fresh") if case[1] < 98172000)
        rows.append(("public", 3, "office", 0))
        return rows
    if panel == "leaning":
        return [
            (
                "leaning_bolt" if (i // 4 + i) % 2 == 0 else "leaning_nut",
                98172040 + i,
                ROOMS[i % 4],
                0,
            )
            for i in range(24)
        ]
    rows = []
    for i in range(16):
        for order in ("bolt_first", "nut_first"):
            rows.append(
                (
                    order,
                    98172000 + i,
                    ROOMS[i % 4],
                    (-55, 45, 75, -80)[(i + i // 4) % 4],
                )
            )
    rows.extend(("public", 98172020 + i, room, 0) for i, room in enumerate(ROOMS))
    rows.extend(("tray", 98172030 + i, room, 0) for i, room in enumerate(ROOMS))
    # Prior completed public cases: nut before bolt, bolt before nut, bolt and washer tray.
    rows.extend(
        [
            ("public", 918166, "workshop", 0),
            ("public", 918167, "office", 0),
            ("tray", 918164, "office", 0),
            ("tray", 918165, "real_cell", 0),
        ]
    )
    rows.append(("m36", 918161, "real_cell", 0))
    for seed in (0, 1, 71):
        for order in ("bolt_first", "nut_first"):
            rows.append((order, seed, "office", 0))
    return rows
