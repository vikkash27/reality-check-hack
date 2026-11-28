"""Predeclared simulator-only pairs. All coordinates are metres in the public tabletop."""
from rc_engine.tasks.tabletop import TableTask, TabletopEnv

RESERVED = (98174000, 98174099)
ROOMS = ("office", "real_cell", "workshop", "industrial_bay", "workshop", "office")
SEATS = ["tray", "hex_m24", "hex_m30", "hex_m36", "bore_m16", "bore_m24", "bore_m30"]


def part(name, kind, xy):
    return dict(id=name, part=kind, spawn=dict(xy=xy, jitter=[.009, .010], yaw_jitter_deg=28, pose="lying"))


def spec(layout, variant):
    # Switch the order without changing either final pose on the last two parents.
    if layout >= 4:
        parts = [part("small", "bolt_m16x50", [.70, -.15]),
                 part("large", "bolt_m24x70", [.70, -.34]),
                 part("nut", "nut_m30", [.87, -.07])]
        items = [("nut", "hex_m30", "seat the nut in its matching hex pocket"),
                 ("small", "bore_m16", "stand the smaller bolt in its matching hole")]
        if variant:
            items.reverse()
        instruction = f"First {items[0][2]}, then {items[1][2]}. Leave the larger bolt on the table."
        goals = [dict(part=name, seat=seat) for name, seat, _ in items]
    else:
        parts = [part("a", "nut_m30", [.82, -.10]), part("b", "nut_m36", [.74, -.27])]
        if layout % 2:
            parts.append(part("ring", "washer_m16", [.67, -.39]))
        else:
            parts.append(part("ring", "washer_m33", [.56, -.28]))
        if layout < 2:
            name, size = (("a", "M30"), ("b", "M36"))[variant]
            seat = "tray"
        else:
            name, size = "b", "M36"
            seat = ("tray", "hex_m36")[variant]
        destination = "the tray" if seat == "tray" else "its matching hex pocket"
        instruction = f"Place the {size} nut in {destination}."
        goals = [dict(part=name, seat=seat)]
    targets = {g["part"] for g in goals}
    return dict(task_id="contrast", kind="tabletop", visibility="public", instructions=[instruction],
                parts=parts, spawn_swap=True, ordered=layout >= 4, goals=goals,
                decoys=[dict(part=p["id"], not_in=SEATS) for p in parts if p["id"] not in targets])


def environment(layout, variant):
    return TabletopEnv(TableTask.from_pack(spec(layout, variant)))
