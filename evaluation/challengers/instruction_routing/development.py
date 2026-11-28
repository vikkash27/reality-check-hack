"""Independent development resets and instruction realizations. Evaluator only."""

TRAY = "tray"
ALL_SEATS = [TRAY, "hex_m24", "hex_m30", "hex_m36", "bore_m16", "bore_m24", "bore_m30"]


def layout(seed, room, parts, variants, seated=None):
    definitions = [
        dict(id=name, part=kind, spawn=dict(xy=xy, jitter=[0, 0],
             yaw_jitter_deg=17, pose="lying")) for name, kind, xy in parts
    ]
    for key, words, targets in variants:
        yield dict(key=key, seed=seed, room=room, seated=seated, spec=dict(
            kind="tabletop", visibility="public", task_id="routing_dev",
            parts=definitions, instructions=[words], ordered=len(targets) > 1,
            spawn_swap=False, goals=[dict(part=p, seat=s) for p, s in targets],
            decoys=[dict(part=p["id"], not_in=ALL_SEATS) for p in definitions
                    if p["id"] not in dict(targets)]))


def development():
    nut = ("nut", "hex_m30")
    bolt = ("bolt", "bore_m16")
    yield from layout(1524070801, "office", [
        ("mid", "nut_m30", [.77, -.31]), ("big", "nut_m36", [.83, -.15]),
        ("ring", "washer_m16", [.60, -.33])], [
        ("source-mid", "Deposit the M30 nut inside the tray.", [("mid", TRAY)]),
        ("source-big", "Deposit the M36 nut inside the tray.", [("big", TRAY)]),
        ("source-paraphrase", "Into the tray, put the nut of size M30.", [("mid", TRAY)])])
    yield from layout(1524070802, "workshop", [
        ("nut", "nut_m24", [.75, -.26]), ("large", "nut_m36", [.83, -.12]),
        ("ring", "washer_m16", [.60, -.34])], [
        ("dest-tray", "Transfer the M24 nut to the tray.", [("nut", TRAY)]),
        ("dest-pocket", "Transfer the M24 nut to its matching recess.", [("nut", "hex_m24")])])
    variants = [
        ("order-bolt", "Fit the M16 bolt in its bore before placing the M30 nut in its matching pocket.", [bolt, nut]),
        ("order-nut", "Fit the M16 bolt in its bore after placing the M30 nut in its matching pocket.", [nut, bolt])]
    yield from layout(1524070803, "industrial_bay", [
        ("bolt", "bolt_m16x50", [.79, -.29]), ("nut", "nut_m30", [.84, -.13]),
        ("larger", "bolt_m24x70", [.61, -.34])], variants)
    yield from layout(1524070804, "real_cell", [
        ("bolt", "bolt_m16x50", [.75, -.30]), ("nut", "nut_m30", [.84, -.16]),
        ("larger", "bolt_m24x70", [.61, -.37])], [
        ("partial", "Leave the seated M30 nut in its pocket and fit the M16 bolt into its bore.", [nut, bolt])], seated="nut")
    for case, seed, task in [("stock-bolt", 1524070806, "bolt_to_tray"),
                             ("stock-washer", 1524070807, "bolt_to_tray"),
                             ("stock-fixture", 1524070808, "bolt_and_nut_to_fixture")]:
        yield dict(key=case, seed=seed, room="real_cell", task=task)


if __name__ == "__main__":
    import json
    print(json.dumps(list(development()), indent=2))
