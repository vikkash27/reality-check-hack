"""Write our synthetic task packs: every goal type the public tabletop schema supports, 1 and 2 placements,
ordered and unordered, with same-kind decoy twins and kit clutter. Coverage of the space only."""
import itertools, json, os, sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "packs-ours"
BOLTS = {"bolt_m16x50": ("bore_m16", 16), "bolt_m24x70": ("bore_m24", 24), "bolt_m30x100": ("bore_m30", 30)}
NUTS = {"nut_m24": ("hex_m24", 24), "nut_m30": ("hex_m30", 30), "nut_m36": ("hex_m36", 36)}
WASHER = "washer_m33"
HOLES = ["bore_m16", "bore_m24", "bore_m30"]
POCKETS = ["hex_m24", "hex_m30", "hex_m36"]
# Three spawn regions on the -y side, as in the public tasks (never touching).
REG = [{"xy": [0.70, -0.12], "jitter": [0.04, 0.025]}, {"xy": [0.70, -0.37], "jitter": [0.04, 0.025]},
       {"xy": [0.87, -0.07], "jitter": [0.03, 0.04]}]
CLUTTER_NUTS = [{"part": "nut_m12"}, {"part": "nut_m16"}, {"part": "nut_m20"}]
CLUTTER_WASHERS = [{"part": "washer_m12"}, {"part": "washer_m16"}, {"part": "washer_m20"}]


def kind(p):
    return "bolt" if p.startswith("bolt") else "nut" if p.startswith("nut") else "washer"


def spawn(part, r):
    s = dict(REG[r], yaw_deg=0, yaw_jitter_deg=30)
    s["pose"] = {"bolt": {"lying": 5, "leaning": 3, "standing": 2}, "nut": {"lying": 7, "on_edge": 3}}.get(kind(part), "lying")
    return s


def name(part, parts):
    """'the bolt' if alone, else 'the smaller/larger bolt' by size among same kind."""
    same = sorted([p for p in parts if kind(p) == kind(part)], key=lambda p: int(p.split("_m")[1].split("x")[0]))
    if len(same) == 1:
        return f"the {kind(part)}"
    return f"the {'smaller' if same.index(part) == 0 else 'larger'} {kind(part)}"


def seat_phrase(goal):
    s = goal.get("seat", "")
    if s == "tray":
        return "standing on its head in the tray" if goal.get("pose") == "standing" else "in the tray"
    if s in HOLES and kind(goal["part"]) == "washer":
        return "flat over the largest hole"
    if s in HOLES:
        return "in the hole that matches its size" + (" through the washer" if goal.get("on") else "")
    if s in POCKETS:
        return "in the hex pocket that matches its size"
    return "over the shank of the standing bolt"


SHORT = {"bolt_m16x50": "b16", "bolt_m24x70": "b24", "bolt_m30x100": "b30", "nut_m24": "n24", "nut_m30": "n30", "nut_m36": "n36", "washer_m33": "w33"}


def task(tid, parts, goals, ordered, decoys=(), clutter=CLUTTER_WASHERS, standing=()):
    for k, v in SHORT.items():
        tid = tid.replace(k, v)
    pid = {p: f"p{i}_{p}" for i, p in enumerate(parts)}
    gs = [dict(g, part=pid[g["part"]], **({"on": pid[g["on"]]} if g.get("on") else {})) for g in goals]
    joiner = ", then " if ordered else " and "
    text = joiner.join(f"put {name(g['part'], parts)} {seat_phrase(g)}" for g in goals)
    text = text[0].upper() + text[1:] + "."
    if any(kind(p) == "nut" for p in parts):
        clutter = CLUTTER_WASHERS  # a clutter nut would make 'the nut' ambiguous
    elif any(kind(p) == "washer" for p in parts):
        clutter = CLUTTER_NUTS
    doc = {"task_id": tid, "kind": "tabletop", "visibility": "public", "instructions": [text],
           "description": "Team synthetic coverage task.", "clutter": clutter,
           "parts": [{"id": pid[p], "part": p, "spawn": dict(spawn(p, i), **({"pose": "standing"} if p in standing else {}))} for i, p in enumerate(parts)],
           "goals": gs, "ordered": ordered}
    if decoys:
        doc["decoys"] = [{"part": pid[p], "not_in": list(seats)} for p, seats in decoys]
    return doc


def all_tasks():
    T = []
    allparts = list(BOLTS) + list(NUTS) + [WASHER]
    for p in allparts:                                   # single: part -> tray
        T.append(task(f"ours_tray_{p}", [p], [{"part": p, "seat": "tray"}], False))
    for b, (hole, _) in BOLTS.items():                   # single: bolt -> hole, with a decoy twin
        twin = next(x for x in BOLTS if x != b)
        T.append(task(f"ours_hole_{b}", [b, twin], [{"part": b, "seat": hole}], False, [(twin, HOLES)]))
        T.append(task(f"ours_stand_{b}", [b], [{"part": b, "seat": "tray", "pose": "standing"}], False))
    for n, (pocket, _) in NUTS.items():                  # single: nut -> pocket, with a decoy twin
        twin = next(x for x in NUTS if x != n)
        T.append(task(f"ours_pocket_{n}", [n, twin], [{"part": n, "seat": pocket}], False, [(twin, POCKETS)]))
    T.append(task("ours_washer_hole", [WASHER], [{"part": WASHER, "seat": "bore_m30"}], False))
    for b, (hole, _) in BOLTS.items():                   # pairs: bolt -> hole + nut -> pocket, both orders
        for n, (pocket, _) in NUTS.items():
            for ordered in (False, True):
                for first in ("b", "n"):
                    g = [{"part": b, "seat": hole}, {"part": n, "seat": pocket}]
                    if first == "n":
                        g = g[::-1]
                    if not ordered and first == "n":
                        continue
                    T.append(task(f"ours_{b}_{n}_{'ord' if ordered else 'any'}_{first}", [b, n], g, ordered))
    for b1, b2 in itertools.combinations(BOLTS, 2):     # pairs: two bolts into their holes
        T.append(task(f"ours_{b1}_{b2}", [b1, b2], [{"part": b1, "seat": BOLTS[b1][0]}, {"part": b2, "seat": BOLTS[b2][0]}], False))
    for n1, n2 in itertools.combinations(NUTS, 2):      # pairs: two nuts into their pockets
        T.append(task(f"ours_{n1}_{n2}", [n1, n2], [{"part": n1, "seat": NUTS[n1][0]}, {"part": n2, "seat": NUTS[n2][0]}], False))
    for p in allparts:                                   # pairs: something to tray + a bolt to its hole
        for b in BOLTS:
            if p != b:
                T.append(task(f"ours_tray_{p}_hole_{b}", [p, b], [{"part": p, "seat": "tray"}, {"part": b, "seat": BOLTS[b][0]}], False))
    T.append(task("ours_washer_then_m30", [WASHER, "bolt_m30x100"],
                  [{"part": WASHER, "seat": "bore_m30"}, {"part": "bolt_m30x100", "seat": "bore_m30", "on": WASHER}], True))
    for b in ("bolt_m24x70", "bolt_m30x100"):            # washer onto a bolt that starts standing on its head
        T.append(task(f"ours_washer_on_{b}", [b, WASHER], [{"part": WASHER, "on": b}], False, standing=(b,)))
    return T


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    tasks = all_tasks()
    with open(os.path.join(OUT, "ours_coverage.json"), "w") as f:
        json.dump({"pack": "ours-coverage", "tasks": tasks}, f, indent=1)
    with open("tasks.txt", "w") as f:
        f.write("\n".join(t["task_id"] for t in tasks) + "\n")
    print(len(tasks), "tasks")
