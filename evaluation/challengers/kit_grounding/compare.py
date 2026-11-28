"""Verify matched physical resets and emit a compact three-way terminal report."""
import argparse
import json
from pathlib import Path

from .gate import PANELS, PACK_REV

SUBMITTED = "e795998212f7024918f1ca918c84eac8495aa3fffa80f678aab148f7e45584c8"
HANDOFF = "307bbf4a3cd4935db65ed144666960bca9816c87ba11e20e3b7d8250752eb521"


def compare(panel, reports):
    if (reports["submitted"]["source_sha256"] != SUBMITTED
            or reports["handoff"]["source_sha256"] != HANDOFF):
        raise ValueError("unexpected input participant bytes")
    for field in ("pack", "weights_sha256", "mujoco", "opencv"):
        if len({r[field] for r in reports.values()}) != 1:
            raise ValueError("mismatched " + field)
    if reports["submitted"]["pack"] != PACK_REV:
        raise ValueError("unexpected pack")
    cases = PANELS[panel]
    if any(len(r["rows"]) != len(cases) for r in reports.values()):
        raise ValueError("incomplete panel")
    pairs = []
    for index, (task, seed, room, phrase) in enumerate(cases):
        rows = {name: report["rows"][index] for name, report in reports.items()}
        base = rows["submitted"]
        for r in rows.values():
            if (r["task"], r["seed"], r["room"]) != (task, seed, room):
                raise ValueError("unexpected case")
            if phrase and r["instruction"] != phrase:
                raise ValueError("instruction differs from declared case")
            for key in ("initial_images", "initial_state", "instruction"):
                if r[key] != base[key]:
                    raise ValueError("unpaired " + key)
            if not (r["success"] or r["stop"] or r["steps"] == 1200):
                raise ValueError("episode ended prematurely")
        pair = {key: base[key] for key in ("task", "seed", "room", "instruction", "initial_images", "initial_state")}
        fields = ("success", "score", "steps", "action_hash", "selected", "reason", "finished",
                  "first_contact", "stop", "safety_peaks", "in_process_act_s", "calls", "final")
        pair["terminal"] = {name: {key: r[key] for key in fields} for name, r in rows.items()}
        pairs.append(pair)
    return dict(panel=panel, pack=PACK_REV, weights_sha256=reports["submitted"]["weights_sha256"],
                sources={name: r["source_sha256"] for name, r in reports.items()}, pairs=pairs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", choices=PANELS)
    for key in ("submitted", "handoff", "challenger"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    report = compare(args.panel, {k: json.loads(getattr(args, k).read_text())
                                  for k in ("submitted", "handoff", "challenger")})
    print(json.dumps(report, indent=2))
