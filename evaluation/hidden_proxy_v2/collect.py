"""Collect unique terminal rows, requiring every transport retry to reproduce its terminal."""

import base64
import json
import sys
from pathlib import Path

from identity import digest
from score import summarize, validate

VOLATILE = {"act_s", "load_s", "illustrations", "semantic_checks"}


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def lines(path, rows):
    path.write_text(
        "".join(
            json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in rows
        )
    )


def collect(custody, first_log, output):
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((custody / "A.json").read_text())
    starts = {}
    for line in first_log.read_text().splitlines():
        if line.startswith('{"arm"'):
            # Modal cut the line inside the illustration payload. All preceding fields are complete.
            row = json.loads(line.split(', "illustrations":', 1)[0] + "}")
            starts[(row["arm"], row["p"], row["v"])] = row
    rows = []
    usage = []
    for folder in sorted(custody.glob("results*")):
        for f in sorted(folder.glob("*.usage")):
            arm, p, v = f.stem.split("-")
            key = (arm, int(p), int(v))
            attempt = json.loads(f.read_text())
            usage.append(
                dict(batch=folder.name, arm=arm, p=int(p), v=int(v), **attempt)
            )
            file = f.with_suffix(".json")
            if not file.exists():
                assert folder.name == "results1" and key in starts, (
                    f"missing result {f.stem}"
                )
                continue
            r = json.loads(file.read_text())
            assert (r["arm"], r["p"], r["v"]) == key
            parent = manifest["parents"][r["p"]]
            case = parent["cases"][r["v"]]
            assert r["case"] == digest(case)
            assert [(g["part"], g["seat"]) for g in r["final"]] == [
                (g["part"], g["seat"]) for g in case["spec"]["goals"]
            ]
            assert r["instruction"] == case["spec"]["instructions"][0]
            if key in starts:
                assert all(
                    val == r[k] for k, val in starts[key].items() if k not in VOLATILE
                )
            art = r.pop("illustrations")
            if art:
                dst = custody / "diagnostic-views" / f.stem
                dst.mkdir(parents=True, exist_ok=True)
                for name, img in art.items():
                    (dst / (name + ".jpg")).write_bytes(
                        base64.b64decode(img, validate=True)
                    )
            rows.append(r)
    rows.sort(key=lambda r: (r["p"], r["v"], r["arm"]))
    commitments = json.loads(Path(__file__).with_name("commitments.json").read_text())
    validate(rows, commitments["A"]["parent_commitments"])
    lines(output / "episodes.jsonl", rows)
    lines(output / "initial-attempts.jsonl", starts.values())
    lines(output / "sandboxes.jsonl", usage)
    write(
        output / "launches.json",
        [
            json.loads(f.read_text())
            for f in sorted(custody.glob("results*/launch.json"))
        ],
    )
    write(output / "families.json", summarize(rows))


if __name__ == "__main__":
    collect(*map(Path, sys.argv[1:4]))
