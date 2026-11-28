"""Publish four hash-verified local Rerun recordings on the existing range-capable review server."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.parse import quote
from urllib.request import Request, urlopen

CASES = {
    25161000: (
        "Bolt to tray",
        157,
        "First approach retry. One-pad contact begins at step 468, after the target was declared missing.",
    ),
    25161001: (
        "Washer to tray",
        121,
        "First approach retry. Neither pad makes contact with the washer.",
    ),
    25161016: (
        "Fixture, bolt first",
        151,
        "The smaller-bolt approach fails before pad contact.",
    ),
    25161017: (
        "Fixture, nut first",
        113,
        "The nut observation stage ends before a grasp. The smaller-bolt approach later fails at step 271.",
    ),
}
CAMERAS = ("wrist", "left", "right")


def build(seed, src, path):
    import rerun as rr
    import rerun.blueprint as bp

    title, cue, reason = CASES[seed]
    with gzip.open(src / f"{seed}-contacts.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    steps = [r["step"] for r in rows]
    if steps != list(range(1, 1201)):
        raise ValueError("incomplete contact timeline")
    rr.init(f"Public failure · {title} · {seed}", spawn=False)
    rr.save(str(path))
    for t in range(0, 1201, 4):
        rr.set_time("step", sequence=t)
        for cam in CAMERAS:
            data = (src / str(seed) / f"{t:04}-{cam}.jpg").read_bytes()
            rr.log(
                f"camera/{cam}", rr.EncodedImage(contents=data, media_type="image/jpeg")
            )
    last = None
    for r in rows:
        if r["phase"] != last:
            rr.set_time("step", sequence=r["step"])
            rr.log("events", rr.TextLog(r["phase"]))
            last = r["phase"]
    rr.set_time("step", sequence=cue)
    rr.log("events", rr.TextLog(reason, level="WARN"))
    rr.set_time("step", sequence=1200)
    rr.log("events", rr.TextLog("Step limit · 0 points · no target seated"))
    axes = [rr.TimeColumn("step", sequence=steps)]

    def log(name, values):
        rr.send_columns(name, indexes=axes, columns=rr.Scalars.columns(scalars=values))

    log("gripper/command", [r["grip"] for r in rows])
    log("gripper/measured", [r["measured_gripper"] for r in rows])
    for name in rows[0]["goals"]:
        log(f"lift/{name}_mm", [1000 * r["goals"][name]["gain"] for r in rows])
        for side in ("left", "right"):
            log(
                f"contacts/{name}_{side}",
                [float(side in r["pads"].get(name, [])) for r in rows],
            )
        log(
            f"release/{name}_free_of_robot",
            [float(r["goals"][name]["released"]) for r in rows],
        )
        log(
            f"release/{name}_in_goal_pose",
            [float(r["goals"][name]["pose"]) for r in rows],
        )
    cams = bp.Horizontal(
        *[bp.Spatial2DView(origin=f"camera/{c}", name=c.title()) for c in CAMERAS]
    )
    signals = bp.Tabs(
        *[
            bp.TimeSeriesView(origin=key, name=label)
            for key, label in (
                ("gripper", "Gripper opening"),
                ("contacts", "Pad contact"),
                ("lift", "Target lift (mm)"),
                ("release", "Release and seating"),
            )
        ]
    )
    rr.send_blueprint(
        bp.Blueprint(
            bp.Vertical(
                cams,
                bp.Horizontal(
                    signals, bp.TextLogView(origin="events", name="Manipulation phase")
                ),
                row_shares=[2, 1],
            ),
            bp.TimePanel(timeline="step", fps=20),
        )
    )
    rr.disconnect()


def publish(src, bench, root, cli):
    slug = "scale-fit-300-failures"
    dest = root / slug
    dest.mkdir(exist_ok=True, parents=True)
    manifest = []
    cards = []
    for seed, (title, cue, reason) in CASES.items():
        orig = json.loads((bench / f"{seed}-flux.json").read_bytes())
        actual = json.loads((src / f"{seed}-flux.json").read_bytes())
        for k in (
            "initial_hash",
            "reset_camera_sha256",
            "terminal_hash",
            "applied_sha256",
            "score",
            "steps",
        ):
            if orig[k] != actual[k]:
                raise ValueError(f"{seed} replay mismatch: {k}")
        filename = f"{seed}.rrd"
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            f = Path(tmp) / filename
            build(seed, src, f)
            subprocess.run([str(cli), "rrd", "verify", str(f)], check=True)
            f.replace(dest / filename)
        shutil.copy2(
            src / str(seed) / f"{cue // 4 * 4:04}-right.jpg", dest / f"{seed}.jpg"
        )
        asset = f"http://127.0.0.1:8783/{slug}/{filename}"
        viewer = "http://127.0.0.1:8784/?url=" + quote(asset, safe="")
        with urlopen(
            Request(
                asset,
                headers={"Range": "bytes=0-15", "Origin": "http://127.0.0.1:8784"},
            )
        ) as res:
            with (dest / filename).open("rb") as f:
                if (
                    res.status != 206
                    or res.read() != f.read(16)
                    or res.headers.get("Access-Control-Allow-Origin")
                    != "http://127.0.0.1:8784"
                ):
                    raise ValueError("web viewer range/CORS mismatch")
        with (dest / filename).open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        manifest.append(
            dict(
                seed=seed,
                view=viewer,
                recording=asset,
                sha256=sha,
                bytes=(dest / filename).stat().st_size,
                images_per_camera=301,
                telemetry_rows=1200,
                initial_hash=actual["initial_hash"],
                applied_sha256=actual["applied_sha256"],
                terminal_hash=actual["terminal_hash"],
            )
        )
        cards.append(
            f'<article><a href="{viewer}"><img src="{seed}.jpg" width="300" alt="{title}, right camera near step {cue}"></a>'
            f'<div><h2><a href="{viewer}">{title}</a></h2><p>Seed {seed} · review step {cue}</p><p>{reason}</p>'
            f'<a href="{filename}" download>Download recording</a></div></article>'
        )
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>300-parent FLUX failure review</title><style>
body{font:17px/1.55 system-ui,sans-serif;max-width:920px;margin:36px auto;padding:0 20px;color:#192429}h1,h2{line-height:1.15}
article{display:flex;align-items:center;gap:24px;border-top:1px solid #bccaca;padding:18px 0}img{max-width:100%;height:auto}
a{color:#1b5277}p{margin:8px 0}h2{margin:0}@media(max-width:650px){article{display:block}}</style>
<h1>300-parent FLUX failure review</h1><p>Open a recording and drag the step timeline. Wrist, left and right RGB are sampled every four steps. Gripper opening, pad contact, target lift and release are recorded at every step.</p>"""
    tmp = dest / "index.partial"
    tmp.write_text(html + "".join(cards) + "</html>")
    tmp.replace(dest / "index.html")
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
    with urlopen(f"http://127.0.0.1:8783/{slug}/index.html") as response:
        doc = response.read().decode()
        if response.status != 200 or any(str(n) not in doc for n in CASES):
            raise ValueError("incomplete review index")
    for r in manifest:
        with urlopen(r["view"]) as response:
            if response.status != 200:
                raise ValueError("viewer unavailable")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("src", "bench", "server_root", "rerun"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    publish(a.src, a.bench, a.server_root, a.rerun)
