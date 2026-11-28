"""Display the same current pose from three cameras with the projected truth and RGB estimate."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from .score import ROLES, project


def draw(run, results, output):
    source = json.loads((run / "pack/manifest.json").read_text())
    rows = json.loads(results.read_text())["rows"]
    samples = ZipFile(run / "isaac/samples.zip")
    canvas = Image.new("RGB", (4 * 320, 2 * (3 * 180 + 48) + 36), "white")
    text = ImageDraw.Draw(canvas)
    text.text(
        (8, 8),
        "Native and Isaac reset RGB. Green + is projected part centre. Pink X is the champion aim at the same Z. All views are uncropped.",
        fill="black",
    )
    for n, c in enumerate(source["cases"][:2]):
        seed = c["seed"]
        pose = c["poses"]["current"]
        y0 = 32 + n * (3 * 180 + 48)
        for col, domain in enumerate(
            ("native", "native_brass", "warm_wood", "cool_slate")
        ):
            pred = next(r for r in rows if (r["seed"], r["domain"]) == (seed, domain))
            xy = pred["prediction"]["target_xy_m"]
            offset = 320 * col
            d = pred["prediction"]["aim_to_body_xy_mm"]
            error = "missing" if d is None else f"{d:.1f} mm"
            text.text(
                (offset + 8, y0), f"{c['asset']} | {domain} | {error}", fill="black"
            )
            for i, role in enumerate(ROLES):
                stem = f"{seed}_current_{role}"
                if domain.startswith("native"):
                    im = Image.open(run / f"{stem}_{domain}.png")
                else:
                    im = Image.open(
                        io.BytesIO(samples.read(f"{stem}_{domain}_rgb.png"))
                    )
                image = im.convert("RGB").resize((320, 180), Image.Resampling.LANCZOS)
                label = ImageDraw.Draw(image)
                point = np.asarray(pose["xyz"])
                cam = pose["cameras"][role]
                x, y = project(point, cam) / 2
                label.line((x - 5, y, x + 5, y), fill="#00ff66", width=2)
                label.line((x, y - 5, x, y + 5), fill="#00ff66", width=2)
                if xy is not None:
                    x, y = project([*xy, point[2]], cam) / 2
                    label.line((x - 4, y - 4, x + 4, y + 4), fill="#ff47d8", width=2)
                    label.line((x - 4, y + 4, x + 4, y - 4), fill="#ff47d8", width=2)
                label.text(
                    (4, 4), role, fill="white", stroke_fill="black", stroke_width=1
                )
                canvas.paste(image, (offset, y0 + 24 + i * 180))
    samples.close()
    canvas.save(output, quality=90)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "results", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    draw(a.run, a.results, a.output)
