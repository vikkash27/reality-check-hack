"""Create an endpoint contact sheet or Rerun recording from A's captured office views."""

import json
import sys
from pathlib import Path

TITLES = (
    "Size selection",
    "Ordered fixture",
    "Goal to tray",
    "Goal to bore",
    "Partial progress",
)
FOLDERS = (
    "incumbent-0-0",
    "incumbent-1-0",
    "incumbent-2-0",
    "incumbent-2-1",
    "incumbent-3-0",
)


def contact_sheet(root, output):
    from PIL import Image, ImageDraw, ImageFont

    canvas = Image.new("RGB", (996, 1124), "#f7f7f5")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=18)
    for i, label in enumerate(("Start", "Requested goal", "Terminal")):
        draw.text((12 + 328 * i, 9), label, font=font, fill="#141414")
    for j, (title, folder) in enumerate(zip(TITLES, FOLDERS)):
        y = 42 + 216 * j
        draw.text((12, y), title, font=font, fill="#141414")
        for i, name in enumerate(("start", "goal", "terminal")):
            with Image.open(root / folder / (name + ".jpg")) as im:
                canvas.paste(im, (12 + 328 * i, y + 26))
    canvas.save(output, quality=88)


def recording(root, output, evidence):
    import rerun as rr

    rr.init("DEX-16 diagnostic A office endpoints")
    rr.save(str(output))
    rows = [json.loads(s) for s in evidence.read_text().splitlines()]
    for r in rows:
        prefix = f"{r['arm']}-{r['p']}-{r['v']}"
        path = root / prefix
        if not path.is_dir():
            continue
        rr.log(prefix + "/instruction", rr.TextDocument(r["instruction"]), static=True)
        rr.log(prefix + "/goal", rr.EncodedImage(path=path / "goal.jpg"), static=True)
        for step, name in ((0, "start"), (r["steps"], "terminal")):
            rr.set_time("control_step", sequence=step)
            rr.log(prefix + "/left", rr.EncodedImage(path=path / (name + ".jpg")))
    rr.disconnect()


if __name__ == "__main__":
    paths = list(map(Path, sys.argv[2:]))
    (contact_sheet if sys.argv[1] == "sheet" else recording)(*paths)
