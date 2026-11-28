"""Replay a successful physical trace and retain the actual cameras at grasp, lift and release."""

import argparse
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data_pipeline.public_curriculum import collect as stock
from data_pipeline.sim.replay import wire_action


def replay(report_path, dest):
    info = json.loads(report_path.read_bytes())
    trace = report_path.with_suffix(".json.gz").read_bytes()
    if hashlib.sha256(trace).hexdigest() != info["trace_sha256"] or not info["success"]:
        raise ValueError("Expected a verified successful trajectory")
    rows = json.loads(gzip.decompress(trace))["rows"]
    engine, _ = stock.runtime()
    env = stock.make_env(engine, info["case"])
    events = {
        0: "Reset",
        info["events"]["two_pad"]: "Two-pad contact",
        info["events"]["two_pad_lift_55mm"]: "Lift above 55 mm",
        info["events"]["rest_placement"]: "Released in tray",
    }
    sheet = Image.new("RGB", (960, 220 * len(events) + 24), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)
    roles = ("wrist", "left", "right")
    for i, role in enumerate(roles):
        draw.text((320 * i + 6, 3), role.title(), font=font, fill="black")

    def capture(raw):
        step = int(env.step_count)
        if step not in events:
            return
        offset = 24 + 220 * list(events).index(step)
        draw.text(
            (6, offset + 3), f"Step {step}  |  {events[step]}", font=font, fill="black"
        )
        pkt = engine.schema.encode_obs(env.spec, step, raw, 90)
        for i, k in enumerate(roles):
            jpg = base64.b64decode(pkt["images"][k])
            if (
                step == 0
                and hashlib.sha256(jpg).hexdigest()
                != info["reset_camera_sha256"]["images"][k]
            ):
                raise ValueError("Replay reset JPEG mismatch")
            with Image.open(io.BytesIO(jpg)) as img:
                sheet.paste(
                    img.resize((320, 180), Image.Resampling.LANCZOS),
                    (320 * i, offset + 26),
                )

    try:
        env.render = True
        raw = stock.reset(env, info["case"])
        if env.state_hash() != info["initial_hash"]:
            raise ValueError("Wrong initial state")
        capture(raw)
        for step, applied, *_ in rows:
            before = env.target.copy()
            (cmd,) = engine.schema.parse_action(wire_action(applied))
            env.render = step in events
            res = env.step(cmd)
            np.testing.assert_allclose(
                env.target - before, applied[:6], atol=1e-14, rtol=0
            )
            capture(res.obs)
            if res.done != (step == info["steps"]):
                raise ValueError("Replayed terminal step differs")
        if (
            not res.success
            or res.score != info["score"]
            or env.state_hash() != info["terminal_hash"]
        ):
            raise ValueError("Replayed terminal physics differs")
        sheet.save(dest)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("report_path", type=Path)
    p.add_argument("dest", type=Path)
    replay(**vars(p.parse_args()))
