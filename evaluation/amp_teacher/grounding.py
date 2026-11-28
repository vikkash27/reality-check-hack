"""Build a blind RGB teacher packet and score its frozen answers on visible pixels."""
import argparse
import base64
import hashlib
import io
import importlib.util
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw

from data_pipeline.sim import engine


PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text())


def prepare(root, source_path):
    root.mkdir(parents=True, exist_ok=False)
    public = root / "public"
    public.mkdir()
    expected = "9b9eae9f88af7df0f860415bb8aab08395a5bcf632eb84a862d2754bb47c6b80"
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != expected:
        raise ValueError("Use the scene generator from the frozen protocol revision")
    spec = importlib.util.spec_from_file_location("frozen_scenes", source_path)
    scenes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scenes)
    eng = engine.load()
    if engine.provenance(eng)["bundle_published_from"] != PROTOCOL["pack"]:
        raise ValueError("Pack revision mismatch")
    pairs = [(p, s) for p in PROTOCOL["parents"] for s in PROTOCOL["requests"]]
    random.Random(811).shuffle(pairs)
    masks, labels, inputs, starts = {}, {}, {}, {}
    for index, (parent, size) in enumerate(pairs):
        case = chr(ord("A") + index)
        env = scenes.environment(eng, parent, size)
        try:
            obs = scenes.wire(eng, env, parent)
            start = (env.state_hash(), scenes.digest(obs["images"]))
            if starts.setdefault(parent, start) != start:
                raise ValueError("Mismatched reset")
            image = Image.new("RGB", (640, 776), "white")
            draw = ImageDraw.Draw(image)
            for name, y in (("images", 28), ("goal", 416)):
                rgb = Image.open(io.BytesIO(base64.b64decode(obs[name]["right"])))
                image.paste(rgb, (0, y))
                for x in range(40, 640, 40):
                    draw.line((x, y, x, y + 5), fill="yellow")
                    draw.text((x, y + 6), str(x), fill="yellow", stroke_width=1, stroke_fill="black")
                for v in range(40, 360, 40):
                    draw.line((0, y + v, 5, y + v), fill="yellow")
                    draw.text((6, y + v), str(v), fill="yellow", stroke_width=1, stroke_fill="black")
                draw.text((4, y-20), f"{case} | {name} | {obs['instruction']}", fill="black")
            image.save(public / f"{case}.png")
            inputs[case] = {"instruction": obs["instruction"], "current_sha256": start[1]}
            target = f"m{size}"
            renderer = env._renderer(640, 360)
            renderer.update_scene(env.data, camera="right")
            renderer.enable_segmentation_rendering()
            try:
                seg = renderer.render()
                geoms = [g for g, n in env._geom_part.items() if n == target]
                mask = (seg[:, :, 1] == 5) & np.isin(seg[:, :, 0], geoms)
                if not mask.any():
                    raise ValueError("Target entirely occluded")
                masks[case] = mask
            finally:
                renderer.disable_segmentation_rendering()
            flat = abs(env.part_pose(target)[1][2, 2]) > .7
            labels[case] = {"parent": parent, "size": size, "posture": "flat" if flat else "edge"}
        finally:
            env.close()
    np.savez_compressed(root / "masks.npz", **masks)
    (root / "labels.json").write_text(json.dumps(labels))
    (public / "inputs.json").write_text(json.dumps(inputs, indent=2))


def score(root, predictions):
    actual = json.loads((root / "labels.json").read_text())
    guesses = json.loads(predictions.read_text())
    if set(actual) != set(guesses):
        raise ValueError("Return one decision for every case, including abstentions")
    rows = []
    pairs = {}
    with np.load(root / "masks.npz", allow_pickle=False) as masks:
        for case, truth in actual.items():
            guess = guesses[case]
            y, x = np.nonzero(masks[case])
            distance = None
            if guess["pixel"] is not None:
                u, v = guess["pixel"]
                if not (0 <= u < 640 and 0 <= v < 360):
                    raise ValueError("Pixel outside current image")
                distance = float(np.min(np.hypot(x-u, y-v)))
            hit = distance is not None and distance <= 5
            pairs.setdefault(truth["parent"], []).append(hit)
            rows.append({"case": case, **truth, **{"prediction": guess}, "correct_source": hit,
                         "correct_posture": guess["posture"] == truth["posture"], "distance_px": distance})
    return {"source_correct": sum(r["correct_source"] for r in rows),
            "posture_correct": sum(r["correct_posture"] for r in rows),
            "paired_correct": sum(all(pair) for pair in pairs.values()), "cases": rows,
            "prediction_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--scenes", type=Path, default=Path("training/nut_perception/scenes.py"))
    args = parser.parse_args()
    if args.predictions:
        print(json.dumps(score(args.root, args.predictions), indent=2))
    else:
        prepare(args.root, args.scenes)
