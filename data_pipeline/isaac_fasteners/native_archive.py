"""Package the matched current-pack native references before renderer availability."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json

from .verify import PHASES, ROLES, check_file, pixels, save_index, summarize


def export(packs, output):
    first = json.loads((packs[0] / "manifest.json").read_text())
    identity = ("version", "runtime", "roles", "classes", "size")
    if tuple(first["roles"]) != ROLES or first["size"] != [640, 360]:
        raise ValueError("Native camera contract changed")
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("jpeg", "masks"):
        (output / folder).mkdir()
    splits = defaultdict(list)
    parents, states = set(), set()
    for pack in packs:
        meta = json.loads((pack / "manifest.json").read_text())
        if any(meta[key] != first[key] for key in identity):
            raise ValueError(f"Native inputs have different pack or camera contracts: {pack}")
        for case in meta["cases"]:
            parent = case["parent"]
            if parent in parents or case["state"] in states:
                raise ValueError(f"Native parent reset repeated: {parent}")
            parents.add(parent)
            states.add(case["state"])
            row = {key: case[key] for key in ("parent", "split", "size", "room", "spec", "state",
                                             "proprio", "instruction", "physical", "cameras", "parts")}
            row.update(renderer="mujoco", action_training_eligible=False, image_labels={}, masked={})
            for phase in PHASES:
                row[phase], row["image_labels"][phase], row["masked"][phase] = {}, {}, {}
                for role in ROLES:
                    name = case["native"][phase][role]
                    image = (pack / name).read_bytes()
                    jpeg_key = check_file(image, meta["files"][name])
                    pixels(image, (360, 640, 3))
                    (output / f"jpeg/{jpeg_key}.jpg").write_bytes(image)
                    name = f"reference_{case['phases'][phase]}_{role}.png"
                    mask = (pack / name).read_bytes()
                    mask_key = check_file(mask, meta["files"][name])
                    array = pixels(mask, (360, 640))
                    if int(array.max()) >= len(meta["classes"]):
                        raise ValueError(f"Unknown native class in {name}")
                    (output / f"masks/{mask_key}.png").write_bytes(mask)
                    row[phase][role], row["masked"][phase][role] = jpeg_key, mask_key
                    row["image_labels"][phase][role] = summarize(array, meta["classes"])
            splits[case["split"]].append(row)
    for split, rows in splits.items():
        save_index(output / f"{split}.json", dict(runtime=first["runtime"], classes=first["classes"], rows=rows))
    visible = Counter()
    for row in splits["train"] + splits["val"]:
        for role, count in row["parts"][f"m{row['size']}"]["pixels"].items():
            visible[role] += int(count == 0)
    result = dict(parents=len(parents), split_counts={key: len(rows) for key, rows in splits.items()},
                  image_pairs=6 * len(parents), target_absent_by_camera=dict(visible),
                  action_training_eligible=False)
    save_index(output / "validation.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("packs", nargs="+", type=Path)
    args = cli.parse_args()
    print(json.dumps(export(args.packs, args.output), indent=2))
