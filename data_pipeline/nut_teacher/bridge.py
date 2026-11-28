"""Build a DEX-12 approach input panel with the original frozen validation rows."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from training.playground_fit_data import check_groups

from .common import HERE, PACK, TEACHER, dump, sha

# Prepared with training.grey_kit_adapter.prepare at 0fff0c1.
BASE_PANEL = "5426d2382e0839925659af0c5ff893765d323d0f9968a3d3d7d108f8f404ee21"


def prepare(windows, baseline, output):
    if output.exists():
        raise FileExistsError(output)
    if sha(baseline / "panel.json") != BASE_PANEL:
        raise ValueError("Expected frozen DEX-12 panel")
    base = json.loads((baseline / "panel.json").read_text())
    source_file = windows / "manifest.json"
    doc = json.loads(source_file.read_text())
    source = doc["source"]
    if (
        source["teacher_commit"] != TEACHER
        or source["runtime"]["bundle_published_from"] != PACK
        or source["panel_sha256"] != sha(HERE / "evidence/panel.json")
    ):
        raise ValueError("Unrecognised teacher dataset")
    frozen_seeds = {row["seed"] for row in base["rows"]}
    added, new_parents = [], set()
    for r in doc["windows"]:
        if r["frame"] >= 24:
            continue
        ep = source["episodes"][r["parent"] + "/" + r["variant"]]
        if (
            not all(
                ep[k]
                for k in ("admitted", "replayed", "success", "released", "decoys_clear")
            )
            or ep["stop"]
            or r["split"] != "train"
            or ep["seed"] != r["seed"]
            or r["seed"] in frozen_seeds
            or r["parent"] != r["scene_group"]
        ):
            raise ValueError("Unverified or overlapping approach window")
        added.append(r)
        new_parents.add(r["parent"])
    if not added or new_parents.intersection(base["train"] + base["validation"]):
        raise ValueError("Empty or overlapping train expansion")
    combined = base["rows"] + added
    check_groups(combined)
    provenance = {
        "base_panel_sha256": BASE_PANEL,
        "base_manifest_sha256": base["manifest_sha256"],
        "nut_manifest_sha256": sha(source_file),
        "nut_plan_sha256": source["panel_sha256"],
    }
    combined_id = hashlib.sha256(
        json.dumps(provenance, sort_keys=True).encode()
    ).hexdigest()
    panel = dict(
        base,
        rows=combined,
        train=base["train"] + sorted(new_parents),
        manifest_sha256=combined_id,
        sources=provenance,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "inputs"
        stage.mkdir()
        for directory, rows in ((baseline, base["rows"]), (windows, added)):
            for r in rows:
                path = directory / r["file"]
                dst = stage / r["file"]
                if path.parent != directory or dst.exists() or sha(path) != r["sha256"]:
                    raise ValueError("Missing, duplicated, or changed window")
                shutil.copyfile(path, dst)
        dump(stage / "panel.json", panel)
        stage.rename(output)
    return panel


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("windows", "baseline", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    prepare(**vars(args))
