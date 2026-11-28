"""Render the fixed native arm and verify paired Isaac camera geometry before fitting."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from data_pipeline.sim.engine import provenance
from data_pipeline.transfer_world import TransferWorld, cases
from infra.modal.isaac_randomized import CLASSES

ROLES = ("wrist", "left", "right")
POSITIVE = (
    "small_bolt",
    "large_bolt",
    "nut",
    "washer",
    "item0",
    "item1",
    "item2",
    "item3",
)
PAIRED = (60000, 60101, 60602, 60200, 60501, 64100)
ROOT = Path(__file__).resolve().parents[2]
ISAAC = ROOT / "evaluation/evidence/isaac_randomized/dataset"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def partition():
    records = []
    for case in cases():
        if not case.feasible:
            continue
        offset = case.seed % 100
        if case.source == "pack" and offset in range(12):
            fold = "train" if offset < 6 else "test"
        elif case.split == "development" and (offset < 3 or case.seed in PAIRED):
            fold = "train"
        elif case.split == "validation" and offset in range(6, 14):
            fold = "test"
        else:
            continue
        records.append((case, fold))
    return records


def positive_geoms(world):
    """Use the same positive visible geoms as the pinned Isaac exporter."""
    m = world.model
    labels = np.zeros(m.ngeom, np.uint8)
    for geom in range(m.ngeom):
        if m.geom_group[geom] >= 3:
            continue
        body = m.body(int(m.geom_bodyid[geom])).name
        name = (
            "washer" if body.startswith("part_clutter") else body.removeprefix("part_")
        )
        if name in POSITIVE:
            labels[geom] = CLASSES.index(name)
    return labels


def render(cache, isaac=ISAAC):
    cache.mkdir(parents=True, exist_ok=False)
    meta = json.loads((isaac / "dataset.json").read_text())
    if tuple(meta["classes"]) != CLASSES or tuple(meta["roles"]) != ROLES:
        raise ValueError("Isaac taxonomy or cameras changed")
    isaac_rows = {
        (r["seed"], r["variant"]): r for r in meta["records"] if r["split"] == "train"
    }
    if set(isaac_rows) != {(s, v) for s in PAIRED for v in ("warm", "cool")}:
        raise ValueError("Unexpected paired training parents")
    records = []
    for case, fold in partition():
        world = TransferWorld(case)
        try:
            world.reset()
            m, d, mj = world.model, world.data, world.mj
            lookup = positive_geoms(world)
            native = {role: {} for role in ROLES}
            row = {
                "parent": case.case_id,
                "seed": case.seed,
                "family": case.family,
                "shape": case.shape,
                "source": case.source,
                "catalog_split": case.split,
                "fold": fold,
                "views": {"native": native},
            }
            with mj.Renderer(m, height=360, width=640) as renderer:
                for role in ROLES:
                    renderer.disable_segmentation_rendering()
                    renderer.update_scene(d, camera=role)
                    rgb = renderer.render().copy()
                    renderer.enable_segmentation_rendering()
                    renderer.update_scene(d, camera=role)
                    ids, types = renderer.render().transpose(2, 0, 1)
                    mask = np.zeros(ids.shape, np.uint8)
                    keep = types == int(mj.mjtObj.mjOBJ_GEOM)
                    mask[keep] = lookup[ids[keep]]
                    for key, array in (("rgb", rgb), ("class", mask)):
                        path = Path(fold) / case.case_id / f"{role}_{key}.png"
                        (cache / path).parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(array).save(cache / path)
                        native[role][key] = {
                            "path": str(path),
                            "file_sha256": digest(cache / path),
                        }
                    if case.seed not in PAIRED:
                        continue
                    for variant in ("warm", "cool"):
                        entry = isaac_rows[case.seed, variant]
                        if entry["parent_id"] != case.case_id or fold != "train":
                            raise ValueError(case.case_id)
                        camera = entry["cameras"][role]
                        idx = m.camera(role).id
                        np.testing.assert_allclose(
                            d.cam_xpos[idx], camera["centre_world_m"], atol=1e-8, rtol=0
                        )
                        np.testing.assert_allclose(
                            d.cam_xmat[idx].reshape(3, 3),
                            camera["camera_to_world"],
                            atol=1e-8,
                            rtol=0,
                        )
                        np.testing.assert_allclose(
                            m.cam_fovy[idx], camera["vertical_fov_deg"], atol=1e-8
                        )
                        view = entry["views"][role]
                        for desc in view["paths"].values():
                            if digest(isaac / desc["path"]) != desc["file_sha256"]:
                                raise ValueError(desc["path"])
                        paired_mask = np.asarray(
                            Image.open(isaac / view["paths"]["class"]["path"])
                        )
                        for name in POSITIVE:
                            a, b = (
                                mask == CLASSES.index(name),
                                paired_mask == CLASSES.index(name),
                            )
                            observed = [int((a & b).sum()), int((a | b).sum())]
                            if observed != view["reference_intersection_union"].get(
                                name, [0, 0]
                            ):
                                raise ValueError(
                                    f"Native reference mismatch at {case.case_id}/{variant}/{role}/{name}"
                                )
                        row["views"].setdefault(variant, {})[role] = view["paths"]
            records.append(row)
            runtime = provenance(world.eng)
            print(f"{fold} {case.case_id}", flush=True)
        finally:
            world.close()
    write_json(
        cache / "manifest.json",
        {
            "version": 1,
            "roles": ROLES,
            "classes": CLASSES,
            "positive": POSITIVE,
            "isaac_dataset_sha256": digest(isaac / "dataset.json"),
            "native_engine": runtime,
            "parents": records,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    render(parser.parse_args().cache)
