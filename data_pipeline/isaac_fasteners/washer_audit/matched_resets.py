"""Compare three archived washer resets with the public native path, one per recorded offset."""

import argparse
import ast
import hashlib
import inspect
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from data_pipeline.public_curriculum import collect
from data_pipeline.sim import engine

from .native_probe import PACK, ring_boxes


def digest(data):
    return hashlib.sha256(data).hexdigest()


def compare_archives(original, other, extracted):
    with ZipFile(original) as first, ZipFile(other) as second:
        names = {entry.filename for entry in first.infolist() if not entry.is_dir()}
        if names != {
            entry.filename for entry in second.infolist() if not entry.is_dir()
        }:
            raise ValueError("Participant pack inventory mismatch")
        differences = []
        for name in sorted(names):
            data = first.read(name)
            relative = name.split("/", 1)[1]
            if (extracted / relative).read_bytes() != data:
                raise ValueError(f"Extracted pack differs at {relative}")
            if second.read(name) != data:
                differences.append(relative)
        revision_path = "reality-check-practice/PUBLISHED_FROM"
        if first.read(revision_path).decode().strip() != PACK or differences != [
            "PUBLISHED_FROM"
        ]:
            raise ValueError(
                "Unexpected participant pack revisions or content differences"
            )
        return {
            "original_sha256": digest(original.read_bytes()),
            "second_sha256": digest(other.read_bytes()),
            "second_revision": second.read(revision_path).decode().strip(),
            "files_checked": len(names),
            "extracted_mismatches": 0,
            "archives_differ_at": differences,
        }


def collector_equivalence(original):
    """The checked-out collector is importable. Verify its two reset functions match the archived source."""
    archived = ast.parse(original.read_text()).body
    for function in (collect.make_env, collect.reset):
        old = next(
            node
            for node in archived
            if isinstance(node, ast.FunctionDef) and node.name == function.__name__
        )
        current = ast.parse(inspect.getsource(function)).body[0]
        if ast.dump(old) != ast.dump(current):
            raise ValueError(f"Collector function changed: {function.__name__}")
    return digest(original.read_bytes())


def snapshot(eng, case, direct):
    if direct:
        env = eng.TabletopEnv("bolt_to_tray")
        env.configure_episode("three_view", 1200, None)
    else:
        env = collect.make_env(eng, case)
    try:
        env.reset(case["seed"], options={"profile": "public", "room": case["room"]})
        tp = env.task.part("washer")
        body = env.part_body["washer"]
        model = env.model
        # Identify the rendered mesh independently of the geom name.
        mesh_geoms = [
            i
            for i in range(model.ngeom)
            if model.geom_bodyid[i] == body
            and model.geom_type[i] == eng.mujoco.mjtGeom.mjGEOM_MESH
        ]
        if len(mesh_geoms) != 1:
            raise ValueError("Expected one stock washer visual")
        mesh_id = int(model.geom_dataid[mesh_geoms[0]])
        placement = env.part_pose("washer")[0] * 1000
        return {
            "state_hash": env.state_hash(),
            "washer_xyz_mm": placement.tolist(),
            "geometry": {
                "asset": tp.part.part_id,
                "mesh_sha256": digest(tp.part.mesh_path.read_bytes()),
                "mesh_scale": model.mesh_scale[mesh_id].tolist(),
                "visual_contact_flags": [
                    int(model.geom_contype[mesh_geoms[0]]),
                    int(model.geom_conaffinity[mesh_geoms[0]]),
                ],
                "mass_kg": float(model.body_mass[body]),
                "inertia_kg_m2": model.body_inertia[body].tolist(),
                "ring": ring_boxes(env, "washer"),
                "destination": env.task.goals[0].seat,
            },
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "archive", "second-archive", "collection", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    comparison = compare_archives(args.archive, args.second_archive, args.engine.parent)
    collector = args.collection / "extern/data_pipeline/public_curriculum/collect.py"
    collector_sha = collector_equivalence(collector)
    index_bytes = (args.collection / "index.json").read_bytes()
    if (
        digest(index_bytes)
        != "71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077"
    ):
        raise ValueError("Unexpected frozen index")
    index = json.loads(index_bytes)
    eng = engine.load(args.engine)
    pairs = []
    for seed in (23731001, 23731017, 23731071):
        if seed not in index["selected_train_seeds"]:
            raise ValueError("Parent outside original 300")
        case = json.loads((args.collection / "ledger" / f"{seed}.json").read_text())
        stock = snapshot(eng, case, direct=True)
        recorded = snapshot(eng, case, direct=False)
        delta = np.array(recorded["washer_xyz_mm"]) - stock["washer_xyz_mm"]
        if (
            stock["geometry"] != recorded["geometry"]
            or recorded["state_hash"] != case["initial_hash"]
            or not np.allclose(delta, [1000 * case["dx_m"], 0, 0], atol=0.001, rtol=0)
        ):
            raise ValueError(
                f"{seed}: equal geometry {stock['geometry'] == recorded['geometry']}, "
                f"fresh {recorded['state_hash']} vs archived {case['initial_hash']}, "
                f"measured delta {delta.tolist()} mm vs declared offset {case['dx_m']} m"
            )
        encoded_geometry = json.dumps(recorded["geometry"], sort_keys=True).encode()
        pairs.append(
            {
                "seed": seed,
                "room": case["room"],
                "declared_dx_mm": case["dx_m"] * 1000,
                "measured_delta_xyz_mm": delta.tolist(),
                "stock_reset": stock["state_hash"],
                "collector_reset": recorded["state_hash"],
                "archived_reset": case["initial_hash"],
                "identical_geometry_sha256": digest(encoded_geometry),
                "stock_visual_sha256": stock["geometry"]["mesh_sha256"],
                "stock_mesh_scale": stock["geometry"]["mesh_scale"],
                "visual_contact_flags": stock["geometry"]["visual_contact_flags"],
                "collider_count": len(stock["geometry"]["ring"]),
                "mass_kg": stock["geometry"]["mass_kg"],
                "goal": stock["geometry"]["destination"],
            }
        )
    report = {
        "archive_comparison": comparison,
        "archived_collector_sha256": collector_sha,
        "pack": PACK,
        "mujoco": eng.mujoco.__version__,
        "pairs": pairs,
    }
    with args.out.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
