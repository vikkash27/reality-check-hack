"""Prepare frozen transfer-world cases or run them through the pinned Isaac workcell launcher."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

PINNED = {
    "isaac_workcell.py": "a091cf798145b786104a0f10db66b2d350b1033174158c8110a2f75f6904e348",
    "isaac_workcell_prepare.py": "67e6d2ce2173a3a15fc01e37581a941e4104ee156a640551e992e2b0aefad117",
    "isaac_workcell_worker.py": "3bedee9543eef0d4e2d8f372db6a37a115419336e4c5d5af221c95d08c3abbb3",
}
# Public/team development families may train paired-image objectives. Validation
# families stay outside optimization and the sealed final family is never loaded.
SEEDS = (60000, 60101, 60602, 60900, 60200, 60501, 64100, 60901)
CLASSES = ("background", "table", "pedestal", "arm", "gripper", "fixture", "small_bolt",
           "large_bolt", "nut", "washer", "item0", "item1", "item2", "item3")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def upstream(base, name):
    path = base / name
    if sha(path) != PINNED[name]:
        raise ValueError(f"Unexpected workcell dependency: {path}")
    return path


def import_file(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def selected(catalog):
    by_seed = {case.seed: case for case in catalog}
    rows = [by_seed[seed] for seed in SEEDS]
    if any(not c.feasible or c.split not in {"development", "validation"} for c in rows):
        raise ValueError("Case outside image-generation split")
    return rows


def prepare(base, out):
    from types import SimpleNamespace
    from pxr import Sdf
    from data_pipeline.sim.engine import provenance
    from data_pipeline.transfer_world import TransferWorld, cases
    from data_pipeline.transfer_world.catalog import VERSION, layout
    import numpy as np

    prep = import_file(upstream(base, "isaac_workcell_prepare.py"))
    original_class = prep.geom_class
    prep.CLASSES = CLASSES
    out.mkdir(parents=True, exist_ok=False)
    records = []
    for case in selected(cases()):
        world = TransferWorld(case)
        try:
            world.reset()
            m, d = world.model, world.data
            if case.source == "team":
                fixtures = {fixture.name for fixture in layout(case).fixtures}
                def label(model, i):
                    body = model.body(int(model.geom_bodyid[i])).name
                    if body == "world":
                        return "table" if int(model.geom_type[i]) == int(world.mj.mjtGeom.mjGEOM_BOX) else "pedestal"
                    if body.startswith("item"):
                        return body
                    if body in fixtures:
                        return "fixture"
                    return original_class(model, i)
                prep.geom_class = label
                env = SimpleNamespace(model=m, data=d, tip=world.tip, part_body={}, active_clutter=[])
            else:
                prep.geom_class = original_class
                env = world._pack
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                geo = prep.prototype(folder, m, world.mj)
                record = prep.export_seed(folder, env, world.eng, case.seed, geo)
                prototype = f"prototype_{case.seed}.usdc"
                layer = Sdf.Layer.FindOrOpen(str(folder / f"seed_{case.seed}.usdc"))
                layer.UpdateExternalReference("./prototype.usdc", "./"+prototype)
                layer.Save()
                (folder / "prototype.usdc").rename(folder / prototype)
                for p in folder.iterdir():
                    shutil.copy2(p, out / p.name)
            cameras = {}
            for role, path in geo[1].items():
                c = m.camera(role).id
                cameras[role] = dict(path=path.removeprefix("/Cell"), centre_world_m=d.cam_xpos[c].tolist(),
                                     camera_to_world=np.array(d.cam_xmat[c]).reshape(3,3).tolist(),
                                     vertical_fov_deg=float(m.cam_fovy[c]))
            records.append(dict(case_id=case.case_id, parent_id=case.case_id, seed=case.seed,
                                split="train" if case.split=="development" else "dev", catalog_split=case.split,
                                family=case.family, source=case.source, instruction=world.instruction,
                                proprio=world.proprio(), cameras=cameras, fk=record["fk"]))
            print("Prepared",case.case_id,flush=True)
        finally:
            world.close()
    shutil.copy2(upstream(base, "isaac_workcell_worker.py"), out / "base_render.py")
    root = Path(__file__).resolve().parents[2]
    manifest = dict(version="isaac-randomized-v1", size=[640,360], roles=["wrist","left","right"], classes=CLASSES,
                    cases=records, upstream=PINNED, catalog_version=VERSION, engine=provenance(world.eng),
                    source_sha256={str(p.relative_to(root)):sha(p) for p in sorted((root/"data_pipeline/transfer_world").glob("*.py"))},
                    files={p.name:sha(p) for p in sorted(out.iterdir())})
    (out / "manifest.json").write_text(json.dumps(manifest,indent=2,default=lambda v:v.tolist())+"\n")


def run(base, pack, out):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        shutil.copy2(upstream(base, "isaac_workcell.py"), folder / "isaac_workcell.py")
        shutil.copy2(Path(__file__).with_name("isaac_randomized_worker.py"), folder / "isaac_workcell_worker.py")
        subprocess.run([sys.executable,str(folder/"isaac_workcell.py"),"--pack",str(pack),
                        "--out",str(out),"--accept-nvidia-license"],check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare","run"])
    parser.add_argument("--base", type=Path, required=True, help="Directory containing the pinned workcell revision")
    parser.add_argument("--pack",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--accept-nvidia-license",action="store_true")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.base, args.pack)
    elif args.out and args.accept_nvidia_license:
        run(args.base, args.pack, args.out)
    else:
        parser.error("The GPU run requires --out and --accept-nvidia-license")


if __name__ == "__main__":
    main()
