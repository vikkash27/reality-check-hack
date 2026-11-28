"""Verify the downloaded PNG pairs against the CPU reference, and produce a contact sheet."""
import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

TARGETS = ("fixture", "small_bolt", "large_bolt", "nut")
PALETTE = [(22, 24, 30), (97, 101, 106), (123, 85, 76), (129, 181, 225), (174, 130, 214),
           (235, 164, 62), (19, 213, 168), (244, 94, 99), (255, 226, 96), (102, 130, 255)]


def read_image(archive, filename):
    with Image.open(io.BytesIO(archive.read(filename))) as image:
        image.load()
        return np.array(image)


def scale_and_sweep(pack, run, meta, engine_dir):
    from pxr import Usd, UsdGeom
    from data_pipeline.sim.engine import load
    from infra.modal.isaac_workcell_prepare import geom_class

    stage = Usd.Stage.Open(str(pack / "prototype.usdc"))
    if UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
        raise ValueError("Expected metre-scale USD stage")
    vertices = defaultdict(list)
    for prim in stage.Traverse():
        attr = prim.GetAttribute("semantics:labels:class")
        labels = attr.Get() if attr else ()
        if prim.IsA(UsdGeom.Mesh) and labels and labels[0] in TARGETS:
            mat = np.asarray(UsdGeom.Xformable(prim).GetLocalTransformation())
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
            vertices[labels[0]].append(points @ mat[:3, :3] + mat[3, :3])
    extents = {key: (1000 * np.ptp(np.vstack(rows), axis=0)).tolist()
               for key, rows in vertices.items()}
    eng = load(engine_dir)
    assets = eng.dir / "rc_engine" / "assets"
    spec = json.loads((assets / "fixture/fixture_v3.json").read_text())
    kit = json.loads((assets / "fasteners/manifest.json").read_text())
    parts = {row["file"]: row for row in kit["parts"]}
    nominal = {"fixture": [*spec["footprint"], spec["height"]]}
    for name, filename in (("small_bolt", "bolt_m16x50.obj"), ("large_bolt", "bolt_m24x70.obj")):
        part = parts[filename]
        af = part["across_flats"]
        nominal[name] = (1000*np.array([part["length"]+part["head_height"], 2*af/np.sqrt(3), af])).tolist()
    nut = parts["nut_m30.obj"]
    af = nut["across_flats"]
    nominal["nut"] = (1000*np.array([af, 2*af/np.sqrt(3), nut["thickness"]])).tolist()
    for key, dims in nominal.items():
        if not np.allclose(dims, extents[key], atol=0.5, rtol=0):
            raise ValueError(f"Visual mesh dimensions differ from pack by over 0.5 mm: {key}")
    env = eng.TabletopEnv(meta["task"])
    env.render = False
    m, mj = env.model, eng.mujoco
    classes = meta["classes"]
    lookup = np.zeros(m.ngeom, dtype=np.uint8)
    for g in range(m.ngeom):
        name = geom_class(m, g)
        if name and m.geom_group[g] < 3:
            lookup[g] = classes.index(name)
    results = []
    with ZipFile(run / "samples.zip") as archive, mj.Renderer(m, height=360, width=640) as renderer:
        renderer.enable_segmentation_rendering()
        for rec in meta["seeds"]:
            seed = rec["seed"]
            env.reset(seed)
            adr = m.jnt_qposadr[m.joint("shoulder_pan_joint").id]
            env.data.qpos[adr] += np.radians(3.0)
            mj.mj_forward(m, env.data)
            for role in meta["roles"]:
                renderer.update_scene(env.data, camera=role)
                ids, types = renderer.render().transpose(2, 0, 1)
                ref = np.zeros_like(ids, dtype=np.uint8)
                keep = types == int(mj.mjtObj.mjOBJ_GEOM)
                ref[keep] = lookup[ids[keep]]
                mask = read_image(archive, f"cells4_seed{seed}_{role}_step24_class.png")
                per_class = {}
                for i, name in enumerate(classes[1:], start=1):
                    pred, truth = mask == i, ref == i
                    union = int((pred | truth).sum())
                    per_class[name] = int((pred & truth).sum()) / union if union else None
                results.append(dict(seed=seed, role=role, iou=per_class))
    return dict(mesh_extents_xyz_mm=extents, nominal_extents_xyz_mm=nominal, end_pose_iou=results)


def verify(pack, run, engine_dir):
    raw = (pack / "manifest.json").read_bytes()
    meta = json.loads(raw)
    result = json.loads((run / "result.json").read_text())
    if hashlib.sha256(raw).hexdigest() != result["manifest_sha256"]:
        raise ValueError("Manifest mismatch")
    sample_path = run / "samples.zip"
    if hashlib.sha256(sample_path.read_bytes()).hexdigest() != result["samples_zip_sha256"]:
        raise ValueError("Sample archive checksum mismatch")
    classes = meta["classes"]
    measures = [e for e in result["events"] if e["event"] == "measurement"]
    if [e["environments"] for e in measures] != [1, 4]:
        raise ValueError("Expected separate one-cell and four-cell captures")
    seeds = [r["seed"] for r in meta["seeds"]]
    roles = meta["roles"]
    expected_files = set()
    geometry = []
    sweep_changes = []
    sums = defaultdict(lambda: np.zeros(2, dtype=np.int64))
    seen = {}
    preview = Image.new("RGB", (960, 400), (25, 25, 25))
    draw = ImageDraw.Draw(preview)
    with ZipFile(sample_path) as archive:
        for measurement in measures:
            count = measurement["environments"]
            last = measurement["steps"]
            expected = {(seed, role, step) for seed in seeds[:count] for role in roles for step in (0,last)}
            samples = measurement["samples"]
            if len(samples) != len(expected) or {(s["seed"],s["role"],s["step"]) for s in samples} != expected:
                raise ValueError("Missing or duplicate samples")
            for sample in samples:
                seed, role, step = sample["seed"], sample["role"], sample["step"]
                stem = f"cells{count}_seed{seed}_{role}_step{step:02d}"
                if sample["stem"] != stem:
                    raise ValueError("Role/seed filename mismatch")
                rgbname, maskname = stem + "_rgb.png", stem + "_class.png"
                expected_files.update((rgbname, maskname))
                rgb, mask = read_image(archive, rgbname), read_image(archive, maskname)
                if rgb.shape != (360,640,3) or mask.shape != (360,640) or mask.max() >= len(classes):
                    raise ValueError(f"Invalid pair {stem}")
                if hashlib.sha256(rgb.tobytes()).hexdigest() != sample["rgb_sha256"]:
                    raise ValueError(f"RGB readback mismatch: {stem}")
                for i, label in enumerate(classes):
                    if int((mask == i).sum()) != sample["class_pixels"][label]:
                        raise ValueError(f"Mask readback mismatch: {stem}, {label}")
                key = count, seed, role
                if step:
                    sweep_changes.append(dict(cells=count, seed=seed, role=role,
                                              changed_class_pixels=int((mask != seen[key]).sum())))
                    continue
                seen[key] = mask
                ref = np.asarray(Image.open(pack / f"reference_{seed}_{role}.png"))
                for label, pixels in sample["reference_overlap"].items():
                    i = classes.index(label)
                    pred, truth = mask == i, ref == i
                    inter, union = int((pred & truth).sum()), int((pred | truth).sum())
                    if (inter,union) != (pixels["intersection_px"],pixels["union_px"]):
                        raise ValueError(f"Reference mismatch: {stem}, {label}")
                    if count == 4:
                        sums[role,label] += (inter,union)
                        if label in TARGETS:
                            geometry.append(dict(seed=seed, role=role, label=label,
                                                 predicted=int(pred.sum()), reference=int(truth.sum()),
                                                 iou=inter/union if union else None))
                if count == 1:
                    x = roles.index(role)*320
                    draw.text((x+5,4), f"{role}   seed {seed}", fill="white")
                    preview.paste(Image.fromarray(rgb).resize((320,180)), (x,22))
                    colors = np.asarray(PALETTE, dtype=np.uint8)[mask]
                    preview.paste(Image.fromarray(colors).resize((320,180), Image.Resampling.NEAREST), (x,206))
        if set(archive.namelist()) != expected_files:
            raise ValueError("Unexpected or missing sample files")
    preview.save(run / "sample_views.png")
    pooled = {role: {label: (int(n)/int(d) if d else None)
                     for (r,label),(n,d) in sums.items() if r == role} for role in roles}
    audit = scale_and_sweep(pack, run, meta, engine_dir)
    for target in TARGETS:
        overlaps = [row["iou"] for row in geometry if row["label"] == target and row["iou"] is not None]
        overlaps += [row["iou"][target] for row in audit["end_pose_iou"] if row["iou"][target] is not None]
        if not overlaps or min(overlaps) < 0.95:
            raise ValueError(f"Projected {target} mask requires IoU >= 0.95 wherever visible")
    if any(row["changed_class_pixels"] == 0 for row in sweep_changes):
        raise ValueError("A camera class image did not change during the shoulder sweep")
    return dict(verified_pngs=len(expected_files), classes=classes, roles=roles, seeds=seeds,
                independent_checks=audit,
                four_cell_pooled_iou=pooled, four_cell_reset_targets=geometry, sweep=sweep_changes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--engine-dir", type=Path)
    args = p.parse_args()
    report = verify(args.pack, args.run, args.engine_dir)
    (args.run / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("sweep","four_cell_reset_targets","independent_checks")}, indent=2))
