"""Headless Isaac Sim renderer for frozen current-pack fastener scenes."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
from time import monotonic
import traceback
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path("/tmp/rc-workcell")
BATCH = 8
APPEARANCES = {
    "matte": dict(target=[.42, .42, .42], metallic=0., roughness=.76,
                  table=[.32, .27, .22], dome=740., key=1600., color=[1., .93, .82],
                  angle=[25., -35., 30.]),
    "metal": dict(target=[.68, .43, .15], metallic=.55, roughness=.31,
                  table=[.22, .28, .34], dome=560., key=1250., color=[.79, .9, 1.],
                  angle=[42., 18., -29.]),
}


def emit(event, **fields):
    print("WORKCELL " + json.dumps(dict(event=event, **fields)), flush=True)


def gpu(query):
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"], text=True
    ).strip()


def save_view(output, description, rgb, raw, labels, classes):
    import numpy as np
    from PIL import Image

    if rgb.shape != (360, 640, 3) or raw.shape != (360, 640) or np.std(rgb) < 1:
        raise ValueError(f"Invalid render shape or blank view: {description}")
    mask = np.zeros(raw.shape, dtype=np.uint8)
    for key, item in labels.items():
        name = item.get("class", "") if isinstance(item, dict) else item
        if name in classes:
            mask[raw == int(key)] = classes.index(name)
        elif str(name).lower() not in {"", "background", "unlabelled", "unlabeled"}:
            raise ValueError(f"Unknown semantic class {name!r}")
    if np.unique(mask).size < 3:
        raise ValueError(f"Missing semantic geometry: {description}")
    view = {}
    for name, data, suffix, opts in (("rgb", rgb, "jpg", {"quality": 92}), ("class", mask, "png", {})):
        path = output / f"{description}_{name}.{suffix}"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(data).save(path, **opts)
        view[name] = dict(path=str(path.relative_to(output)),
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return view


def preview_material(stage, path, color, roughness, metallic):
    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def render(job, output):
    import numpy as np
    import omni.replicator.core as rep
    import omni.usd
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade

    stages = omni.usd.get_context()
    stage = stages.get_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    sun = UsdLux.DistantLight.Define(stage, "/World/Key")
    angle = sun.AddRotateXYZOp()
    rep.orchestrator.set_capture_on_play(False)
    materials = {}
    for style, values in APPEARANCES.items():
        materials[style] = {
            "target": preview_material(stage, f"/World/{style}/Part", values["target"],
                                       values["roughness"], values["metallic"]),
            "table": preview_material(stage, f"/World/{style}/Table", values["table"], .6, 0.),
        }
    records = defaultdict(dict)
    def step():
        rep.orchestrator.step(rt_subframes=1, delta_time=0.)

    for start in range(0, len(job["cases"]), BATCH):
        cases = job["cases"][start:start+BATCH]
        for phase in ("images", "goal"):
            products = {}
            bindings = []
            for i, item in enumerate(cases):
                parent = item["parent"]
                prefix = f"/World/Cell_{start}_{phase}_{i}"
                cell = UsdGeom.Xform.Define(stage, prefix)
                layer_key = item["phases"][phase]
                cell.GetPrim().GetReferences().AddReference(str(ROOT / f"seed_{layer_key}.usdc"))
                cell.AddTranslateOp().Set(Gf.Vec3d(25. * i, 0., 0.))
                found = set()
                for prim in Usd.PrimRange(cell.GetPrim()):
                    labels = prim.GetAttribute("semantics:labels:class")
                    classes = labels.Get() if labels else []
                    for label, role in (("table", "table"), (f"m{item['size']}", "target")):
                        if label in (classes or []):
                            bindings.append((prim, role))
                            found.add(role)
                if found != {"table", "target"}:
                    raise ValueError(f"Missing target or table material binding for {parent}")
                for role in job["roles"]:
                    camera = prefix + item["camera_paths"][role]
                    if not stage.GetPrimAtPath(camera).IsA(UsdGeom.Camera):
                        raise ValueError(f"Missing role-authored camera {camera}")
                    rp = rep.create.render_product(camera, tuple(job["size"]))
                    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
                    seg = rep.AnnotatorRegistry.get_annotator(
                        "semantic_segmentation", init_params={"colorize": False, "semanticTypes": ["class"]})
                    rgb.attach([rp])
                    seg.attach([rp])
                    products[parent, role] = (rp, rgb, seg)
            emit("setup", offset=start, phase=phase, products=len(products))
            for style, values in APPEARANCES.items():
                dome.CreateIntensityAttr().Set(values["dome"])
                sun.CreateIntensityAttr().Set(values["key"])
                sun.CreateColorAttr().Set(Gf.Vec3f(*values["color"]))
                angle.Set(Gf.Vec3f(*values["angle"]))
                for prim, role in bindings:
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(materials[style][role])
                for _ in range(5):
                    step()
                tick = monotonic()
                step()
                frames = {}
                for (parent, role), (_, rgb, seg) in products.items():
                    payload = seg.get_data()
                    frames[parent, role] = (np.asarray(rgb.get_data())[:, :, :3].copy(),
                                            np.asarray(payload["data"]).squeeze().copy(),
                                            payload["info"]["idToLabels"])
                elapsed = monotonic() - tick
                for (parent, role), arrays in frames.items():
                    row = records[parent, style].setdefault(phase, {})
                    row[role] = save_view(output, f"{parent}/{style}/{phase}/{role}", *arrays, job["classes"])
                emit("batch", offset=start, phase=phase, appearance=style, parents=len(cases),
                     camera_pairs=len(frames), seconds=elapsed, sampled_vram_mib=int(gpu("memory.used")))
            for rp, rgb, seg in products.values():
                rgb.detach([rp])
                seg.detach([rp])
                rp.destroy()
            for i in range(len(cases)):
                stage.RemovePrim(f"/World/Cell_{start}_{phase}_{i}")
    return [dict(parent=parent, appearance=style, phases=phases)
            for (parent, style), phases in records.items()]


def main():
    started = monotonic()
    emit("board", identity=gpu("name,driver_version,memory.total,memory.used"))
    from isaacsim import SimulationApp

    kit = SimulationApp({"headless": True, "width": 640, "height": 360, "multi_gpu": False,
                         "renderer": "RaytracedLighting",
                         "extra_args": ["--/app/telemetry/enabled=false"]})
    emit("kit_ready", elapsed_s=monotonic() - started)
    try:
        manifest = ROOT / "manifest.json"
        job = json.loads(manifest.read_text())
        output = ROOT / "samples"
        output.mkdir()
        rows = render(job, output)
        (output / "index.json").write_text(json.dumps(dict(shard=job["shard"], appearances=APPEARANCES,
                                                          records=rows), indent=2) + "\n")
        with ZipFile(ROOT / "samples.zip", "w", compression=ZIP_DEFLATED, compresslevel=2) as bundle:
            for path in sorted(output.rglob("*")):
                if path.is_file():
                    bundle.write(path, path.relative_to(output))
        emit("complete", parents=len(job["cases"]), appearance_pairs=len(rows),
             camera_pairs=6 * len(rows), work_s=monotonic() - started)
    except Exception:
        emit("error", traceback=traceback.format_exc())
        raise
    finally:
        kit.close()


if __name__ == "__main__":
    main()
