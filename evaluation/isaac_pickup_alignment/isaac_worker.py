"""One static Replicator capture per light/material combination for eight calibrated poses."""
import json
from pathlib import Path
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

from base_render import capture, emit, gpu

ROOT = Path("/tmp/rc-workcell")
LIGHTS = {
    "warm": ([1., .83, .68], 750., 1900., [18., -38., 22.]),
    "cool": ([.72, .86, 1.], 480., 1100., [38., 22., -35.]),
}
TABLES = {"wood": ([.32, .21, .11], .78), "slate": ([.14, .26, .35], .35)}


def main():
    from isaacsim import SimulationApp
    start = monotonic()
    emit("board", identity=gpu("name,driver_version,memory.total"))
    kit = SimulationApp({"headless":True,"width":640,"height":360,"multi_gpu":False,
                         "renderer":"RaytracedLighting","extra_args":["--/app/telemetry/enabled=false"]})
    emit("kit_ready", elapsed_s=monotonic()-start)
    try:
        import numpy as np
        import omni.replicator.core as rep
        import omni.usd
        from PIL import Image
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
        manifest = json.loads((ROOT/"manifest.json").read_text())
        output = ROOT/"frames"
        output.mkdir()
        stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageMetersPerUnit(stage,1.)
        UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
        dome = UsdLux.DomeLight.Define(stage,"/World/Dome")
        sun = UsdLux.DistantLight.Define(stage,"/World/Sun")
        rotation = sun.AddRotateXYZOp()
        table = UsdShade.Material.Define(stage,"/World/TableMaterial")
        shader = UsdShade.Shader.Define(stage,"/World/TableMaterial/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        color = shader.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f)
        rough = shader.CreateInput("roughness",Sdf.ValueTypeNames.Float)
        table.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),"surface")
        rep.orchestrator.set_capture_on_play(False)
        products = {}
        for case in manifest["cases"]:
            for group, pose in case["poses"].items():
                stem = f"{case['seed']}_{group}"
                prefix = "/World/C"+stem
                cell = UsdGeom.Xform.Define(stage,prefix)
                cell.GetPrim().GetReferences().AddReference(str(ROOT/f"seed_{stem}.usdc"))
                cell.AddTranslateOp().Set(Gf.Vec3d(25.*len(products)/3,0.,0.))
                bound = 0
                for prim in Usd.PrimRange(cell.GetPrim()):
                    labels = prim.GetAttribute("semantics:labels:class")
                    if labels and "table" in (labels.Get() or []):
                        UsdShade.MaterialBindingAPI.Apply(prim).Bind(table)
                        bound += 1
                if not bound:
                    raise ValueError(f"No table surfaces for {stem}")
                for role, camera in pose["cameras"].items():
                    path = prefix+camera["usd_path"]
                    if not stage.GetPrimAtPath(path).IsA(UsdGeom.Camera):
                        raise ValueError(path)
                    rp = rep.create.render_product(path,tuple(manifest["size"]))
                    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
                    sem = rep.AnnotatorRegistry.get_annotator("semantic_segmentation",
                            init_params={"colorize":False,"semanticTypes":["class"]})
                    rgb.attach([rp])
                    sem.attach([rp])
                    products[f"{stem}_{role}"] = rp,rgb,sem
        for lighting,(tint,fill,key,rot) in LIGHTS.items():
            dome.CreateIntensityAttr().Set(fill)
            sun.CreateIntensityAttr().Set(key)
            sun.CreateColorAttr().Set(Gf.Vec3f(*tint))
            rotation.Set(Gf.Vec3f(*rot))
            for material,(albedo,roughness) in TABLES.items():
                color.Set(Gf.Vec3f(*albedo))
                rough.Set(roughness)
                for _ in range(6):
                    rep.orchestrator.step(rt_subframes=1,delta_time=0.)
                for stem,(rgb,raw,labels) in capture(products).items():
                    mask = np.zeros(raw.shape,np.uint8)
                    for key_id, attrs in labels.items():
                        name = attrs.get("class","")
                        if name in manifest["classes"]:
                            mask[raw==int(key_id)] = manifest["classes"].index(name)
                        elif name.lower() not in {"background","unlabelled","unlabeled",""}:
                            raise ValueError(name)
                    if np.unique(mask).size < 3 or np.std(rgb)<1:
                        raise ValueError(stem)
                    for kind,array in (("rgb",rgb),("class",mask)):
                        Image.fromarray(array).save(output/f"{stem}_{lighting}_{material}_{kind}.png")
                emit("capture",lighting=lighting,table=material,views=len(products),
                     light_parameters=LIGHTS[lighting],material_parameters=TABLES[material],
                     vram_mib=gpu("memory.used"))
        with ZipFile(ROOT/"samples.zip","w",compression=ZIP_DEFLATED,compresslevel=1) as archive:
            for path in sorted(output.iterdir()):
                archive.write(path,path.name)
        emit("complete",files=len(list(output.iterdir())))
    finally:
        kit.close()


if __name__ == "__main__":
    main()
