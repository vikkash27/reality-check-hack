"""Standalone Isaac Sim test of an event bolt visual and independent camera environments."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
from time import monotonic
import zlib


def emit(event, **fields):
    print("PILOT " + json.dumps(dict(event=event, **fields)), flush=True)


def screenshot(rgb):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    height, width, _ = rgb.shape
    rows = b"".join(b"\0" + row.tobytes() for row in rgb)
    data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", width,height,8,2,0,0,0)) +
            chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
    Path("/tmp/rc-capture.png").write_bytes(data)


def main():
    start = monotonic()
    emit("gpu_before", identity=subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv,noheader,nounits"],text=True).strip())
    from isaacsim import SimulationApp
    kit = SimulationApp({"headless": True, "width": 640, "height": 360, "multi_gpu": False,
                         "renderer": "RaytracedLighting", "extra_args": ["--/app/telemetry/enabled=false"]})
    emit("kit_ready", startup_s=monotonic()-start)
    try:
        import carb
        import numpy as np
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd
        from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics
        from pxr import Usd

        stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        carb.settings.get_settings().set_bool("/physics/updateToUsd", True)
        scene = UsdPhysics.Scene.Define(stage, "/World/Physics")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        scene.CreateGravityMagnitudeAttr(9.81)
        lamp = UsdLux.DomeLight.Define(stage, "/World/Light")
        lamp.CreateIntensityAttr(1000.)
        UsdGeom.Xform.Define(stage, "/World/Env0")
        cube = UsdGeom.Cube.Define(stage, "/World/Env0/Ground")
        cube.CreateSizeAttr(1.)
        cube.AddTranslateOp().Set(Gf.Vec3d(0, 0, -.025))
        cube.AddScaleOp().Set(Gf.Vec3f(.65,.50,.05))
        cube.CreateDisplayColorAttr([(.15,.28,.31)])
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        mesh = UsdGeom.Mesh.Define(stage, "/World/Env0/Bolt")
        vertices, indices, counts = [], [], []
        for line in Path("/tmp/rc-bolt.obj").read_text().splitlines():
            items = line.split()
            if not items:
                continue
            if items[0] == "v":
                vertices.append(tuple(map(float, items[1:4])))
            elif items[0] == "f":
                counts.append(len(items)-1)
                indices.extend(int(v.split("/")[0])-1 for v in items[1:])
        mesh.CreatePointsAttr(vertices)
        mesh.CreateFaceVertexIndicesAttr(indices)
        mesh.CreateFaceVertexCountsAttr(counts)
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDisplayColorAttr([(.60,.61,.63)])
        mesh.AddTranslateOp().Set(Gf.Vec3d(0, 0, .16))
        UsdPhysics.RigidBodyAPI.Apply(mesh.GetPrim())
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        UsdPhysics.MassAPI.Apply(mesh.GetPrim()).CreateMassAttr(.065)

        camera = UsdGeom.Camera.Define(stage, "/World/Env0/Camera")
        camera.CreateClippingRangeAttr((.01, 10.))
        camera.CreateFocalLengthAttr(28.)
        transform = Gf.Matrix4d().SetLookAt(Gf.Vec3d(.31,-.43,.33), Gf.Vec3d(0,0,.07), Gf.Vec3d(0,0,1))
        camera.AddTransformOp().Set(transform.GetInverse())
        emit("scene", vertices=len(vertices), faces=len(counts))
        timeline = omni.timeline.get_timeline_interface()
        timeline.play()

        for num in (1, 4):
            if num == 4:
                layer = stage.GetRootLayer()
                for i in range(1, num):
                    path = Sdf.Path(f"/World/Env{i}")
                    Sdf.CopySpec(layer, Sdf.Path("/World/Env0"), layer, path)
                    prim = stage.GetPrimAtPath(path)
                    UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(i*2.,0,0))
            products, annotators = [], []
            for i in range(num):
                product = rep.create.render_product(f"/World/Env{i}/Camera", (640, 360))
                annotator = rep.AnnotatorRegistry.get_annotator("rgb")
                annotator.attach([product])
                products.append(product)
                annotators.append(annotator)
            emit("capture_start", environments=num)
            for _ in range(4):
                rep.orchestrator.step(rt_subframes=1, delta_time=1./60, pause_timeline=False)
            tick = monotonic()
            hashes = []
            for i in range(30):
                rep.orchestrator.step(rt_subframes=1, delta_time=1./60, pause_timeline=False)
                frames = [np.asarray(a.get_data()) for a in annotators]
                if any(f.shape[:2] != (360, 640) for f in frames):
                    raise RuntimeError(f"Unexpected capture shapes: {[f.shape for f in frames]}")
                hashes.append(hashlib.sha256(frames[0].tobytes()).hexdigest())
            duration = monotonic()-tick
            rgb = frames[0][:,:,:3]
            if np.std(rgb) < 1:
                raise RuntimeError("Empty RGB capture")
            heights = []
            for i in range(num):
                cache = UsdGeom.XformCache(Usd.TimeCode.Default())
                pose = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(f"/World/Env{i}/Bolt"))
                heights.append(pose.ExtractTranslation()[2])
            emit("measurement", environments=num, rendered_steps=30, captures=num*30,
                 elapsed_s=duration, aggregate_camera_fps=num*30/duration,
                 distinct_frame_hashes=len(set(hashes)), rgb_std=float(np.std(rgb)), final_bolt_z_m=heights,
                 sampled_gpu_used_mib=int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.used",
                     "--format=csv,noheader,nounits"], text=True).strip().splitlines()[0]))
            if num == 1:
                screenshot(rgb)
            for a,p in zip(annotators, products):
                a.detach([p])
                p.destroy()
        emit("completed")
    finally:
        kit.close()


if __name__ == "__main__":
    main()
