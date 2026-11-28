"""Headless Isaac worker. Only local USD assets and public-seed reference masks."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
from time import monotonic
from zipfile import ZipFile

ROOT = Path("/tmp/rc-workcell")
OUT = ROOT / "samples"
STEPS = 24


def emit(event, **fields):
    print("WORKCELL " + json.dumps(dict(event=event, **fields)), flush=True)


def gpu(query):
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"], text=True
    ).strip()


def capture(products):
    import numpy as np
    frames = {}
    for key, (_, rgb, sem) in products.items():
        pixels = np.asarray(rgb.get_data())
        payload = sem.get_data()
        mask = np.asarray(payload["data"]).squeeze()
        if pixels.shape[:2] != (360, 640) or mask.shape != (360, 640):
            raise ValueError(f"{key}: RGB {pixels.shape}, mask {mask.shape}")
        frames[key] = (pixels[:, :, :3], mask, payload["info"]["idToLabels"])
    return frames


def save_frames(frames, manifest, count, frame):
    import numpy as np
    from PIL import Image
    rows = []
    for (seed, role), (rgb, raw_mask, labels) in frames.items():
        stem = f"cells{count}_seed{seed}_{role}_step{frame:02d}"
        classes = manifest["classes"]
        mapped = np.zeros(raw_mask.shape, dtype=np.uint8)
        for raw, desc in labels.items():
            name = desc.get("class", "") if isinstance(desc, dict) else desc
            if name in classes:
                mapped[raw_mask == int(raw)] = classes.index(name)
            elif str(name).lower() not in {"", "background", "unlabelled", "unlabeled"}:
                raise ValueError(f"Unknown class {raw}: {desc}")
        rgb = np.ascontiguousarray(rgb)
        if np.std(rgb) < 1 or np.unique(mapped).size < 3:
            raise ValueError(f"Empty frame {stem}; labels={labels}")
        Image.fromarray(rgb).save(OUT / (stem + "_rgb.png"))
        Image.fromarray(mapped).save(OUT / (stem + "_class.png"))
        row = dict(seed=seed, role=role, step=frame, stem=stem,
                   rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                   class_pixels=dict(zip(classes, np.bincount(mapped.ravel(), minlength=len(classes)).tolist())))
        if frame == 0:
            ref = np.asarray(Image.open(ROOT / f"reference_{seed}_{role}.png"))
            row["reference_overlap"] = {}
            for i, name in enumerate(classes[1:], start=1):
                pred, truth = mapped == i, ref == i
                union = int((pred | truth).sum())
                row["reference_overlap"][name] = dict(isaac_px=int(pred.sum()), mujoco_px=int(truth.sum()),
                                                      intersection_px=int((pred & truth).sum()), union_px=union)
        rows.append(row)
    return rows


def main():
    started = monotonic()
    emit("board", identity=gpu("name,driver_version,memory.total,memory.used"))
    from isaacsim import SimulationApp
    kit = SimulationApp({"headless": True, "width": 640, "height": 360, "multi_gpu": False,
                         "renderer": "RaytracedLighting",
                         "extra_args": ["--/app/telemetry/enabled=false"]})
    emit("kit_ready", elapsed_s=monotonic() - started)
    try:
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom, UsdLux

        manifest = json.loads((ROOT / "manifest.json").read_text())
        OUT.mkdir(exist_ok=True)
        stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
        dome.CreateIntensityAttr(850.)
        sun = UsdLux.DistantLight.Define(stage, "/World/Key")
        sun.CreateIntensityAttr(1700.)
        sun.AddRotateXYZOp().Set(Gf.Vec3f(25, -35, 30))
        rep.orchestrator.set_capture_on_play(False)
        def step():
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0)
        drives = {}
        for count in (1, 4):
            products = {}
            for i, rec in enumerate(manifest["seeds"][:count]):
                seed = rec["seed"]
                root = f"/World/Env{i}"
                if seed not in drives:
                    cell = UsdGeom.Xform.Define(stage, root)
                    cell.GetPrim().GetReferences().AddReference(str(ROOT / f"seed_{seed}.usdc"))
                    cell.AddTranslateOp().Set(Gf.Vec3d(i*25., 0, 0))
                    shoulder = stage.GetPrimAtPath(root + manifest["shoulder_path"])
                    drives[seed] = UsdGeom.Xformable(shoulder).AddRotateZOp(opSuffix="sweep")
                drives[seed].Set(0.)
                for role in manifest["roles"]:
                    path = root + manifest["cameras"][role]
                    if not stage.GetPrimAtPath(path).IsA(UsdGeom.Camera):
                        raise ValueError(f"missing camera {path}")
                    rp = rep.create.render_product(path, tuple(manifest["size"]))
                    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
                    sem = rep.AnnotatorRegistry.get_annotator("semantic_segmentation",
                                init_params={"colorize": False, "semanticTypes": ["class"]})
                    rgb.attach([rp])
                    sem.attach([rp])
                    products[seed, role] = (rp, rgb, sem)
            emit("warmup", environments=count, products=len(products))
            for _ in range(6):
                step()
            rows = save_frames(capture(products), manifest, count, 0)
            tick = monotonic()
            for j in range(1, STEPS+1):
                angle = 3. * math.sin(0.5 * math.pi * j / STEPS)
                for op in drives.values():
                    op.Set(angle)
                step()
                frames = capture(products)
            duration = monotonic() - tick
            rows.extend(save_frames(frames, manifest, count, STEPS))
            emit("measurement", environments=count, camera_products=len(products), steps=STEPS,
                 rgb_mask_pairs=STEPS*len(products), elapsed_s=duration,
                 pairs_per_s=STEPS*len(products)/duration, sampled_vram_mib=int(gpu("memory.used")),
                 samples=rows)
            for rp, rgb, sem in products.values():
                rgb.detach([rp])
                sem.detach([rp])
                rp.destroy()
        with ZipFile(ROOT / "samples.zip", "w") as z:
            for path in sorted(OUT.glob("*.png")):
                z.write(path, path.name)
        emit("complete", sample_pngs=len(list(OUT.glob("*.png"))))
    finally:
        kit.close()


if __name__ == "__main__":
    main()
