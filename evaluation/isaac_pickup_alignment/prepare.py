"""Export four public reset/goal pairs with exact calibrated optics and evaluator-only truth."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
from pxr import Sdf, Usd

from data_pipeline.sim.engine import load, provenance
from infra.modal import isaac_workcell_prepare as conversion

SEEDS = tuple(range(98175000, 98175004))
PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
CLASSES = (
    "background",
    "table",
    "pedestal",
    "arm",
    "gripper",
    "fixture",
    "bolt",
    "washer",
    "nut",
)
TASK = "bolt_to_tray"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(out, engine):
    eng = load(engine)
    source = provenance(eng)
    if source["bundle_published_from"] != PACK:
        raise ValueError("Expected the current portal pack")
    out.mkdir(parents=True, exist_ok=False)
    pack = out / "pack"
    pack.mkdir()
    roles = conversion.ROLES
    report = {
        "seeds": SEEDS,
        "split": "transfer_only",
        "task": TASK,
        "engine": source,
        "classes": CLASSES,
        "roles": roles,
        "size": conversion.SIZE,
        "usd": Usd.GetVersion(),
        "cases": [],
    }
    public = {}
    assets = eng.dir / "rc_engine/assets"
    filenames = [
        "tasks/bolt_to_tray.json",
        "fasteners/bolt_m30x100.obj",
        "fasteners/washer_m33.obj",
    ]
    report["asset_sha256"] = {name: digest(assets / name) for name in filenames}
    env = eng.TabletopEnv(TASK)
    original_class = conversion.geom_class
    original_classes = conversion.CLASSES
    conversion.CLASSES = CLASSES
    try:
        for seed in SEEDS:
            raw = env.reset(seed)
            m, d = env.model, env.data
            target = env.task.goals[0].part

            # On this task the four clutter identities are nuts, even on washer starts.
            def label(model, geom):
                body = model.body(int(model.geom_bodyid[geom])).name
                if body.startswith("part_clutter"):
                    return "nut"
                return original_class(model, geom)

            conversion.geom_class = label
            layout = conversion.prototype(pack, m, eng.mujoco)
            b = env.part_body[target]
            joints = [
                {
                    "name": m.joint(i).name,
                    "type": eng.mujoco.mjtJoint(m.jnt_type[i]).name,
                }
                for i in range(m.njnt)
            ]
            case = {
                "seed": seed,
                "target": target,
                "asset": env._parts[target].part.part_id,
                "target_visual_meshes": [
                    m.mesh(m.geom_dataid[i]).name
                    for i in range(m.ngeom)
                    if m.geom_bodyid[i] == b
                    and m.geom_group[i] < 3
                    and m.geom_dataid[i] >= 0
                ],
                "nq": m.nq,
                "nv": m.nv,
                "nu": m.nu,
                "joints": joints,
                "poses": {},
            }
            public[str(seed)] = {
                "instruction": env.spec.sentence(),
                "proprio": eng.schema.encode_proprio(raw),
            }
            prototype = f"prototype_{seed}.usdc"
            for group, state, frames in (
                ("current", d, raw.images),
                ("goal", env._goal_data, env.episode_goal.frames()),
            ):
                eng.mujoco.mj_forward(m, state)
                proxy = SimpleNamespace(
                    model=m,
                    data=state,
                    part_body=env.part_body,
                    active_clutter=env.active_clutter,
                    tip=env.tip,
                )
                stem = f"{seed}_{group}"
                fk = conversion.export_seed(pack, proxy, eng, stem, layout)
                layer = Sdf.Layer.FindOrOpen(str(pack / f"seed_{stem}.usdc"))
                layer.UpdateExternalReference("./prototype.usdc", "./" + prototype)
                layer.Save()
                cameras = {}
                for role in roles:
                    i = m.camera(role).id
                    cameras[role] = {
                        "usd_path": layout[1][role].removeprefix("/Cell"),
                        "position": state.cam_xpos[i].tolist(),
                        "rotation": state.cam_xmat[i].reshape(3, 3).tolist(),
                        "fovy": float(m.cam_fovy[i]),
                    }
                    Image.fromarray(frames[role]).save(
                        out / f"{stem}_{role}_native.png"
                    )
                case["poses"][group] = {
                    "cameras": cameras,
                    "xyz": state.xpos[b].tolist(),
                    "rotation": state.xmat[b].reshape(3, 3).tolist(),
                    "fk": fk,
                    "qpos_sha256": hashlib.sha256(state.qpos.tobytes()).hexdigest(),
                }
            (pack / "prototype.usdc").rename(pack / prototype)
            report["cases"].append(case)
            print("Prepared", seed, target, case["target_visual_meshes"], flush=True)
    finally:
        env.close()
        conversion.geom_class = original_class
        conversion.CLASSES = original_classes
    base = Path(conversion.__file__).with_name("isaac_workcell_worker.py")
    (pack / "base_render.py").write_bytes(base.read_bytes())
    report["files"] = {p.name: digest(p) for p in sorted(pack.iterdir())}
    (pack / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "public.json").write_text(json.dumps(public, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("engine", type=Path)
    args = p.parse_args()
    prepare(args.out.resolve(), args.engine)
