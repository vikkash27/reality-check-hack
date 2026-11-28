"""Score two frozen policies over the same held-out Project Sim tray panel."""

import argparse
from dataclasses import dataclass
import importlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from data_pipeline.sim import engine
from evaluation.challengers.fastener_goals.benchmark import encoded_digest, episode
from evaluation.challengers.nut_pose_scale.bench import Instrument, digest

from .assets import sha
from .panel import pose, task_for


@dataclass(frozen=True)
class Layout:
    name: str
    near: bool
    edge: bool


LAYOUTS = (
    Layout("near-flat", True, False),
    Layout("far-flat", False, False),
    Layout("near-edge", True, True),
)
SEED = 8625100
ROOM = "office"
VARIANTS = ("stock_m24", "nut_shallow_chamfer", "nut_deep_chamfer", "deep_gold_render")
PUBLIC = (("bolt_to_tray", 8625104, "workshop"), ("bolt_and_nut_to_fixture", 8625105, "real_cell"))
TRAY = "tray"
PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
FROZEN = {
    "baseline": "7dc723c6ce81fac35d72a179f6be42bc5663d0c3",
    "candidate": "c11228afb56e525935cc41873a57bb8172a947c1",
}
SOURCE_DIGESTS = {
    "baseline": "89af0a077bef7774df19ccc9b65c1721236b2fda49b2a0c2b17ca6ed2edd18f6",
    "candidate": "0105e898a977efa38b553a51329f9764b6dd77d143bb0742b4754ed30a74850e",
}
CALIBRATION = "Kazybek/dexterous-visionik-v1@ab823f483316f619f091c7a2201249b8ef1f5127"
CALIBRATION_DIGEST = "85e21066286a3c1c6a48f8fffec07c144d89fa162c1d1a4134a7e614fefb2a77"


def transfer_task(tt, layout, part):
    near_xy, far_xy = (.87, -.105), (.695, -.265)
    target, comparison = (near_xy, far_xy) if layout.near else (far_xy, near_xy)
    parts = [
        dict(id=name, part=kind, spawn=dict(xy=xy, jitter=[.008, .009], yaw_deg=yaw,
             yaw_jitter_deg=12, pose=start))
        for name, kind, xy, yaw, start in (
            ("target", part.part_id, target, 35, "on_edge" if layout.edge else "lying"),
            ("comparison", "nut_m30", comparison, -20, "lying"),
            ("ring", "washer_m33", (.565, -.345), 0, "lying"),
        )
    ]
    instruction = ("Put the nut nearer the tray in the tray." if layout.near
                   else "Place the nut farther from the tray into the tray.")
    spec = dict(task_id="projectsim_spatial_tray", kind="tabletop", visibility="public",
                instructions=[instruction], parts=parts, goals=[dict(part="target", seat=TRAY)],
                decoys=[dict(part=name, not_in=list(tt.seats_for(tt.FIXTURE_SPEC, tt.NOMINAL_POSE)))
                        for name in ("comparison", "ring")])
    return tt.TableTask.from_json(spec, default_visibility="public", kit={**tt.KIT, part.part_id: part})


def physical_check(eng, env, layout):
    """Check settled ordering and prove each tray goal by a held, released drop."""
    env.configure_episode("three_view", 1200, None)
    env.render = False
    env.reset(SEED, options={"profile": "public", "room": ROOM})
    part = env.task.part("target").part
    goal = env.task.goals[0]
    tray = env.seats[TRAY]
    start = {name: pose(env, name) for name in env.part_body}
    target_distance, comparison_distance = [
        float(np.linalg.norm(np.array(start[name]["xyz_m"][:2]) - tray.xy))
        for name in ("target", "comparison")
    ]
    margin = (comparison_distance - target_distance) * (1 if layout.near else -1)
    vertical = abs(start["target"]["axis_z"][2])
    if margin < .06 or (vertical > .2 if layout.edge else vertical < .95):
        raise ValueError(f"{layout.name}: ambiguous distance or wrong settled orientation")

    model = env.model
    collider = model.geom("part_target_hit_0")
    inertia = model.body("part_target").inertia.copy()
    mass = env.mass("target")
    clearance = min(tray.half) - part.footprint
    if (collider.type[0] != eng.mujoco.mjtGeom.mjGEOM_MESH or not collider.contype[0]
            or min(inertia) <= 0 or mass <= 0 or clearance <= 0):
        raise ValueError("Invalid nut collider, inertia, mass or tray clearance")

    state_hash = env.state_hash()
    center, rotation = env.seated_pose(goal)
    env._set_part(env.data, "target", center + [0, 0, .025], rotation)
    eng.mujoco.mj_forward(model, env.data)
    rest = eng.schema.JointDelta(values=[0.] * 6, gripper=1.)
    for _ in range(60):
        result = env.step(rest)
        if result.done:
            break
    final = env.last_eval.goals[0]
    if not result.success or not final.pose_ok or not final.released or not final.at_rest:
        raise ValueError(f"{layout.name}/{part.part_id}: 25 mm tray drop failed to settle")

    return dict(
        initial_state=state_hash, start=start, target_distance_m=target_distance,
        comparison_distance_m=comparison_distance, distance_margin_m=margin,
        fixture_pose=[env.fixture_pose.x, env.fixture_pose.y, env.fixture_pose.yaw],
        across_flats_mm=1000 * part.across_flats, thickness_mm=1000 * part.thickness,
        visual_bore_mm=1000 * part.hole, mass_g=1000 * mass, inertia_kg_m2=inertia.tolist(),
        collider="single active exterior mesh convex hull, bore filled for contact",
        collider_friction=collider.friction.tolist(), conservative_tray_clearance_mm=1000 * clearance,
        drop_height_mm=25, drop_steps_to_hold=env.step_count, drop_terminal_pose=pose(env, "target"),
    )


def measure(eng, env, constructor, seed, room):
    started = time.perf_counter()
    policy = constructor()
    policy.load()
    load_seconds = time.perf_counter() - started
    meter = Instrument(env)
    env.step = meter.step
    initial = {}
    act = policy.act

    def record(packet):
        if packet["step"] == 0:
            for field in ("images", "goal", "proprio"):
                initial[field] = encoded_digest(packet[field])
        return act(packet)

    policy.act = record
    row = episode(eng, env, policy, room, seed, "anonymous")
    row.update(initial=initial, pinch_steps=dict(meter.pinch_steps), pinch_lift_mm=meter.lift_mm,
               clamps=dict(meter.clamps), stop=env.protective_stop, safety_peaks=env.safety_peaks,
               final_poses={part: pose(env, part) for part in env.part_body}, load_s=round(load_seconds, 4),
               decoys_clear=env.last_eval.decoys_clear, hold_steps=env.hold)
    return row


def clear_initial_edge_hint():
    """Diagnostic intervention. A wrist fit can still select edge recovery."""
    from fastener_goals.policy import GroundedNut

    reset = GroundedNut.reset_constraint

    def reset_without_edge_hint(self, obs, command, placement):
        reset(self, obs, command, placement)
        self.edge_yaw = None

    GroundedNut.reset_constraint = reset_without_edge_hint


def score(args):
    cv2.setNumThreads(1)
    os.environ["RC_SAFETY_STOP"] = "enforce"
    os.environ["RC_WEIGHTS_DIR"] = str(args.weights.resolve())
    eng = engine.load(args.engine)
    from rc_engine.tasks import tabletop as tt

    source = args.source.resolve()
    source_digest, weights_digest = digest(source), digest(args.weights)
    if source_digest != SOURCE_DIGESTS[args.arm] or weights_digest != CALIBRATION_DIGEST:
        raise ValueError("Expected byte-identical frozen source and calibration")
    sys.path.insert(0, str(source))
    module, name = json.loads((source / "manifest.json").read_text())["entry_point"].split(":")
    constructor = getattr(importlib.import_module(module), name)
    if args.diagnose_edge_hint:
        clear_initial_edge_hint()
    runtime = engine.provenance(eng)
    if runtime["bundle_published_from"] != PACK:
        raise ValueError("Unexpected participant pack revision")
    assets_json = args.assets / "assets.json"
    saved = {row["id"]: row for row in json.loads(assets_json.read_text())["assets"]}
    parts = {"stock_m24": tt.KIT["nut_m24"]}
    for variant in VARIANTS[1:3]:
        parts[variant] = task_for(tt, saved[variant], args.assets).part("nut").part
    parts["deep_gold_render"] = parts["nut_deep_chamfer"]
    report = dict(arm=args.arm, revision=FROZEN[args.arm], source_sha256=source_digest,
                  calibration=CALIBRATION, weights_sha256=weights_digest,
                  assets_sha256=sha(assets_json), runtime=dict(runtime, engine_tree_sha256=digest(eng.dir)),
                  opencv=cv2.__version__, safety="enforce", training_eligible=False, cases={})
    if args.diagnose_edge_hint:
        report["intervention"] = "clear initial side-view edge heading, keep normal wrist refinement"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_suffix(".partial")
    if args.out.exists() or partial.exists():
        raise FileExistsError(args.out)
    started = time.perf_counter()

    def save(case, row):
        report["cases"][case] = row
        report["wall_s"] = round(time.perf_counter() - started, 2)
        partial.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(args.arm, case, row["success"], round(row["score"], 3), row["steps"], row["reason"], flush=True)

    for task, seed, room in (() if args.diagnose_edge_hint else PUBLIC):
        env = eng.TabletopEnv(task)
        try:
            save(task, measure(eng, env, constructor, seed, room))
        finally:
            env.close()

    for layout in LAYOUTS:
        for name, part in parts.items():
            if args.diagnose_edge_hint and (layout.edge or name == "deep_gold_render"):
                continue
            env = eng.TabletopEnv(transfer_task(tt, layout, part))
            try:
                if name == "deep_gold_render":
                    # Edit only the defaults that are copied and tinted during every native reset.
                    material = env.model.material("mat_target").id
                    _light, _diffuse, _specular, _ambient, _head, rgba, spec, shine = env._visual_defaults
                    rgba[material, :3], spec[material], shine[material] = [.67, .45, .19], .55, .36
                check = physical_check(eng, env, layout)
                row = measure(eng, env, constructor, SEED, ROOM)
                if row["initial_state"] != check["initial_state"]:
                    raise ValueError("Rollout reset differs from prevalidated physics reset")
                save(f"{layout.name}/{name}", dict(**row, physics=check))
            finally:
                env.close()
    partial.rename(args.out)


def evidence(row):
    return {key: row[key] for key in (
        "score", "success", "steps", "applied_sha256", "reason", "selected",
        "stages", "first_contact", "pinch_steps", "stop", "clamps", "decoys_clear",
        "final", "load_s", "in_process_act_s",
    )}


def require_same_reset(label, old, new):
    for field in ("seed", "room", "initial_state", "initial", "instruction", "physics"):
        if old.get(field) != new.get(field):
            raise ValueError(f"Paired reset mismatch: {label}/{field}")


def compare(baseline_path, candidate_path, out, diagnostic_path=None):
    baseline, candidate = [json.loads(path.read_text()) for path in (baseline_path, candidate_path)]
    for arm, report in (("baseline", baseline), ("candidate", candidate)):
        if (report["arm"] != arm or report["revision"] != FROZEN[arm]
                or report["source_sha256"] != SOURCE_DIGESTS[arm]):
            raise ValueError("Unexpected policy identity")
    inputs = ("calibration", "weights_sha256", "assets_sha256", "runtime", "opencv", "safety")
    for field in inputs:
        if baseline[field] != candidate[field]:
            raise ValueError(f"Paired input mismatch: {field}")
    expected = {name for name, _, _ in PUBLIC}
    expected.update(f"{layout.name}/{variant}" for layout in LAYOUTS for variant in VARIANTS)
    if any(report["cases"].keys() != expected or "intervention" in report for report in (baseline, candidate)):
        raise ValueError("Paired case list mismatch")

    for report in (baseline, candidate):
        for layout in LAYOUTS:
            grey, gold = [report["cases"][f"{layout.name}/{name}"] for name in VARIANTS[2:]]
            if (grey["physics"] != gold["physics"]
                    or grey["initial"]["proprio"] != gold["initial"]["proprio"]
                    or any(grey["initial"][field] == gold["initial"][field] for field in ("images", "goal"))):
                raise ValueError("Render-only pair must change both images and preserve physics")

    report = dict(
        inputs={key: candidate[key] for key in inputs},
        arms={item["arm"]: {key: item[key] for key in ("revision", "source_sha256", "wall_s")}
              for item in (baseline, candidate)},
        training_eligible=False,
        cases={},
    )
    report["inputs"]["runtime"] = {key: value for key, value in candidate["runtime"].items()
                                   if key != "engine_dir"}
    for label, old in baseline["cases"].items():
        new = candidate["cases"][label]
        require_same_reset(label, old, new)
        pair = dict(
            seed=new["seed"], room=new["room"], instruction=new["instruction"],
            reset_state=new["initial_state"], reset_wire=new["initial"],
            applied_actions_equal=old["applied_sha256"] == new["applied_sha256"],
            baseline=evidence(old), candidate=evidence(new),
        )
        if "/" not in label and (not pair["applied_actions_equal"] or old["score"] != new["score"]
                                 or old["success"] != new["success"]):
            raise ValueError(f"Stock public guard regressed: {label}")
        if "physics" in new:
            pair["physics"] = new["physics"]
        report["cases"][label] = pair
    if diagnostic_path:
        diagnostic = json.loads(diagnostic_path.read_text())
        for field in ("revision", "source_sha256", *inputs):
            if diagnostic[field] != candidate[field]:
                raise ValueError(f"Diagnostic input mismatch: {field}")
        labels = {f"{layout.name}/{variant}" for layout in LAYOUTS if not layout.edge for variant in VARIANTS[:3]}
        if diagnostic["cases"].keys() != labels:
            raise ValueError("Diagnostic case list mismatch")
        report["diagnostic"] = dict(intervention=diagnostic["intervention"], cases={})
        for label, measured in diagnostic["cases"].items():
            require_same_reset(label, candidate["cases"][label], measured)
            report["diagnostic"]["cases"][label] = evidence(measured)
    with out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    run_cli = sub.add_parser("run")
    run_cli.add_argument("--arm", choices=FROZEN, required=True)
    run_cli.add_argument("--diagnose-edge-hint", action="store_true",
                         help="Run the candidate's post-hoc flat-case diagnostic")
    for flag in ("assets", "source", "weights", "engine", "out"):
        run_cli.add_argument("--" + flag, type=Path, required=True)
    compare_cli = sub.add_parser("compare")
    for arg in ("baseline", "candidate", "out"):
        compare_cli.add_argument(arg, type=Path)
    compare_cli.add_argument("--diagnostic", type=Path)
    args = cli.parse_args()
    if args.command == "run":
        if args.diagnose_edge_hint and args.arm != "candidate":
            cli.error("edge-hint diagnostic requires the pinned candidate")
        score(args)
    else:
        compare(args.baseline, args.candidate, args.out, args.diagnostic)


if __name__ == "__main__":
    main()
