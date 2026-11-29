"""Evaluator-only exact-scene observations through the real generic controller."""

import argparse
import io
import json
import os
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .coverage import ROOT, file_hashes, sha, verify_pack
from .coverage_batch import save

ROLES = ("wrist", "left", "right")
SEED = 900000


def setup(source, pack):
    for directory in (
        pack / "runner",
        pack / "engine",
        pack / "starter/rc_sdk",
        source,
    ):
        sys.path.insert(0, str(directory))
    os.environ.update(RC_SAFETY_STOP="enforce", RC_RENDER_OFFSAMPLES="0")


class ExactObservationController:
    def __init__(self, module):
        self.module = module
        self.policy = module.TrainedGenericPolicy()
        self.policy.episode = None
        self.policy._observe = self._observe
        self.skill_trace = []

    def _observe(self, _obs, *, all_views):
        policy = self.policy
        policy.current = self.current_views
        policy.goals = self.goal_views
        policy.goal_parts = self.goal_parts
        policy.transform = self.transform

    def act(
        self,
        observation,
        *,
        current_views,
        goal_views,
        current_parts,
        goal_parts,
        fixture_to_base,
        exact_plan,
    ):
        self.current_views = current_views
        self.goal_views = goal_views
        self.goal_parts = goal_parts
        self.transform = fixture_to_base

        def localize(views):
            return current_parts if views is current_views else goal_parts

        def plan(*_args, completed=()):
            done = {assignment.source_class for assignment in completed}
            return [
                assignment
                for assignment in exact_plan
                if assignment.source_class not in done
            ]

        skill_act = self.module.GenericSkill.act

        def traced_skill_act(skill, *args, **kwargs):
            entered = skill.stage
            action = skill_act(skill, *args, **kwargs)
            self.skill_trace.append(
                {
                    "step": observation["step"],
                    "part": skill.name,
                    "stage_before": entered,
                    "stage_after": skill.stage,
                    "failed": skill.failed,
                    "done": skill.done,
                    "reason": skill.reason,
                    "grip": skill.grip,
                }
            )
            return action

        with (
            patch.object(self.module, "_localize", side_effect=localize),
            patch.object(self.module, "infer_assignments", side_effect=plan),
            patch.object(self.module.GenericSkill, "act", new=traced_skill_act),
        ):
            return self.policy.act(observation)

    def diagnostics(self):
        return self.policy.diagnostics()


class ExactScene:
    def __init__(self, env, skills, goal_assignment):
        self.env, self.sk, self.ga = env, skills, goal_assignment
        fixture = env.fixture_pose
        self.rotation = skills.rz(fixture.yaw)
        self.world_to_base = np.array([0.0, 0.0, skills.TABLE_Z])
        self.translation = np.array([fixture.x, fixture.y, 0.0]) + self.world_to_base
        self.parts = {p.part.part_id: p.name for p in env.task.parts}
        self.part_classes = {name: kind for kind, name in self.parts.items()}
        if len(self.parts) != len(env.task.parts):
            raise ValueError(
                "Exact diagnostic requires distinct part IDs in this panel"
            )
        self.goal_parts = self.part_map(env._goal_data)
        self.current_active = None
        self.stage = "observe"

    def part_map(self, data):
        parts = {}
        for kind in self.parts:
            pose = self.pose(kind, data)
            part = self.ga.Part(
                self.rotation.T @ (pose.center - self.translation), 1.0, []
            )
            part.axis = pose.axis
            parts[kind] = part
        return parts

    def pose(self, kind, data=None):
        center, rotation = self.env.part_pose(self.parts[kind], data)
        center += self.world_to_base
        if kind.startswith("bolt"):
            axis = rotation[:, 0]
            mode = "side" if abs(axis[2]) < 0.32 else "leaning"
            if abs(axis[2]) > 0.96:
                mode = "upright"
            return self.sk.PartPose(center, axis, mode)
        axis = rotation[:, 2]
        return self.sk.PartPose(
            center, axis, "flat", float(np.arctan2(rotation[1, 0], rotation[0, 0]))
        )

    def plan(self):
        current = self.part_map(self.env.data)
        tasks = []
        for order, goal in enumerate(self.env.task.goals):
            kind = self.part_classes[goal.part]
            support = self.part_classes[goal.on] if goal.on else None
            body_goal = self.goal_parts[kind].xyz
            if not goal.seat:
                seat, target, placement = f"on:{support}", body_goal, "over_shank"
            else:
                seat = goal.seat
                geometry = self.env.seats[seat]
                if seat == "tray":
                    target = [*body_goal[:2], geometry.floor_z]
                    placement = "standing_on_head" if goal.pose == "standing" else "any"
                else:
                    target = [
                        *self.env.fixture_pose.to_local(geometry.xy),
                        geometry.top_z,
                    ]
                    placement = (
                        "flat_over_bore" if kind.startswith("washer") else "inserted"
                    )
            tasks.append(
                self.ga.Assignment(
                    kind,
                    tuple(current[kind].xyz),
                    seat,
                    tuple(target),
                    placement,
                    1.0,
                    order,
                    support,
                )
            )
        return tasks

    def camera(self, role, _view=None, _registration=None, _proprio=None):
        cam = self.env.model.camera(role).id
        data = self.env.data
        axes = data.cam_xmat[cam].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        focal = 180 / np.tan(np.radians(self.env.model.cam_fovy[cam]) / 2)
        return self.sk.Camera(data.cam_xpos[cam] + self.world_to_base, axes, focal)

    def views(self):
        points = np.zeros((14, 3))
        for name, i in self.sk.SEAT_KPT.items():
            seat = self.env.seats[name]
            points[i] = np.array([*seat.xy, seat.top_z]) + self.world_to_base
        for i, corner in enumerate(self.sk.TRAY_CORNERS, 10):
            points[i] = (
                self.rotation @ np.r_[corner, self.sk.TRAY_WALL_HEIGHT]
                + self.translation
            )
        result = {}
        for role in ROLES:
            sensor = self.camera(role)
            detections = []
            for kind in self.parts:
                detection = {"class_name": kind, "confidence": 1.0}
                if self.stage in {"lift", "carry", "regrasp"}:
                    center = sensor.pixels(self.pose(kind).center)
                    mask = np.zeros((360, 640), dtype=bool)
                    if np.isfinite(center).all():
                        u, v = np.rint(center).astype(int)
                        if 1 <= u < 639 and 1 <= v < 359:
                            mask[v - 1 : v + 2, u - 1 : u + 2] = True
                    detection["mask"] = mask
                detections.append(detection)
            axes = sensor.axes.T
            reg = {
                "rotation": axes @ self.rotation,
                "translation": axes @ (self.translation - sensor.eye),
                "focal": sensor.focal,
                "inliers": 14,
                "reprojection_rmse_px": 0.0,
            }
            keypoints = np.c_[[sensor.pixels(point) for point in points], np.ones(14)]
            result[role] = {
                "camera_from_fixture": reg,
                "fixture_keypoints": keypoints,
                "detections": detections,
            }
        return result

    def find(self, _view, camera, kind, prior, radius):
        if kind not in self.parts or camera is None:
            return None
        pose = self.pose(kind)
        point = pose.center
        active = self.current_active
        if active and active.source_class == kind and kind.startswith("bolt"):
            if self.stage == "verify" and active.seat_name.startswith("bore_"):
                point = (
                    self.env.bolt_points(self.parts[kind])["head"] + self.world_to_base
                )
            elif self.stage in {
                "lift",
                "carry",
                "align",
                "insert",
                "release",
                "recover",
            }:
                uv = self.sk._bolt_silhouette_center(
                    camera, self.sk.BOLTS[kind], point, pose.axis
                )
                point = None
        if point is not None:
            uv = camera.pixels(point)
        depth = (prior - camera.eye) @ camera.axes[:, 2]
        if depth <= 0.05 or not np.isfinite(uv).all():
            return None
        if np.linalg.norm(uv - camera.pixels(prior)) >= max(
            10.0, radius * camera.focal / depth
        ):
            return None
        return uv, {"class_name": kind, "confidence": 1.0}


def phase(reason, stage):
    reason = reason or ""
    if "watchdog" in reason:
        return "timeout"
    if "empty_grasp" in reason or "assigned_part_pose" in reason or "regrasp" in reason:
        return "grasp"
    if "unverified" in reason:
        return "verify"
    if "stall" in reason or "servo_evidence" in reason:
        return "place"
    if "waypoint_timeout_" in reason:
        stage = reason.split("waypoint_timeout_")[-1]
    return {
        "localize": "grasp",
        "approach": "grasp",
        "descend": "grasp",
        "close": "grasp",
        "lift": "transport",
        "carry": "transport",
        "laydown": "transport",
        "recover": "transport",
        "align": "place",
        "insert": "place",
        "release": "place",
        "retreat": "place",
        "verify": "verify",
    }.get(stage, "unknown")


def run_case(task, source, pack, bundle, trace_motion, seed=SEED, panel="held_out"):
    setup(source, pack)
    from evaluation.challengers.modular_scripted import generic_policy as policy
    from evaluation.challengers.modular_scripted import generic_skills as skills
    from evaluation.challengers.modular_scripted import goal_assignment as assignment
    from rc_engine import schema
    from rc_engine.packs import load_packs
    from rc_engine.tasks import Catalog, builtin_catalog
    from rc_runner import motion

    catalog = builtin_catalog() if panel == "public" else Catalog()
    if panel != "public":
        load_packs(bundle / "packs/coverage", catalog)
    env = catalog.make(task)
    env.configure_episode("three_view", 1200, None)
    env.render = False
    started = time.monotonic()
    clamps, holds, events, measures = {}, {}, [], []
    result = None
    row = {
        "task": task,
        "seed": seed,
        "panel": panel,
        "success": False,
        "precision": None,
        "score": None,
        "steps": 0,
        "failure_category": "unknown",
        "end_reason": "runtime_error",
    }
    try:
        obs = env.reset(
            seed, options={"profile": "public" if panel == "public" else "eval"}
        )
        scene, driver = (
            ExactScene(env, skills, assignment),
            ExactObservationController(policy),
        )
        np.testing.assert_allclose(
            env.data.site_xpos[env.tip] + scene.world_to_base, obs.ee_pos, atol=1e-8
        )
        for name, part in scene.part_map(env.data).items():
            np.testing.assert_allclose(
                scene.rotation @ part.xyz + scene.translation, scene.pose(name).center
            )
        plan = scene.plan()
        initial_positions = {k: scene.pose(k).center for k in scene.parts}
        measure_destination = skills.GenericSkill._destination_bias
        measure_in_hand = skills.GenericSkill._learn_held
        measure_motion = skills.GenericSkill._motion
        vision = {}

        def motion_measure(skill, proprio, goal, rotation, grip, precision=False):
            vision["motion_target_xyz"] = np.asarray(goal).tolist()
            vision["motion_target_rotation"] = np.asarray(rotation).tolist()
            vision["command_q_before"] = skill.command.tolist()
            response = measure_motion(skill, proprio, goal, rotation, grip, precision)
            vision["command_q_after"] = skill.command.tolist()
            return response

        def destination(skill, *args):
            value = measure_destination(skill, *args)
            vision["seat_bias"] = None if value is None else value.tolist()
            return value

        def in_hand(skill, *args):
            value = measure_in_hand(skill, *args)
            vision["held_seen"] = bool(value)
            return value

        row.update(
            initial_state_sha256=env.state_hash(),
            room=env.episode.room,
            instruction=env.spec.sentence(),
            assignments=[asdict(a) for a in plan],
        )
        first = previous = None
        last_stage = "observe"
        with (
            redirect_stdout(io.StringIO()),
            patch.object(
                skills,
                "_observe",
                side_effect=lambda _v, _r, _p, name, _prior: scene.pose(name),
            ),
            patch.object(skills, "_camera", side_effect=scene.camera),
            patch.object(skills, "_find", side_effect=scene.find),
            patch.object(skills.GenericSkill, "_destination_bias", destination),
            patch.object(skills.GenericSkill, "_motion", motion_measure),
            patch.object(skills.GenericSkill, "_learn_held", in_hand),
            patch.object(
                skills,
                "_bolt_pose",
                side_effect=lambda name, _prior, _matches: scene.pose(name),
            ),
            patch.object(
                policy,
                "_standing",
                side_effect=lambda part, name: (
                    name.startswith("bolt") and part.axis[2] < -0.90
                ),
            ),
        ):
            while True:
                step = env.step_count
                skill = getattr(driver.policy, "skill", None)
                stage = skill.stage if skill else "observe"
                scene.stage, scene.current_active = (
                    stage,
                    getattr(driver.policy, "active", None),
                )
                views = scene.views()
                wire = {
                    "episode_id": "exact-scene-evaluation",
                    "step": step,
                    "instruction": row["instruction"],
                    "proprio": schema.encode_proprio(obs),
                }
                vision.clear()
                if trace_motion and skill is not None:
                    kind = skill.name
                    seen = scene.pose(kind).center
                    palm = np.array(wire["proprio"]["ee_pos"])
                    held = (
                        palm + skills._rotation(wire["proprio"]) @ skill.held
                        if skill.held is not None
                        else None
                    )
                    measured = {
                        "step": step,
                        "stage": stage,
                        "source": kind,
                        "observed_grip": wire["proprio"]["gripper"],
                        "commanded_grip": skill.grip,
                        "part_world": seen.tolist(),
                        "initial_world": initial_positions[kind].tolist(),
                        "measured_q": wire["proprio"]["joint_pos"],
                        "measured_palm_rotation": skills._rotation(
                            wire["proprio"]
                        ).tolist(),
                        "palm_world": palm.tolist(),
                        "held_expected": held.tolist() if held is not None else None,
                        "part_displacement": float(
                            np.linalg.norm(seen - initial_positions[kind])
                        ),
                        "part_delta_z": float(seen[2] - initial_positions[kind][2]),
                        "held_error": float(np.linalg.norm(seen - held))
                        if held is not None
                        else None,
                    }
                response = driver.act(
                    wire,
                    current_views=views,
                    goal_views=views,
                    current_parts=scene.part_map(env.data),
                    goal_parts=scene.goal_parts,
                    fixture_to_base=(scene.rotation, scene.translation),
                    exact_plan=plan,
                )
                if trace_motion and skill is not None:
                    measured.update(vision)
                    measures.append(measured)
                diag = driver.diagnostics()
                signature = tuple(
                    diag[k] for k in ("phase", "reason", "stop", "retries", "replans")
                )
                reason = diag["stop"] or diag["reason"]
                if signature != previous:
                    events.append(dict(step=step, stage_before_act=stage, **diag))
                    previous = signature
                if (
                    first is None
                    and reason
                    and any(
                        key in reason
                        for key in (
                            "timeout",
                            "unverified",
                            "empty_grasp",
                            "unobserved",
                            "lost",
                            "stall",
                            "failed",
                        )
                    )
                ):
                    inferred = phase(reason, stage)
                    if inferred != "unknown":
                        first = {
                            "category": inferred,
                            "reason": reason,
                            "stage": stage,
                            "step": step,
                        }
                if stage not in {"observe", "recover"}:
                    last_stage = stage
                hits = []
                try:
                    response, _, _ = motion.clamp_action(
                        response, env.target.tolist(), hits=hits
                    )
                except motion.MotionViolation as exc:
                    holds[exc.reason] = holds.get(exc.reason, 0) + 1
                    response = {
                        "type": "joint_delta",
                        "values": [0.0] * 6,
                        "gripper": float(obs.gripper),
                    }
                for i, action in enumerate(schema.parse_action(response)):
                    result = env.step(action)
                    if i < len(hits):
                        motion.add_clamps(clamps, hits[i])
                    motion.add_speed_scaled(clamps, result.limits)
                    if result.done:
                        break
                if result.done:
                    break
                obs = result.obs
        row.update(
            success=bool(result.success),
            score=float(result.score),
            protective_stop=env.protective_stop,
            safety_peaks=env.safety_peaks,
            policy_stop=diag["stop"],
            last_stage=last_stage,
            first_failure=first,
            skill_trace=getattr(driver, "skill_trace", []),
            physical_diagnostics=measures,
            end_reason="done"
            if result.success
            else "protective_stop"
            if env.protective_stop
            else "step_limit",
        )
        row["scorer_goals"] = []
        for goal in env.task.goals:
            measures = env.goal_measures(goal)
            row["scorer_goals"].append(
                {
                    "goal": asdict(goal),
                    "satisfied": env._goal_ok(goal),
                    "measures": [asdict(m) for m in measures]
                    if measures is not None
                    else None,
                }
            )
        row["scorer_hold_steps"] = env.hold
        row["scorer_doneness"] = result.doneness
        if result.success:
            row.update(precision=float(result.quality), failure_category="success")
        elif first:
            row["failure_category"] = first["category"]
        elif diag["stop"] == "observed_scene_match":
            row["failure_category"] = "verify"
            row["first_failure"] = {
                "category": "verify",
                "reason": "confirmed_scene_but_scorer_unmet",
                "step": next(
                    event["step"]
                    for event in events
                    if event["stop"] == "observed_scene_match"
                ),
            }
        elif env.protective_stop:
            row["failure_category"] = phase(None, last_stage)
        elif row["end_reason"] == "step_limit":
            row["failure_category"] = "timeout"
    except Exception as exc:  # noqa: BLE001
        row.update(
            error=f"{type(exc).__name__}: {exc}",
            traceback_tail=traceback.format_exc().splitlines()[-20:],
        )
    finally:
        row.update(
            steps=env.step_count,
            clamps=clamps,
            held_steps=holds,
            phase_events=events,
            wall_seconds=round(time.monotonic() - started, 4),
        )
        env.close()
    return row


def summarize(rows, planned):
    successes = [row for row in rows if row["success"]]
    clamps = Counter()
    for row in rows:
        clamps.update(row["clamps"])
    forces = [
        row["safety_peaks"]["tcp_force_n"] for row in rows if "safety_peaks" in row
    ]
    return {
        "complete": len(rows),
        "planned": planned,
        "successes": len(successes),
        "mean_precision_successes": sum(r["precision"] for r in successes)
        / len(successes)
        if successes
        else None,
        "mean_steps_successes": sum(r["steps"] for r in successes) / len(successes)
        if successes
        else None,
        "mean_steps_all_cases": sum(r["steps"] for r in rows) / len(rows)
        if rows
        else None,
        "precision_denominator": len(successes),
        "steps_success_denominator": len(successes),
        "steps_all_denominator": len(rows),
        "first_failure_categories": dict(Counter(r["failure_category"] for r in rows)),
        "terminal_reasons": dict(Counter(r["end_reason"] for r in rows)),
        "policy_stop_reasons": dict(
            Counter(r["policy_stop"] for r in rows if r.get("policy_stop"))
        ),
        "clamp_counts": dict(clamps),
        "tcp_force_above_120n": {
            "numerator": sum(force > 120 for force in forces),
            "denominator": len(forces),
        },
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Frozen generic policy tree, including kinematics.py",
    )
    cli.add_argument(
        "--pack", type=Path, required=True, help="Imported organiser practice pack root"
    )
    cli.add_argument("--bundle", type=Path, default=ROOT / "configs/modular_coverage")
    cli.add_argument(
        "--trace-motion",
        action="store_true",
        help="Record per-call motion targets and measured state",
    )
    cli.add_argument("--revision", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--task", action="append")
    cli.add_argument(
        "--gate-manifest", type=Path, help="Preregistered fresh 20 and public 8"
    )
    args = cli.parse_args()
    args.source, args.pack, args.bundle = (
        path.resolve() for path in (args.source, args.pack, args.bundle)
    )
    if not (
        args.source / "evaluation/challengers/modular_scripted/generic_policy.py"
    ).is_file():
        cli.error(
            "--source must be a frozen repository-shaped generic controller archive"
        )
    if not (args.source / "kinematics.py").is_file():
        cli.error("--source must include pinned release kinematics.py")
    if not 1 <= args.workers <= 8:
        cli.error("--workers must be between 1 and 8")
    records = json.loads((args.bundle / "manifest.json").read_text())["tasks"]
    tasks = [row["task_id"] for row in records if row["v1_split"] != "train"]
    assert len(tasks) == 20
    if args.task:
        assert set(args.task) <= set(tasks)
        tasks = args.task
    verify_pack(args.pack / "engine", args.bundle)
    gate = None
    cases = [("held_out", task, SEED) for task in tasks]
    if args.gate_manifest:
        if args.task:
            cli.error(
                "--gate-manifest fixes the cases and cannot be combined with --task"
            )
        gate = json.loads(args.gate_manifest.read_text())
        source_hashes = file_hashes(args.source, "*.py")
        frozen_hashes = gate["preexisting_candidate_sources"][
            gate["candidate_under_test"]
        ]["source_files_sha256"]
        if (
            gate["schema"] != "modular-preregistered-oracle-gate-v1"
            or sha(args.bundle / "manifest.json") != gate["manifest_sha256"]
            or source_hashes != frozen_hashes
        ):
            cli.error("Source or coverage manifest differs from preregistered inputs")
        cases = [
            (entry["panel"], entry["task"], entry["seed"]) for entry in gate["cases"]
        ]
        public = {
            ("public", task, seed)
            for task in ("bolt_to_tray", "bolt_and_nut_to_fixture")
            for seed in range(900000, 900004)
        }
        fresh = {("held_out", task, gate["one_unseen_seed"]) for task in tasks}
        if len(cases) != 28 or set(cases) != public | fresh:
            cli.error(
                "Preregistered case bank must be exactly 20 fresh held-out and eight public"
            )
    args.out.mkdir(parents=True, exist_ok=False)
    save(
        args.out / "run.json",
        {
            "kind": "eval-only exact pose oracle, actual physics/controller",
            "revision": args.revision,
            "seed": SEED,
            "tasks": tasks,
            "cases": cases,
            "gate_manifest_sha256": sha(args.gate_manifest)
            if args.gate_manifest
            else None,
            "coverage_manifest": sha(args.bundle / "manifest.json"),
            "evaluator_sha256": sha(Path(__file__)),
            "trace_motion": args.trace_motion,
            "skill_source": file_hashes(args.source, "*.py"),
            "oracle_paths": [
                "fixed plan/seat",
                "live geometry body centre/axis/yaw and projection",
                "exact standing test",
                "real measured proprioception",
            ],
            "unmodified": [
                "ordinary controller sequencing",
                "grasp geometry",
                "wrist servo and verification",
                "retry/watchdog and guarded actions",
                "organiser physics/scorer",
            ],
        },
    )

    def panel_summary(rows):
        summary = summarize(rows, len(cases))
        if gate:
            summary["panels"] = {
                panel: summarize([row for row in rows if row["panel"] == panel], count)
                for panel, count in (("held_out", 20), ("public", 8))
            }
        return summary

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {
            pool.submit(
                run_case,
                task,
                args.source,
                args.pack,
                args.bundle,
                args.trace_motion,
                seed,
                panel,
            ): (panel, task, seed)
            for panel, task, seed in cases
        }
        for future in as_completed(jobs):
            row = future.result()
            rows.append(row)
            panel, task, seed = jobs[future]
            name = f"{panel}-{task}-{seed}" if gate else task
            save(args.out / (name + ".json"), row)
            save(args.out / "summary.json", panel_summary(rows))
            print(
                json.dumps(
                    {
                        key: row[key]
                        for key in (
                            "panel",
                            "task",
                            "seed",
                            "steps",
                            "failure_category",
                            "end_reason",
                        )
                    }
                    | {"error": row.get("error")}
                ),
                flush=True,
            )
    print(json.dumps(panel_summary(rows)), flush=True)


if __name__ == "__main__":
    main()
