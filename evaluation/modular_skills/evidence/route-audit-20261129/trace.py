"""Read-only diagnostic replay for the local authored routing audit.

Run from the repository using the organiser engine interpreter and OpenCV.
Reference scoring rows come from the unmodified isolated coverage CLI.
"""
import argparse
from collections import Counter
import importlib
import json
import os
from pathlib import Path
import sys

from evaluation.modular_skills import coverage


class DiagnosticReplay:
    episodes = []
    probes = None

    def __init__(self, source, weights, entry_point, _sdk_path, _python):
        sys.path.insert(0, str(source))
        os.environ["RC_WEIGHTS_DIR"] = str(weights)
        os.environ.pop("RC_HYBRID_PLAN_REPLAY", None)
        module, name = entry_point.split(":", 1)
        self.policy_type = getattr(importlib.import_module(module), name)
        self.policy = self.policy_type()
        self.policy.load()
        import cv2

        cv2.setNumThreads(1)
        self.runtime = {"mode": "in-process read-only diagnostic replay"}
        self.first = self.first_diag = self.last_diag = self.initial_ee = self.initial_grip = None
        self.last_diag_changes = []
        self.counts = Counter()
        self.motion_counts = Counter()
        self.first_motion = None
        self.ee_span = 0.0
        self.last_call_step = 0

    def act(self, packet, _timeout):
        step = packet["step"]
        ee = packet["proprio"]["ee_pos"]
        grip = packet["proprio"]["gripper"]
        if self.initial_ee is None:
            self.initial_ee, self.initial_grip = ee, grip
        self.ee_span = max(self.ee_span, sum((a - b) ** 2 for a, b in zip(ee, self.initial_ee)) ** 0.5)
        response = self.policy.act(packet)
        diagnostic = self.policy.diagnostics()
        rows = response["actions"] if response["type"] == "action_chunk" else [response]
        if self.first is None:
            self.first = response
            self.first_diag = diagnostic
        if diagnostic != self.last_diag:
            self.last_diag_changes.append({"step": step, "diagnostics": diagnostic})
            self.last_diag = diagnostic
        if self.first_motion is None and any(any(row["values"]) for row in rows):
            self.first_motion = {"step": step, "action": next(row for row in rows if any(row["values"]))}
        self.counts[diagnostic.get("stage", "unknown")] += len(rows)
        self.motion_counts["nonzero_joint_delta_rows"] += sum(any(row["values"]) for row in rows)
        self.motion_counts["changed_gripper_rows"] += sum(row["gripper"] != self.initial_grip for row in rows)
        self.last_call_step = step
        return response

    def probe_unknown(self, packet):
        from fixture.intent import route_instruction
        from hybrid.planner import plan_instruction
        from transfer_dispatch.goals import parse

        cases = ("Relocate the unknown sprocket to the far ledge.",
                 "Put the sprocket in the tray.",
                 "Seat the M42 nut in its matching hex pocket.",
                 "Seat the M24 nut in its matching hex pocket.",
                 "Put the red block in the teal bin.")
        probes = []
        for text in cases:
            policy = self.policy_type()
            policy.load()
            obs = dict(packet, instruction=text)
            result = policy.act(obs)
            plan = route_instruction(text)
            actions = result["actions"] if result["type"] == "action_chunk" else [result]
            probes.append({"instruction": text, "initial_gripper": obs["proprio"]["gripper"],
                           "colour_grammar_matched": parse(text) is not None,
                           "legacy_plan": plan_instruction(text).as_dict(),
                           "typed_status": plan.status.value, "typed_reason": plan.reason,
                           "diagnostics": policy.diagnostics(), "number_of_actions": len(actions),
                           "first_action": actions[0],
                           "all_joint_deltas_zero": all(not any(row["values"]) for row in actions)})
        type(self).probes = probes

    def close(self):
        self.log_tail = ""
        type(self).episodes.append({
            "first_command": self.first, "first_diagnostics": self.first_diag,
            "last_diagnostics": self.last_diag, "diagnostic_changes": self.last_diag_changes,
            "first_motion": self.first_motion, "phase_commanded_rows": dict(self.counts),
            "motion_commanded_rows": dict(self.motion_counts), "initial_gripper": self.initial_grip,
            "max_observed_ee_displacement_m": self.ee_span, "last_call_step": self.last_call_step,
        })


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--engine", required=True, type=Path)
    cli.add_argument("--source", required=True, type=Path)
    cli.add_argument("--weights", required=True, type=Path)
    cli.add_argument("--sdk-path", required=True, type=Path)
    cli.add_argument("--reference", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    reference = [json.loads(line) for line in args.reference.read_text().splitlines()]
    bundle = coverage.ROOT / "configs/modular_coverage"
    coverage.verify_pack(args.engine, bundle)
    args.out.mkdir(parents=True, exist_ok=False)
    options = argparse.Namespace(engine=args.engine, bundle=bundle, policy=args.source, weights=args.weights,
                                 sdk_path=args.sdk_path, policy_python=Path(sys.executable), expert=None,
                                 panel="coverage", profile="eval", cap=1200,
                                 entry_point=json.loads((args.source / "manifest.json").read_text())["entry_point"])
    os.environ.update(RC_SAFETY_STOP="enforce", RC_RENDER_OFFSAMPLES="0",
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    sys.path.insert(0, str(args.sdk_path))
    coverage.init_worker(options)
    coverage.PolicyProcess = DiagnosticReplay
    with (args.out / "trace.jsonl").open("x", buffering=1) as output:
        for exact in reference:
            row = coverage.run_case((exact["task"], exact["seed"]))
            evidence = DiagnosticReplay.episodes.pop()
            compare = ("status", "steps", "instruction", "reset_view_sha256", "safety_peaks", "score",
                       "precision", "end_reason", "final_state_sha256")
            parity = {field: row[field] == exact[field] for field in compare}
            output.write(json.dumps(dict(row, diagnostic_replay=evidence, isolated_parity=parity),
                                    allow_nan=False, sort_keys=True) + "\n")
            print(row["task"], row["status"], row["steps"], parity, flush=True)
    _, eng, catalog, *_ = coverage._CONTEXT
    env = catalog.make(reference[0]["task"])
    try:
        env.configure_episode("three_view", 1200, None)
        observation = env.reset(reference[0]["seed"], options={"profile": "eval"})
        packet = coverage.policy_packet(eng.schema.encode_obs(env.spec, 0, observation, coverage.JPEG_QUALITY))
        replay = DiagnosticReplay(args.source, args.weights, options.entry_point, args.sdk_path, options.policy_python)
        replay.probe_unknown(packet)
        (args.out / "unknown-probes.json").write_text(json.dumps(DiagnosticReplay.probes, indent=2) + "\n")
    finally:
        env.close()


if __name__ == "__main__":
    main()
