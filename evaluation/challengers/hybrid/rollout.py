"""Score recorded or rule plans on the full public native engine, without a server."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from data_pipeline.sim import engine
from evaluation.challengers.washer_tray.benchmark import trial
from evaluation.kazy_release import CODE, MODEL
from .export import DEFAULT_RELEASE, export
from .journal import NativeJournal


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_replay(prompt_path, predictions_path):
    from evaluation.planner_bench import fingerprint, loads, validate_submission

    packet = loads(prompt_path.read_text())
    if packet["suite_sha256"] != fingerprint({k: v for k, v in packet.items() if k != "suite_sha256"}):
        raise ValueError("Prompt fingerprint differs from its contents")
    submission = loads(predictions_path.read_text())
    predictions = validate_submission(submission, packet)
    plans, ids = {}, {}
    for case in packet["cases"]:
        if "scene_description" in case:
            # A recorded choice conditioned on a supplied scene description is
            # unusable on a different live scene with the same instruction.
            continue
        instruction = case["instruction"]
        if instruction in plans:
            raise ValueError(f"Multiple text-only cases for instruction: {instruction}")
        ids[instruction] = case["case_id"]
        plans[instruction] = predictions[case["case_id"]]["plan"]
    metadata = {
        "model": submission["model"], "revision": submission["revision"],
        "suite_sha256": packet["suite_sha256"], "predictions_sha256": digest(predictions_path),
    }
    return plans, ids, metadata


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    cli.add_argument("--seeds", type=int, nargs="+", required=True)
    cli.add_argument("--task", choices=("bolt_to_tray", "bolt_and_nut_to_fixture"), default="bolt_to_tray")
    cli.add_argument("--prompt", type=Path)
    cli.add_argument("--predictions", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--journal-dir", type=Path, help="Write decision JPEGs and applied actions for Rerun")
    args = cli.parse_args()
    if bool(args.prompt) != bool(args.predictions):
        cli.error("pass both --prompt and --predictions to replay model output")
    if args.out.exists():
        cli.error("choose a new output path")
    eng = engine.load()
    ids = {}
    with TemporaryDirectory(prefix="rc-hybrid-") as folder:
        artifact = export(Path(folder) / "candidate", args.release)
        source = {str(p.relative_to(artifact)): digest(p) for p in sorted(artifact.rglob("*.py"))
                  if "scripts" not in p.relative_to(artifact).parts}
        sys.path.insert(0, str(artifact))
        os.environ["RC_WEIGHTS_DIR"] = str((args.release / "weights").resolve())
        os.environ.pop("RC_HYBRID_PLAN_REPLAY", None)
        metadata = {"model": "instruction rules"}
        if args.prompt:
            plans, ids, metadata = build_replay(args.prompt, args.predictions)
            replay = Path(folder) / "plans.json"
            replay.write_text(json.dumps(plans))
            os.environ["RC_HYBRID_PLAN_REPLAY"] = str(replay)
        from hybrid.policy import HybridPolicy
        policy = HybridPolicy()
        policy.load()
        env = eng.TabletopEnv(args.task)
        report = dict(task=args.task, step_limit=1200, upstream_code=CODE, weights=MODEL,
                      engine=engine.provenance(eng), exported_source_sha256=source, planner=metadata, episodes=[])
        try:
            for seed in args.seeds:
                if args.journal_dir:
                    args.journal_dir.mkdir(parents=True, exist_ok=True)
                    journal_path = args.journal_dir / f"episode-{seed}.jsonl"
                    with journal_path.open("x") as stream:
                        journal = NativeJournal(stream, policy, args.task, seed)
                        row = trial(eng, env, seed, journal, 1200)
                        journal.finish(row)
                    row["journal_sha256"] = digest(journal_path)
                else:
                    row = trial(eng, env, seed, policy, 1200)
                row["speed_scalings"] = row.pop("clamp_counts")
                row["diagnostics"] = policy.diagnostics()
                if args.prompt:
                    row["case_id"] = ids.get(row["instruction"])
                report["episodes"].append(row)
                print(json.dumps(row), flush=True)
        finally:
            env.close()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
