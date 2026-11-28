"""Score the camera controller and replay the two archived FLUX action journals on seed 0."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import zipfile

from data_pipeline.sim import engine
from evaluation.challengers.hybrid.export import DEFAULT_RELEASE, export
from infra.modal.fit_rollout_worker import reset_identity


TASK = "bolt_to_tray"
CASE = dict(task_id=TASK, seed=0, camera_configuration="three_view", max_steps=1200, options={"profile": "public"})


def sha(data):
    return hashlib.sha256(data).hexdigest()


def evaluate(manager, env, name, decide, journal=None):
    packet = manager.reset(CASE)
    initial = packet["observation"]
    room = env.episode.room
    observation_hash = reset_identity(initial)
    initial_state = env.state_hash()
    elapsed, limits = [], Counter()
    palm_travel = progress = 0.0
    compared = matching = 0
    first_difference = None
    while not packet["done"]:
        step = packet["step"]
        obs = dict(packet["observation"], episode_id=packet["episode_id"])
        start = perf_counter()
        action = decide(obs)
        elapsed.append(perf_counter() - start)
        packet = manager.step(dict(action=action, episode_id=obs["episode_id"], step=step))
        limits.update(packet["info"]["speed_scaled"])
        palm_travel = max(palm_travel, math.dist(initial["proprio"]["ee_pos"], packet["observation"]["proprio"]["ee_pos"]))
        progress = max(progress, packet["doneness"])
        if journal is not None:
            expected = journal[step]["substep_hashes"]
            got = packet["info"]["substep_hashes"]
            if len(expected) != len(got):
                raise ValueError("Applied substep count differs from FLUX journal")
            for offset, (a, b) in enumerate(zip(expected, got)):
                compared += 1
                matching += int(a == b)
                if a != b and first_difference is None:
                    first_difference = step + offset + 1
    row = dict(variant=name, room=room, instruction=initial["instruction"], initial_observation_sha256=observation_hash,
               initial_state_hash=initial_state, final_state_hash=packet["info"]["state_hash"],
               success=packet["success"], score=packet["score"], quality=packet["quality"], steps=packet["step"],
               doneness=packet["doneness"], max_chunk_end_doneness=progress, engine_limits=dict(limits),
               max_chunk_end_palm_displacement_m=palm_travel, calls=len(elapsed))
    if journal is None:
        row["native_policy_s"] = sum(elapsed)
    else:
        row["archived_substep_hashes"] = dict(matched=matching, compared=compared, first_difference_step=first_difference)
    print(f"{name}: {row['score']:.3f} points in {row['steps']} steps, reset {observation_hash[:12]}", flush=True)
    return row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    cli.add_argument("--archive", type=Path, default=Path.home() / "Downloads/reality-check-contestant-pack.zip")
    cli.add_argument("--flux-journals", type=Path, default=Path(".local/playground/flux-eval-v1"))
    cli.add_argument("--flux-evidence", type=Path, default=Path("evaluation/evidence/flux_playground"))
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Choose a new report path")
    cloud = json.loads((args.flux_evidence / "result.json").read_text())
    launch = json.loads((args.flux_evidence / "launch.json").read_text())
    pack_sha = sha(args.archive.read_bytes())
    if pack_sha != launch["pack_archive_sha256"]:
        raise ValueError("Participant archive differs from the FLUX launch")
    os.environ["RC_RENDER_OFFSAMPLES"] = "0"
    os.environ.pop("RC_SAFETY_STOP", None)
    os.environ.pop("RC_AUDIENCE_CAMERAS", None)
    eng = engine.load()
    from rc_engine.score import SCORER
    with zipfile.ZipFile(args.archive) as archive:
        names = [n for n in archive.namelist() if n.startswith("reality-check-practice/engine/") and not n.endswith("/")]
        if not names or any((eng.dir / n.split("/engine/", 1)[1]).read_bytes() != archive.read(n) for n in names):
            raise ValueError("Engine checkout differs from archived pack")
    env = eng.TabletopEnv(TASK)
    manager = eng.EpisodeManager({TASK: env}, 90)
    report = dict(reset=CASE, pack_archive_sha256=pack_sha, verified_pack_engine_files=len(names),
                  engine=engine.provenance(eng), scorer=SCORER, jpeg_quality=90, render_offsamples=0,
                  tool_sha256=sha(Path(__file__).read_bytes()), flux_result_sha256=sha((args.flux_evidence / "result.json").read_bytes()),
                  flux_launch_sha256=sha((args.flux_evidence / "launch.json").read_bytes()), native_trials=[])
    try:
        with TemporaryDirectory() as folder:
            source = export(Path(folder) / "source", args.release)
            sys.path.insert(0, str(source))
            os.environ["RC_WEIGHTS_DIR"] = str((args.release / "weights").resolve())
            os.environ.pop("RC_HYBRID_PLAN_REPLAY", None)
            from hybrid.policy import HybridPolicy, hold
            policy = HybridPolicy()
            policy.load()
            report["classical_source_sha256"] = {str(p.relative_to(source)):sha(p.read_bytes())
                                                  for p in sorted(source.rglob("*.py")) if "scripts" not in p.parts}
            row = evaluate(manager, env, "classical_closed_loop", policy.act)
            row["diagnostics"] = policy.diagnostics()
            report["native_trials"].append(row)
            report["native_trials"].append(evaluate(manager, env, "hold_open", lambda obs: hold(1.0)))
            for trial in cloud["trials"]:
                variant = trial["variant"]
                lines = (args.flux_journals / (variant + ".jsonl")).read_bytes()
                if sha(lines) != trial["journal_sha256"]:
                    raise ValueError("Journal differs from Modal result")
                commands = {row["step"]: row for row in map(json.loads, lines.splitlines())}
                row = evaluate(manager, env, "replay_" + variant, lambda obs: commands[obs["step"]]["command"], commands)
                row["journal_sha256"] = trial["journal_sha256"]
                report["native_trials"].append(row)
    finally:
        env.close()
    report["modal_trials"] = cloud["trials"]
    report["same_local_reset"] = len({r["initial_observation_sha256"] for r in report["native_trials"]}) == 1
    report["same_reset_as_modal"] = report["native_trials"][0]["initial_observation_sha256"] == cloud["trials"][0]["initial_observation_sha256"]
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
