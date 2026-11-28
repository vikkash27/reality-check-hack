"""Import immutable public practice evidence for the loopback benchmark console."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

from evaluation.bench_server import ROOT, read_json, write_json
from evaluation.native_practice import file_hash
from evaluation.rerun_journal import CAMERAS, parse_episode

STORE = ".local/practice-artifacts"
ID = re.compile(r"[a-z0-9][a-z0-9-]{0,63}\Z")


def json_object(path):
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def save_camera(folder, name, jpeg):
    if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
        raise ValueError(f"Invalid JPEG for {name}")
    (folder / (name + ".jpg")).write_bytes(jpeg)


def import_journals(source, target, report):
    replays = {}
    rows_by_case = {(row["task"], row["seed"]): row for row in report["episodes"]}
    for path in sorted(source.glob("episode-*.jsonl")):
        episode = parse_episode(path)
        row = rows_by_case.get((episode.task_id, episode.seed))
        if row is None or not episode.end or episode.end.get("steps") != row["steps"]:
            raise ValueError(f"Journal and terminal report disagree for {path.name}")
        if row.get("replay_id"):
            raise ValueError(f"Duplicate camera journal for {episode.task_id} seed {episode.seed}.")
        frames = {step: frame for step, frame in episode.frames.items()
                  if all(role in frame.images for role in CAMERAS)}
        if not frames or not all(role in episode.goal for role in CAMERAS):
            continue
        key = path.stem
        if not re.fullmatch(r"episode-[1-9][0-9]*", key):
            raise ValueError(f"Unexpected journal name {path.name}")
        folder = target / key
        folder.mkdir()
        for role in CAMERAS:
            save_camera(folder, f"goal-{role}", episode.goal[role])
        for step, frame in frames.items():
            for role in CAMERAS:
                save_camera(folder, f"{step}-{role}", frame.images[role])
        reset_sha = {}
        if 0 in frames:
            for group, cameras in (("current", frames[0].images), ("goal", episode.goal)):
                reset_sha[group] = {role: hashlib.sha256(cameras[role]).hexdigest() for role in CAMERAS}
            row["reset_cameras_sha256"] = reset_sha
        row["replay_id"] = key
        replays[key] = {
            "frames": sorted(frames), "instruction": episode.instruction, "task": episode.task_id,
            "seed": episode.seed, "steps": row["steps"], "score": row["score"], "success": row["success"],
            "end_reason": row.get("end_reason") or row.get("failure_code"), "journal_sha256": file_hash(path),
            "reset_cameras_sha256": reset_sha,
        }
    return replays


def install(identifier, title, report, source, journals=None, root=ROOT):
    if not ID.fullmatch(identifier):
        raise ValueError("Use a lowercase artifact ID with letters, numbers and hyphens.")
    if not isinstance(report.get("episodes"), list) or not report["episodes"]:
        raise ValueError("The artifact has no scored public episodes.")
    parent = root / STORE
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / identifier
    if destination.exists():
        raise FileExistsError(f"Artifact ID already exists: {identifier}")
    working = Path(tempfile.mkdtemp(prefix=".import-", dir=parent))
    try:
        replays = import_journals(journals, working, report) if journals else {}
        write_json(working / "artifact.json", {
            "id": identifier, "title": title, "report": report, "source": source, "replays": replays,
        })
        working.rename(destination)
    finally:
        if working.exists():
            shutil.rmtree(working)
    return destination


def modal_reports(directory):
    launch = json_object(directory / "launch.json")
    environment = json_object(directory / "environment.json")
    rows = read_json(directory / "episodes.json")
    if launch.get("official_submission") is not False or launch.get("exit_code") != 0 or not isinstance(rows, list):
        raise ValueError("Expected a completed Modal public paired-policy bank run.")
    banks = {name: [] for name in ("flux_v1", "hybrid")}
    identities = {name: {} for name in banks}
    for row in rows:
        name = row["policy"]
        case = (row["task"], row["seed"])
        if case in identities[name]:
            raise ValueError(f"Duplicate Modal result: {name} {case}")
        identities[name][case] = (row["initial_physics_sha256"], row["initial_observation_sha256"])
        banks[name].append({
            **row, "act": {"calls": row["policy_calls"], "total_s": row["act_seconds"]},
        })
    if not identities["hybrid"] or identities["hybrid"] != identities["flux_v1"]:
        raise ValueError("The Modal policies did not share the same reset observations and physics.")
    protocol = {
        "execution": "Modal AMD64 public practice",
        "pack": launch["pack_revision"], "engine": environment["engine"]["build"],
        "profile": "public", "camera_configuration": "three_view", "max_steps": 1200,
        "tasks": sorted({task for task, _ in identities["hybrid"]}),
        "seeds": sorted({seed for _, seed in identities["hybrid"]}),
        "timing": launch["timing"], "modal_app": launch["app_id"], "modal_sandbox": launch["sandbox_id"],
        "gpu": environment["gpu"], "official_submission": False,
    }
    source = {name: file_hash(directory / name) for name in ("launch.json", "environment.json", "episodes.json")}
    for arm, episodes in banks.items():
        title = "Modal · fitted FLUX V1" if arm == "flux_v1" else "Modal · frozen geometric hybrid"
        yield arm, title, {
            "scorer": "engine-v2", "label": title, "episodes": episodes,
            "total": sum(row["score"] for row in episodes) / len(episodes),
            "protocol": protocol,
            "provenance": {
                "git_sha": launch["team_revision"], "image_platform_digest": launch["image"],
                "hf_sha": launch["classical_weights"] if arm == "hybrid" else None,
                "model_snapshot": launch["v1_snapshot"] if arm == "flux_v1" else None,
                "weights_manifest_sha256": launch["v1_weights_manifest_sha256"] if arm == "flux_v1" else None,
                "geometric_base": launch["classical_base"] if arm == "hybrid" else None,
            },
        }, source


def artifact(root, identifier):
    if not ID.fullmatch(identifier):
        return None
    folder = root / STORE / identifier
    if folder.is_symlink():
        return None
    record = read_json(folder / "artifact.json")
    return record if isinstance(record, dict) and record.get("id") == identifier else None


def runs(root):
    for entry in sorted((root / STORE).glob("*/artifact.json")):
        record = artifact(root, entry.parent.name)
        if record:
            identifier = record["id"]
            yield {"id": identifier, "title": record["title"], "status": "archived",
                   "report": record["report"], "report_url": f"/api/runs/{identifier}/report"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    journal = commands.add_parser("journal", help="Import a public report and its optional camera journals.")
    journal.add_argument("report", type=Path)
    journal.add_argument("--journals", type=Path)
    journal.add_argument("--id", required=True)
    journal.add_argument("--title", required=True)
    journal.add_argument("--execution", required=True, help="Where the simulator and policy ran.")
    modal = commands.add_parser("modal-bank", help="Import both arms of a downloaded Modal paired bank.")
    modal.add_argument("directory", type=Path)
    modal.add_argument("--id", required=True)
    args = parser.parse_args()
    if args.command == "journal":
        report = json_object(args.report)
        protocol = report.setdefault("protocol", {})
        if protocol.get("official_submission"):
            parser.error("Only public practice reports belong in this console.")
        if "act_budget_s" in protocol:
            report["act_budget_s"] = protocol["act_budget_s"]
        protocol.update(execution=args.execution, official_submission=False)
        print(install(args.id, args.title, report, {"report_sha256": file_hash(args.report)}, args.journals))
    else:
        for arm, title, report, source in modal_reports(args.directory):
            journals = args.directory / "journals" / arm
            print(install(f"{args.id}-{arm.replace('_', '-')}", title, report, source, journals))


if __name__ == "__main__":
    main()
