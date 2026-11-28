"""Verify the 24 downloaded journals, aggregate with the stock scorer and publish to the Mac console."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from evaluation.practice_artifacts import install
from evaluation.transfer_scorecard.launch import file_hash, read_suite, write_json
from evaluation.transfer_scorecard.worker import engine_imports


def measured_usage(bundles, launch):
    intervals = [bundle["runtime"] for bundle in bundles]
    edges = sorted((time, delta) for item in intervals
                   for time, delta in ((item["started"], 1), (item["finished"], -1)))
    running = peak = 0
    for _, delta in edges:
        running += delta
        peak = max(peak, running)
    active_s = sum(item["finished"] - item["started"] for item in intervals)
    return {
        "overlapping_workers_peak": peak,
        "reported_workers": len(intervals),
        "worker_runtime_seconds": round(active_s, 3),
        "reserved_cpu_core_seconds": round(active_s * launch["cpu"], 3) if launch.get("cpu") else None,
        "reserved_memory_gib_seconds": round(active_s * launch["memory_mib"] / 1024, 3)
        if launch.get("memory_mib") else None,
        "reserved_gpu_seconds": 0,
        "worker_window_wall_seconds": round(edges[-1][0] - edges[0][0], 3),
        "dispatch_to_download_wall_seconds": round(launch["finished_at"] - launch["dispatched_at"], 3)
        if launch.get("finished_at") else None,
    }


def confirm_journal(source, bundle, target):
    ordinal = bundle["row"]["ordinal"]
    compressed = source / "journals" / f"episode-{ordinal}.jsonl.gz"
    if file_hash(compressed) != bundle["journal_sha256"]:
        raise ValueError(f"Journal checksum changed at ordinal {ordinal}.")
    with gzip.open(compressed, "rb") as stream, target.open("wb") as output:
        shutil.copyfileobj(stream, output)
    ends = []
    hashes = []
    with target.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["type"] == "episode_end":
                ends.append(row)
            elif row["type"] == "step":
                hashes.extend(row["substep_hashes"])
    end, = ends
    digest = hashlib.sha256("\n".join(hashes).encode()).hexdigest()
    if (end["steps"] != bundle["row"]["steps"] or end["state_chain_digest"] != digest
            or digest != bundle["row"]["state_chain_sha256"] or len(hashes) != end["steps"]):
        raise ValueError(f"Applied state-chain mismatch at ordinal {ordinal}.")


def scorecard(suite_path, source, pack, journal_dir):
    suite, definitions, protocol = read_suite(suite_path)
    if (pack / "PUBLISHED_FROM").read_text().strip() != suite["pack"]:
        raise ValueError("Use the frozen participant pack.")
    engine_imports(pack)
    from rc_runner.episode import EpisodeResult
    from rc_runner.scoring import aggregate

    launch = json.loads((source / "launch.json").read_text())
    if launch["suite_sha256"] != file_hash(suite_path) or launch["pack"] != suite["pack"]:
        raise ValueError("The Modal results belong to a different suite or pack.")
    bundles = []
    for ordinal, case in enumerate(suite["cases"], 1):
        path = source / "cases" / f"{ordinal:02}.json"
        if not path.is_file():
            raise ValueError(f"Only {len(list((source / 'cases').glob('*.json')))} / 24 results downloaded.")
        bundle = json.loads(path.read_text())
        row = bundle["row"]
        if any(row[key] != value for key, value in case.items()) or row["ordinal"] != ordinal:
            raise ValueError(f"Wrong repetition identity for ordinal {ordinal}.")
        wire = definitions.get(row["task"], {}).get("wire_id", row["task"])
        if row["wire_id"] != wire:
            raise ValueError(f"Unexpected policy-facing task ID at ordinal {ordinal}.")
        confirm_journal(source, bundle, journal_dir / f"episode-{ordinal}.jsonl")
        bundles.append(bundle)
    rows = [bundle["row"] for bundle in bundles]
    tasks = list(dict.fromkeys(row["task"] for row in rows))
    finished = [EpisodeResult(**bundle["scorer_result"]) for bundle in bundles]
    assessment = aggregate(finished, tasks, hidden_labels=set(definitions))
    if assessment.total is None:
        raise ValueError(assessment.failure_message)
    index = []
    for task in tasks:
        episodes = [row for row in rows if row["task"] == task]
        index.append({
            "task": task, "segment": episodes[0]["segment"], "weight": episodes[0]["weight"],
            "score": assessment.breakdown[task], "solved": sum(row["success"] for row in episodes),
            "repetitions": len(episodes),
        })
    if len({json.dumps(bundle["runtime"]["engine"], sort_keys=True) for bundle in bundles}) != 1:
        raise ValueError("Engine settings changed between repetitions.")
    usage = measured_usage(bundles, launch)
    return {
        "scorer": "engine-v2", "total": assessment.total, "breakdown": assessment.breakdown,
        "report_kind": "local_transfer", "label": (
            "Local transfer estimate · frozen official controller" if launch["policy_sha"] == suite["policy_sha"]
            else f"Local transfer estimate · {launch['policy_sha'][:8]}"
        ),
        "expected_cases": 24, "episodes": rows, "act_budget_s": 60,
        "protocol": {
            **protocol, "execution": launch.get("execution", "Modal AMD64 CPU · public practice and authored transfer"),
            "platform": bundles[0]["runtime"]["architecture"], "suite_sha256": launch["suite_sha256"],
            "tasks": tasks, "seeds": [row["seed"] for row in rows], "modal_app": launch.get("app_id"),
            "engine": bundles[0]["runtime"]["engine"], "runtime_image": launch.get("image_id"),
            "timing": "Runner HTTP /act time after three untimed warmup calls per repetition.",
            "official_submission": False, "image_every": launch["images_every"],
        },
        "provenance": {
            "git_sha": launch["policy_sha"], "hf_sha": launch["weights_sha"], "hf_repo": launch["weights_repo"],
            "tree_sha256": launch["policy_tree_sha256"], "weights_files": launch["weights_files"],
        },
        "transfer": {
            "tasks": index, "weight_sum": sum(row["weight"] for row in index), "usage": usage,
            "public_mean": sum(row["score"] for row in index if row["segment"] == "public") / 2,
            "held_out_mean": sum(row["score"] for row in index if row["segment"] == "held_out") / 4,
            "public_solved": sum(row["solved"] for row in index if row["segment"] == "public"),
            "public_gate_target": 8,
            "launch_failures": launch["failures"],
        }
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("suite", "run", "pack"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).expanduser().resolve(), required=True)
    parser.add_argument("--id", default="local-transfer-v1")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="rc-scorecard-ingest-") as temporary:
        journals = Path(temporary)
        report = scorecard(args.suite, args.run, args.pack, journals)
        write_json(args.run / "scorecard.json", report)
        target = install(args.id, report["label"], report,
                         {"suite_sha256": file_hash(args.suite), "launch_sha256": file_hash(args.run / "launch.json")},
                         journals)
        print(f"{report['total']:.2f} points · {sum(row['success'] for row in report['episodes'])}/24 solved")
        print(json.dumps(report["transfer"]["usage"]))
        print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
