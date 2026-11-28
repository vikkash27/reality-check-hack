"""Run the same private transfer scorecard on a Mac for pre-push practice."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import tempfile
import time

from evaluation.transfer_scorecard.launch import file_hash, inventory, read_suite, save_case, stage_policy, write_json
from evaluation.transfer_scorecard.worker import fingerprint, run_case


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("suite", "pack", "repo", "weights", "output"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).expanduser().resolve(), required=True)
    parser.add_argument("--revision", help="Full candidate commit. Defaults to the frozen official controller.")
    parser.add_argument("--weights-repo", help="Candidate snapshot repository.")
    parser.add_argument("--weights-revision", help="Candidate snapshot revision.")
    parser.add_argument("--parallel", type=int, default=2, choices=(1, 2, 3, 4))
    parser.add_argument("--case", action="append", type=int, choices=range(1, 25), metavar="ORDINAL")
    args = parser.parse_args(argv)
    if bool(args.weights_repo) != bool(args.weights_revision):
        parser.error("Supply both model repository and revision when evaluating a different snapshot.")
    suite, definitions, protocol = read_suite(args.suite)
    if (args.pack / "PUBLISHED_FROM").read_text().strip() != suite["pack"]:
        parser.error("The native participant pack differs from the frozen suite.")
    os.environ.setdefault("MUJOCO_GL", "cgl")
    weights = inventory(args.weights)
    if not weights:
        parser.error("Supply a nonempty local weights snapshot.")
    revision = args.revision or suite["policy_sha"]
    selected = [{**case, "ordinal": ordinal} for ordinal, case in enumerate(suite["cases"], 1)
                if not args.case or ordinal in args.case]
    args.output.mkdir(parents=True)
    (args.output / "cases").mkdir()
    (args.output / "journals").mkdir()
    launch_file = args.output / "launch.json"
    with tempfile.TemporaryDirectory(prefix="rc-mac-transfer-export-") as folder:
        participant = stage_policy(args.repo, revision, Path(folder))
        record = {
            "suite_sha256": file_hash(args.suite), "suite_id": suite["id"], "pack": suite["pack"],
            "policy_sha": revision, "policy_tree_sha256": fingerprint(inventory(participant)),
            "weights_repo": args.weights_repo or suite["weights_repo"],
            "weights_sha": args.weights_revision or suite["weights_sha"],
            "weights_files": weights, "images_every": 48,
            "execution": "Mac native CPU · public practice and authored transfer",
            "protocol": protocol, "dispatched_at": time.time(), "failures": {},
        }
        write_json(launch_file, record)
        with ProcessPoolExecutor(max_workers=args.parallel, mp_context=multiprocessing.get_context("spawn")) as pool:
            waiting = {
                pool.submit(run_case, case, definitions.get(case["task"]), args.pack, participant,
                            args.weights, protocol): case for case in selected
            }
            for future in as_completed(waiting):
                case = waiting[future]
                try:
                    bundle = future.result()
                    save_case(args.output, case, bundle)
                    row = bundle["row"]
                    print(f"{case['ordinal']:02} · {case['task']} · {row['score']} points", flush=True)
                except Exception as exc:
                    record["failures"][case["ordinal"]] = str(exc)
                    print(f"{case['ordinal']:02} · {exc}", flush=True)
                    write_json(launch_file, record)
    record["finished_at"] = time.time()
    write_json(launch_file, record)
    return int(bool(record["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
