"""Collect the fixed development and diagnostic validation bank with bounded CPU workers."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from data_pipeline.transfer_teacher.capture import collect


def selected_cases():
    from data_pipeline.transfer_world import cases

    return sorted(
        (
            c
            for c in cases()
            if c.source == "team"
            and c.feasible
            and (
                (c.split == "development" and c.seed % 100 < 12)
                or (c.split == "validation" and c.seed % 100 < 8)
            )
        ),
        key=lambda c: (c.seed % 100, c.family),
    )


def run_case(inputs):
    case, out, engine = inputs
    row = collect(case, out, engine)
    return case.case_id, row["physical"]["accepted"], len(row["windows"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=Path, required=True)
    p.add_argument("--engine-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = p.parse_args()
    # Successful and unsuccessful attempts both finish with an atomically published journal.
    jobs = [
        (c, args.episodes, args.engine_dir)
        for c in selected_cases()
        if not (args.episodes / c.case_id / "episode.json").is_file()
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for parent, accepted, windows in pool.map(run_case, jobs):
            print(parent, "accepted" if accepted else "excluded", windows, flush=True)


if __name__ == "__main__":
    main()
