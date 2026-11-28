"""Intake a completed native producer shard or matched development trace."""

import argparse
import json
from itertools import chain
from pathlib import Path

from .store import batch, digest, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-root", type=Path)
    parser.add_argument("--pair", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--reimport", type=Path, help="Source-bound private review JSON"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Reimport against an existing immutable batch, even if the producer has grown",
    )
    parser.add_argument(
        "--candidate-enrollment",
        type=Path,
        help="Enrolled bespoke-model native practice journal",
    )
    args = parser.parse_args()
    if args.manifest:
        if (
            args.pair
            or args.native_root
            or args.candidate_enrollment
            or not args.reimport
        ):
            parser.error("use --manifest with --reimport and without discovery inputs")
        manifest = read(args.manifest)
        expected = args.out.resolve() / "batches" / digest(manifest) / "manifest.json"
        if args.manifest.resolve() != expected:
            parser.error("--manifest must identify a recorded batch in --out")
        receipt = batch(
            args.out.resolve(), manifest["episodes"], manifest["sources"], args.reimport
        )
        print(json.dumps(receipt, indent=2))
        return
    streams, sources = [], {}
    if args.native_root:
        from .native import discover

        sources["native_root"] = str(args.native_root.resolve())
        streams.append(discover(args.native_root))
    if args.pair:
        from .pair import review_pair

        sources["pair"] = str(args.pair.resolve())
        streams.append(review_pair(args.pair))
    if args.candidate_enrollment:
        from .candidate import review_candidate

        sources["candidate_enrollment"] = str(args.candidate_enrollment.resolve())
        streams.append(review_candidate(args.candidate_enrollment))
    if not streams:
        parser.error("provide --native-root, --pair or --candidate-enrollment")
    receipt = batch(
        args.out.resolve(), chain.from_iterable(streams), sources, args.reimport
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
