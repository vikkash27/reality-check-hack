"""Check frozen diagnostic reset IDs against checked-in banks and existing local panel manifests."""
import argparse
import hashlib
import json
from pathlib import Path


def check(pack, root):
    cases = json.loads((pack / "cases.json").read_text())["cases"]
    seeds = {str(c["seed"]) for c in cases}
    resets = {c["reset_hash"] for c in cases}
    if len(seeds) != len(cases) or len(resets) != len(cases):
        raise ValueError("Repeated seed or reset in the vector probe")
    paths = set()
    for subtree in ("configs", "evaluation", "training", "data_pipeline"):
        paths.update((root / subtree).rglob("*.json"))
    for name in ("manifest.json", "panel.json"):
        paths.update((root / ".local/isaac-fasteners").rglob(name))
    paths.update((root / ".local/projectsim-paired-pilot-v1").glob("*.json"))
    checked, hits = [], []
    for path in sorted(paths):
        if "vector-lab-v1" in path.parts or path.name.startswith("vector_lab"):
            continue
        data = path.read_bytes()
        rel = str(path.relative_to(root))
        found = sorted(k for k in seeds | resets if k.encode() in data)
        if found:
            hits.append((rel, found))
        checked.append((rel, hashlib.sha256(data).hexdigest()))
    return dict(case_count=len(cases), unique_seeds=len(seeds), unique_resets=len(resets),
                sources_checked=len(checked), source_hashes_digest=hashlib.sha256(json.dumps(checked).encode()).hexdigest(),
                hits=hits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.pack, Path(__file__).resolve().parents[2])
    print(json.dumps(result, indent=2))
    if result["hits"]:
        raise SystemExit(1)
