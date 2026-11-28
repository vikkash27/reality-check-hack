"""One-shot custodian tool. Publish only the blinded commitments, keep manifests offline."""

import json
import secrets
import sys
from hashlib import sha256
from pathlib import Path

from identity import digest
from panel import FAMILIES, ROOMS, specification


def reserve(directory):
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    random = secrets.SystemRandom()
    splits = {}
    seen = set()
    for split in ("A", "B"):
        rows = []
        for i, room in enumerate(ROOMS):
            for family in FAMILIES:
                # A fresh fixture-relative layout as well as a new seed and episode ID.
                xy = [
                    [
                        round(x + random.uniform(-0.024, 0.024), 7),
                        round(y + random.uniform(-0.018, 0.018), 7),
                    ]
                    for x, y in ((0.71, -0.16), (0.82, -0.28), (0.67, -0.34))
                ]
                if i % 2:
                    xy[:2] = reversed(xy[:2])
                seed = random.randrange(1200000000, 1900000000)
                if seed in seen:
                    raise ValueError("duplicate seed")
                seen.add(seed)
                row = {
                    "parent": secrets.token_hex(16),
                    "family": family,
                    "index": i,
                    "room": room,
                    "seed": seed,
                    "xy": xy,
                    "cases": [],
                }
                for v in range(2 if family == "goal" else 1):
                    row["cases"].append(
                        {
                            "episode_id": secrets.token_hex(16),
                            "spec": specification(row, v),
                        }
                    )
                rows.append(row)
        path = directory / (split + ".json")
        path.write_text(json.dumps({"split": split, "parents": rows}, indent=2) + "\n")
        path.chmod(0o600)
        splits[split] = {
            "manifest_sha256": sha256(path.read_bytes()).hexdigest(),
            "parents": len(rows),
            "cases": sum(len(r["cases"]) for r in rows),
            "parent_commitments": [digest(r) for r in rows],
        }
    return splits


if __name__ == "__main__":
    print(json.dumps(reserve(Path(sys.argv[1])), indent=2))
