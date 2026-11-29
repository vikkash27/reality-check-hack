"""Read-only measured-action/J6 audit; NEVER unwrap or overwrite human data.

Run against a local immutable LeRobot v3 snapshot with conversion_provenance.json.
Report every in-episode >pi J6 transition and its residual after +/-2pi. A
near-2pi jump alone is insufficient to certify command labels or corrections.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from .records import sha256


def audit_real(root):
    import pyarrow.parquet as pq

    root = Path(root).resolve()
    provenance = json.loads((root / "conversion_provenance.json").read_text())
    sources = {p["episode_index"]: p for p in provenance}
    arrays = {}
    files = {}
    for path in sorted((root / "data").rglob("*.parquet")):
        files[str(path.relative_to(root))] = sha256(path)
        table = pq.read_table(
            path,
            columns=["episode_index", "frame_index", "observation.state", "action"],
        )
        for row in table.to_pylist():
            arrays.setdefault(row["episode_index"], []).append(row)
    counts = {
        "episodes": len(arrays),
        "human_json": 0,
        "policy_mcap": 0,
        "frames": 0,
        "state_j6_jumps": 0,
        "action_j6_jumps": 0,
        "other_joint_jumps": 0,
    }
    events = []
    alignment = {"pairs": 0, "max_action_to_next_state_abs_rad": 0.0}
    for index, rows in sorted(arrays.items()):
        rows.sort(key=lambda r: r["frame_index"])
        source = sources[index]
        counts["human_json" if source["source_kind"] == "json" else "policy_mcap"] += 1
        counts["frames"] += len(rows)
        for field, key in [
            ("observation.state", "state_j6_jumps"),
            ("action", "action_j6_jumps"),
        ]:
            values = np.array([row[field][:6] for row in rows], dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError("non-finite source joints")
            differences = np.diff(values, axis=0)
            counts["other_joint_jumps"] += int(np.sum(abs(differences[:, :5]) > np.pi))
            for frame in np.flatnonzero(abs(differences[:, 5]) > np.pi):
                delta = float(differences[frame, 5])
                counts[key] += 1
                events.append(
                    {
                        "episode_index": index,
                        "source_kind": source["source_kind"],
                        "source_path": source["source_path"],
                        "field": field,
                        "from_frame": rows[frame]["frame_index"],
                        "to_frame": rows[frame + 1]["frame_index"],
                        "before": float(values[frame, 5]),
                        "after": float(values[frame + 1, 5]),
                        "delta_rad": delta,
                        "residual_to_nearest_2pi_rad": float(
                            delta - 2 * np.pi * round(delta / (2 * np.pi))
                        ),
                    }
                )
        if len(rows) > 1:
            actions = np.array([r["action"][:6] for r in rows[:-1]])
            next_states = np.array([r["observation.state"][:6] for r in rows[1:]])
            alignment["pairs"] += len(actions)
            alignment["max_action_to_next_state_abs_rad"] = max(
                alignment["max_action_to_next_state_abs_rad"],
                float(np.max(abs(actions - next_states))),
            )
    return {
        "schema_version": "rc-real-audit-v1",
        "root": str(root),
        "read_only": True,
        "source_provenance_sha256": sha256(root / "conversion_provenance.json"),
        "conversion_config": json.loads((root / "conversion_config.json").read_text()),
        "parquet_sha256": files,
        "counts": counts,
        "action_alignment": alignment,
        "j6_events": events,
        "decision": "No real-data modification. Inferred measured next positions are not verified commanded targets; retain source lineage and audit raw device conventions before mixing.",
    }


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    result = audit_real(a.root)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["counts"]))


if __name__ == "__main__":
    main()
