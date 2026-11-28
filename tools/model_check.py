"""Check an actual FLUX snapshot; deliberately reject the hold smoke backend.

This gate exercises local load/act through the unchanged official self-test.
It does not replace offline-image practice or prove manipulation performance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def require_model_config(weights: Path) -> dict:
    if not weights.is_dir():
        raise ValueError(f"Model snapshot directory is missing: {weights}")
    path = weights / "policy_config.json"
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read model policy_config.json: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError("policy_config.json must be an object")
    if config.get("backend") != "flux":
        raise ValueError("Model check requires backend='flux'; hold verifies plumbing only. Use make check for smoke checks.")
    if type(config.get("config_version")) is not int or config["config_version"] != 1:
        raise ValueError("Model configuration requires config_version=1")
    if type(config.get("chunk_size")) is not int or not 1 <= config["chunk_size"] <= 16:
        raise ValueError("Model configuration requires chunk_size from 1 to 16")
    if "smoke" in str(config.get("purpose", "")).lower():
        raise ValueError("This snapshot is still labelled as a smoke configuration; export the actual model configuration.")
    return config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    args = parser.parse_args()
    weights = args.weights.expanduser().resolve()
    try:
        require_model_config(weights)
    except ValueError as exc:
        parser.error(str(exc))
    print("Checking the actual FLUX snapshot. This is not a hold-backend smoke check.", flush=True)
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/run_checks.py"), "--weights", str(weights)],
        cwd=ROOT,
    )
    if result.returncode:
        return result.returncode
    print("MODEL CONTRACT PASSED. Next: pinned offline-image practice and measured task completion.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
