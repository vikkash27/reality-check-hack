"""Create explicit HOLD smoke configuration, not learned policy weights."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path


def write_smoke_config(output: Path, chunk_size: int = 16) -> Path:
    if type(chunk_size) is not int or not 1 <= chunk_size <= 16:
        raise ValueError("chunk_size must be an integer from 1 to 16")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "policy_config.json"
    config = {
        "config_version": 1,
        "backend": "hold",
        "chunk_size": chunk_size,
        "purpose": "contract_smoke_only_not_a_trained_policy",
    }
    # Avoid overwriting a real model's config through a mistyped output path.
    if path.is_symlink():
        raise ValueError(f"Refusing to replace a symlink configuration: {path}")
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Refusing to overwrite unreadable/non-JSON configuration: {path}") from exc
        if (not isinstance(existing, dict) or existing.get("purpose") != config["purpose"]
                or existing.get("backend") != "hold"):
            raise ValueError(f"Refusing to overwrite non-smoke configuration: {path}")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(config, indent=2) + "\n")
        # The runtime mounts this non-secret fixture read-only as uid 10001.
        temporary.chmod(0o644)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--chunk-size", type=int, choices=range(1, 17), default=16)
    args = parser.parse_args()
    try:
        path = write_smoke_config(args.output, args.chunk_size)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Created HOLD contract-smoke config: {path}")


if __name__ == "__main__":
    main()
