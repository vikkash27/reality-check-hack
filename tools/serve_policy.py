"""Start the supplied SDK server for local development; this is not the judged runtime."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535 (0 selects an available port)")
    weights = args.weights.expanduser().resolve()
    if not weights.is_dir():
        parser.error(f"Weights directory does not exist: {weights}")
    os.environ["RC_WEIGHTS_DIR"] = str(weights)
    sys.path[:0] = [str(ROOT / "rc_sdk"), str(ROOT)]
    from rc_sdk.contract import check_manifest_schema
    from rc_sdk.server import PolicyServer, import_policy
    manifest = json.loads((ROOT / "manifest.json").read_text())
    check_manifest_schema(manifest)
    policy = import_policy(manifest["entry_point"])
    server = PolicyServer(args.port, policy)
    server.start_load()
    print(f"Local SDK server: http://127.0.0.1:{server.server_address[1]}; weights: {weights}", flush=True)
    print("This checks development behaviour; use official practice for runtime isolation and packaging.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
