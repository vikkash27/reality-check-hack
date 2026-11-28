"""Stage one public self-contained Xiaomi snapshot with hashes."""

import hashlib
import json
import time
from pathlib import Path

from constants import MODEL, MODEL_SHA, REMOTE
from huggingface_hub import HfApi, snapshot_download

root = Path("/artifacts" + REMOTE)
root.mkdir(parents=True, exist_ok=True)
start = time.monotonic()
metadata = HfApi().model_info(MODEL, revision=MODEL_SHA, files_metadata=True)
assert (
    metadata.sha == MODEL_SHA
    and metadata.gated is False
    and metadata.card_data.license == "apache-2.0"
)
snapshot_download(MODEL, revision=MODEL_SHA, local_dir=root / "checkpoint")
files = {}
for file in (root / "checkpoint").rglob("*"):
    if file.is_file() and ".cache" not in file.parts:
        with file.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        files[str(file.relative_to(root))] = {
            "sha256": digest,
            "bytes": file.stat().st_size,
        }
result = {
    "model": MODEL,
    "revision": MODEL_SHA,
    "license": "apache-2.0",
    "elapsed_s": time.monotonic() - start,
    "files": files,
}
(root / "inventory.json").write_text(json.dumps(result, indent=2) + "\n")
print(
    "RESULT " + json.dumps({k: v for k, v in result.items() if k != "files"}),
    flush=True,
)
