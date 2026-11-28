"""Private, exact public-model staging on a CPU worker."""

import hashlib
import json
from pathlib import Path
import time

from constants import MODEL, MODEL_SHA, REMOTE
from huggingface_hub import HfApi, snapshot_download

root = Path("/artifacts") / REMOTE
root.mkdir(parents=True, exist_ok=True)

started = time.monotonic()
metadata = HfApi().model_info(MODEL, revision=MODEL_SHA, files_metadata=True)
assert metadata.sha == MODEL_SHA and not metadata.gated and not metadata.private
snapshot = root / "snapshot"
snapshot_download(MODEL, revision=MODEL_SHA, local_dir=snapshot, max_workers=5)
rows = {}
for entry in metadata.siblings:
    path = snapshot / entry.rfilename
    if not path.is_file():
        raise ValueError(f"Missing {entry.rfilename}")
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if entry.lfs and digest != entry.lfs.sha256:
        raise ValueError(f"Digest mismatch {entry.rfilename}")
    rows[entry.rfilename] = {"bytes": path.stat().st_size, "sha256": digest}
record = dict(
    model=MODEL,
    revision=MODEL_SHA,
    card_data=metadata.card_data.to_dict() if metadata.card_data else {},
    private=False,
    gated=False,
    files=rows,
    elapsed_s=time.monotonic() - started,
)
(root / "inventory.json").write_text(json.dumps(record, indent=2) + "\n")
print(
    "STAGED", json.dumps({k: v for k, v in record.items() if k != "files"}), flush=True
)
