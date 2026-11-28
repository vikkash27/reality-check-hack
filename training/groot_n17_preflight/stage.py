"""Public-only immutable snapshot staging in a CPU sandbox."""

import hashlib
import json
import time
from pathlib import Path

from constants import MODEL, MODEL_SHA, QWEN, QWEN_SHA, ROOT
from huggingface_hub import snapshot_download

root = Path("/artifacts" + ROOT)
root.mkdir(parents=True, exist_ok=True)
start = time.monotonic()
snapshot_download(
    MODEL,
    revision=MODEL_SHA,
    local_dir=root / "checkpoint",
    allow_patterns=[
        "config.json",
        "model-*.safetensors",
        "model.safetensors.index.json",
        "LICENSE",
        "NOTICE",
        "README.md",
        "processor_config.json",
        "statistics.json",
        "embodiment_id.json",
    ],
)
snapshot_download(
    QWEN,
    revision=QWEN_SHA,
    local_dir=root / "public_qwen_processor",
    allow_patterns=["*.json", "vocab.json", "merges.txt", "LICENSE", "README.md"],
)
files = {}
for file in root.rglob("*"):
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
    "qwen_processor": QWEN,
    "qwen_revision": QWEN_SHA,
    "elapsed_s": time.monotonic() - start,
    "files": files,
}
(root / "inventory.json").write_text(json.dumps(result, indent=2) + "\n")
print(
    "RESULT " + json.dumps({k: v for k, v in result.items() if k != "files"}),
    flush=True,
)
