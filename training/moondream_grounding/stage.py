"""Stage the exact public source and weight files before offline inference."""

import json
from pathlib import Path
import shutil
import time

from constants import MODEL, MODEL_SHA, REMOTE_MODEL, TOKENIZER, TOKENIZER_SHA


def main():
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    started = time.monotonic()
    root = Path("/artifacts" + REMOTE_MODEL)
    ready = root / "inventory.json"
    if ready.exists():
        print(ready.read_text(), flush=True)
        return
    api = HfApi()
    metadata = api.model_info(MODEL, revision=MODEL_SHA, files_metadata=True)
    token_metadata = api.model_info(TOKENIZER, revision=TOKENIZER_SHA, files_metadata=True)
    if metadata.sha != MODEL_SHA or metadata.card_data.license != "apache-2.0":
        raise RuntimeError("Checkpoint provenance or licence mismatch")
    if token_metadata.sha != TOKENIZER_SHA or token_metadata.gated or token_metadata.private:
        raise RuntimeError("Tokenizer provenance mismatch")
    size = next(row.size for row in metadata.siblings if row.rfilename == "model.safetensors")
    stage = root / "moondream_snapshot"
    snapshot_download(
        MODEL, revision=MODEL_SHA, local_dir=stage,
        allow_patterns=["*.py", "*.json", "model.safetensors", "README.md", "LICENSE*", "NOTICE*"],
    )
    if (stage / "model.safetensors").stat().st_size != size:
        raise RuntimeError("Incomplete weights")
    tokenizer = hf_hub_download(TOKENIZER, "tokenizer.json", revision=TOKENIZER_SHA)
    shutil.copyfile(tokenizer, root / "starmie.json")
    bundled_identical = (stage / "tokenizer.json").read_bytes() == (root / "starmie.json").read_bytes()
    shutil.rmtree(stage / ".cache", ignore_errors=True)
    ready.write_text(json.dumps(dict(model=MODEL, model_sha=MODEL_SHA, license="apache-2.0",
                                     tokenizer=TOKENIZER, tokenizer_sha=TOKENIZER_SHA,
                                     bundled_tokenizer_identical=bundled_identical,
                                     bytes=size, elapsed_s=round(time.monotonic()-started, 3))) + "\n")
    print(ready.read_text(), flush=True)


if __name__ == "__main__":
    main()
