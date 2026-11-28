"""Download only the public pinned files needed to reconstruct SmolVLA offline."""

import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

BASE = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
PROCESSOR = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
ROOT = Path("pretrained") / "smolvla" / BASE


def stage(mount):
    root = Path(mount) / ROOT
    root.mkdir(parents=True, exist_ok=True)
    receipt = {}
    for subdir, repo, revision in [
        ("base", "lerobot/smolvla_base", BASE),
        ("processor", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct", PROCESSOR),
    ]:
        info = HfApi(token=False).model_info(
            repo, revision=revision, files_metadata=True
        )
        assert info.sha == revision and not info.gated and not info.private
        assert info.card_data.license == "apache-2.0"
        entries = {}
        for sibling in info.siblings:
            name = sibling.rfilename
            if "/" in name or not (
                name.endswith((".json", ".txt", ".safetensors")) or name == "README.md"
            ):
                continue
            if subdir == "processor" and name.endswith(".safetensors"):
                continue
            path = Path(
                hf_hub_download(
                    repo, name, revision=revision, local_dir=root / subdir, token=False
                )
            )
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if sibling.lfs and digest != sibling.lfs.sha256:
                raise ValueError(f"LFS checksum mismatch for {name}")
            entries[name] = {"bytes": path.stat().st_size, "sha256": digest}
        receipt[subdir] = {
            "repo": repo,
            "revision": revision,
            "license": info.card_data.license,
            "files": entries,
        }
    (root / "inventory.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("Verified and staged", root, flush=True)


if __name__ == "__main__":
    stage("/data")
