"""Stage pinned BFL weights in a team Modal volume using CPU only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

REPO = "black-forest-labs/flux-3-action-base"
REVISION = "d540a6a8034004c43eb81758d2ca6ab645882126"
VOLUME = "reality-check-flux3-pilot"
MOUNT = Path("/flux")
LARGE_FILES = {
    "flux-3-action-base.safetensors", "video_vae.safetensors",
    "text_encoder/model-00001-of-00002.safetensors", "text_encoder/model-00002-of-00002.safetensors",
}


class LocalAuthorization(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = super().redirect_request(req, fp, code, msg, headers, newurl)
        if target and urlsplit(newurl).hostname != "huggingface.co":
            target.remove_header("Authorization")
        return target


class FirstResponse(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def prepare(directory, token):
    """Keep the Hub credential local. Give the transfer worker file-scoped, expiring links."""
    api = f"https://huggingface.co/api/models/{REPO}/tree/{REVISION}?recursive=true"
    with build_opener(LocalAuthorization()).open(Request(api, headers={"Authorization": "Bearer " + token}), timeout=30) as response:
        entries = json.load(response)
    blobs, urls = {}, {}
    for entry in entries:
        name = entry["path"]
        if entry["type"] != "file" or not (name in LARGE_FILES or name.startswith("text_encoder/")
                                          or name in {"README.md", "LICENSE.md", "config.json"}):
            continue
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
        request = Request(url, headers={"Authorization": "Bearer " + token},
                          method="HEAD" if name in LARGE_FILES else "GET")
        if name in LARGE_FILES:
            try:
                build_opener(FirstResponse()).open(request, timeout=30).close()
            except HTTPError as error:
                location = error.headers.get("Location", "")
                if error.code not in (302, 307) or urlsplit(location).scheme != "https":
                    raise RuntimeError(f"Hub denied the pinned weight file {name}: HTTP {error.code}") from None
            else:
                raise RuntimeError(f"Expected a signed download redirect for {name}")
            urls[name] = location
            checksum = entry["lfs"]["oid"]
            if not re.fullmatch(r"[a-f0-9]{64}", checksum):
                raise ValueError(f"Hub omitted the LFS checksum for {name}")
        else:
            with build_opener(LocalAuthorization()).open(request, timeout=30) as response:
                data = response.read()
            if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != entry["oid"]:
                raise ValueError(f"Git object mismatch for {name}")
            dest = directory / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            checksum = hashlib.sha256(data).hexdigest()
        blobs[name] = {"size": entry["size"], "sha256": checksum}
    if urls.keys() != LARGE_FILES:
        raise ValueError("Incomplete pinned weights inventory")
    (directory / "inventory.json").write_text(json.dumps(blobs, sort_keys=True))
    return urls


def stage_in_volume():
    inputs = Path("/stage-files")
    expected = json.loads((inputs / "inventory.json").read_text())
    urls = json.loads(os.environ.pop("RC_SIGNED_WEIGHT_FILES"))
    root = MOUNT / "models"
    root.mkdir(exist_ok=True)
    final = root / REVISION
    if final.is_dir():
        if json.loads((final / "inventory.json").read_text()) != expected:
            raise ValueError("Existing snapshot has a different inventory")
        print(f"Already staged {REVISION}", flush=True)
        return
    work = Path(tempfile.mkdtemp(prefix=".staging-", dir=root))
    try:
        for name, entry in expected.items():
            dest = work / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("wb") as out:
                if name in urls:
                    try:
                        with urlopen(urls[name], timeout=120) as response:
                            shutil.copyfileobj(response, out, length=8 << 20)
                    except (OSError, ValueError) as exc:
                        raise RuntimeError(f"Transfer of {name} failed ({type(exc).__name__})") from None
                else:
                    with (inputs / name).open("rb") as source:
                        shutil.copyfileobj(source, out)
            with dest.open("rb") as data:
                size = dest.stat().st_size
                if size != entry["size"]:
                    raise ValueError(f"Size mismatch for {name}: {size} vs expected {entry['size']}")
                if hashlib.file_digest(data, "sha256").hexdigest() != entry["sha256"]:
                    raise ValueError(f"SHA-256 mismatch for {name}")
            print(f"Verified {name} ({entry['size']} bytes)", flush=True)
        shutil.copyfile(inputs / "inventory.json", work / "inventory.json")
        # Concurrent successful transfers have identical verified contents.
        try:
            work.rename(final)
        except OSError:
            if not final.is_dir() or json.loads((final / "inventory.json").read_text()) != expected:
                raise
        print(json.dumps({"repo": REPO, "revision": REVISION, "files": len(expected),
                          "bytes": sum(entry["size"] for entry in expected.values())}), flush=True)
    finally:
        if work.exists():
            shutil.rmtree(work)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token-file", type=Path, help="Protected local file containing the Hugging Face token")
    args = parser.parse_args()
    token = args.token_file.read_text().strip() if args.token_file else os.environ.get("HF_TOKEN")
    if not token:
        parser.error("Supply --token-file or HF_TOKEN")
    import modal
    with tempfile.TemporaryDirectory() as tmp:
        inputs = Path(tmp)
        urls = prepare(inputs, token)
        image = (modal.Image.debian_slim(python_version="3.12").add_local_dir(inputs, "/stage-files")
                 .add_local_file(Path(__file__).resolve(), "/stage_flux.py"))
        volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
        with modal.App("reality-check-stage-flux").run(environment_name="main") as app:
            worker = modal.Sandbox.create("python", "-u", "/stage_flux.py", "_worker", app=app, image=image,
                    volumes={str(MOUNT): volume}, cpu=2, memory=2048, timeout=1800,
                    secrets=[modal.Secret.from_dict({"RC_SIGNED_WEIGHT_FILES": json.dumps(urls)})])
            try:
                for line in worker.stdout:
                    print(line, end="", flush=True)
                worker.wait(raise_on_termination=False)
                print(worker.stderr.read(), file=sys.stderr)
                return worker.returncode
            finally:
                worker.terminate()


if __name__ == "__main__":
    if sys.argv[1:] == ["_worker"]:
        stage_in_volume()
    else:
        sys.exit(main())
