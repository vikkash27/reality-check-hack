"""Preview a Project Sim request and retrieve existing jobs and asset packages."""

import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

API = "https://api.projectsim.ai"
CREATE_PATH = "/v1/variation-sets/procedural"


class AssetError(Exception):
    pass


def sample():
    body = {
        "name": "RC two-finger grasp calibration block",
        "count": 10,
        "seed": {"text": (
            "One solid rectangular calibration block for two-finger tabletop grasps. "
            "Target 80 × 40 × 25 mm with flat parallel jaw contact faces and lightly "
            "chamfered edges. Keep the nominal proportions across variants and vary "
            "surface material among matte nylon, rough rubber and brushed aluminium. "
            "Use a single rigid body with no moving parts."
        )},
        "params": {"physics": {
            "body": "rigid", "articulated": False, "collision": "convex_hull",
            "simulator": "isaac_sim_physx",
        }},
    }
    return request_preview(CREATE_PATH, body, "10 gift credits minimum; exceeds pilot cap")


def measured_preview(photo, capture):
    body = {"inputs": {
        "images": [{"upload_id": photo}],
        "capture": [{"upload_id": capture}],
    }}
    return request_preview(
        "/v1/assets/measured", body,
        "6 credits reserved up front; successful reconstruction settles at 4. Requires a calibrated capture.",
    )


def request_preview(path, body, credit_note):
    digest = hashlib.sha256(json.dumps([path, body], sort_keys=True).encode()).hexdigest()
    return {"method": "POST", "url": API + path, "credit_note": credit_note,
            "headers": {"Idempotency-Key": f"rc-calibration-{digest[:32]}",
                        "Content-Type": "application/json"}, "body": body}


class DownloadRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if req.has_header("Authorization") or urlsplit(newurl).scheme != "https":
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_get(url, *, token=None, signed=False):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        return build_opener(DownloadRedirects()).open(
            Request(url, headers=headers, method="GET"), timeout=60
        )
    except HTTPError as error:
        with error:
            detail = ""
            if not signed:
                try:
                    problem = json.loads(error.read(8192))
                    detail = clean_detail(problem.get("detail", ""), token)
                except (ValueError, AttributeError, OSError, http.client.HTTPException):
                    pass
            raise AssetError(f"HTTP {error.code}" + (f": {detail}" if detail else "")) from None
    except (URLError, ValueError, OSError, http.client.HTTPException):
        raise AssetError("Project Sim GET failed") from None


def clean_detail(detail, token):
    if not isinstance(detail, str):
        return ""
    if token:
        detail = detail.replace(token, "[redacted]")
    # Discard everything from a query delimiter onward, including any truncated value.
    detail = re.split(r"\?|%3f", detail, maxsplit=1, flags=re.IGNORECASE)[0]
    detail = " ".join(detail.split())
    detail = "".join(char for char in detail if char.isprintable())
    return detail[:240] + ("…" if len(detail) > 240 else "")


def get_record(base, collection, identifier, token):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", identifier):
        raise AssetError("Invalid Project Sim resource ID")
    with open_get(f"{base}/v1/{collection}/{identifier}", token=token) as response:
        record = json.load(response)
    if not isinstance(record, dict) or record.get("id") != identifier:
        raise AssetError("Unexpected Project Sim resource response")
    return record


def job_summary(job, token):
    result = {key: job[key] for key in (
        "id", "status", "resource", "current_stage", "progress", "retried_by", "retry_of"
    ) if key in job}
    error = job.get("error")
    if isinstance(error, dict):
        result["error"] = clean_detail(error.get("detail", ""), token)
    return result


def file_path(value):
    if not isinstance(value, str) or any(
        part in ("", ".", "..") for part in value.split("/")
    ) or any(char in value for char in "\\:\x00"):
        raise AssetError("Unsafe asset package path")
    if value.split("/")[0] == "projectsim-provenance.json":
        raise AssetError("Asset path conflicts with provenance")
    return Path(value)


def fetch_file(entry, target, allow_loopback=False):
    url = entry["url"]
    parsed = urlsplit(url)
    loopback = allow_loopback and parsed.scheme == "http" and parsed.hostname == "127.0.0.1"
    if (parsed.scheme != "https" and not loopback) or not parsed.hostname or parsed.username:
        raise AssetError("Invalid asset download URL")
    digest = hashlib.sha256()
    size = 0
    with open_get(url, signed=True) as response, target.open("xb") as output:
        if response.status != 200 or response.headers.get("Content-Range"):
            raise AssetError("Expected a full asset file response")
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
            digest.update(chunk)
            size += len(chunk)
        length = response.headers.get("Content-Length")
        if (length is not None and size != int(length)) or size == 0:
            raise AssetError("Incomplete or empty asset file")
    return {"path": entry["path"], "kind": entry["kind"], "bytes": size,
            "sha256": digest.hexdigest()}


def download(asset, destination, base):
    job = asset.get("job")
    files = asset.get("files")
    if not job or job["status"] != "complete" or not isinstance(files, list) or not files:
        raise AssetError("Asset has no complete package yet")
    if os.path.lexists(destination):
        raise AssetError("Destination already exists")
    paths = [file_path(entry["path"]) for entry in files]
    if len(set(paths)) != len(paths):
        raise AssetError("Duplicate asset package path")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix=".projectsim-", dir=destination.parent))
    try:
        entries = []
        for entry, relative in zip(files, paths, strict=True):
            target = staged / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            entries.append(fetch_file(entry, target, base.startswith("http://127.0.0.1:")))
        provenance = {
            "asset_id": asset["id"], "job_id": job["job_id"],
            "source": f"{base}/v1/assets/{asset['id']}", "files": entries,
        }
        (staged / "projectsim-provenance.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
        )
        staged.rename(destination)
    finally:
        shutil.rmtree(staged, ignore_errors=True)
    return provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-base", default=API,
                        help="Project Sim API or loopback HTTP fixture")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preview")
    measured = commands.add_parser("preview-measured")
    measured.add_argument("--photo-upload-id", required=True)
    measured.add_argument("--capture-upload-id", required=True)
    commands.add_parser("job").add_argument("job_id")
    retrieve = commands.add_parser("download")
    retrieve.add_argument("asset_id")
    retrieve.add_argument("destination", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "preview":
            result = sample()
        elif args.command == "preview-measured":
            result = measured_preview(args.photo_upload_id, args.capture_upload_id)
        else:
            base = args.api_base.rstrip("/")
            if base != API and not re.fullmatch(r"http://127\.0\.0\.1:[0-9]+", base):
                raise AssetError("API base must be Project Sim or a loopback HTTP fixture")
            token = os.environ.get("PROJECTSIM_TOKEN")
            if not token:
                raise AssetError("PROJECTSIM_TOKEN is required")
            if args.command == "job":
                result = job_summary(get_record(base, "jobs", args.job_id, token), token)
            else:
                result = download(get_record(base, "assets", args.asset_id, token),
                                  args.destination, base)
        print(json.dumps(result, indent=2))
        return 0
    except AssetError as error:
        print(f"projectsim: {error}", file=sys.stderr)
    except (KeyError, ValueError, TypeError, AttributeError, OSError, http.client.HTTPException):
        print("projectsim: invalid response or incomplete transfer/local write", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
