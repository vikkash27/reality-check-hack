# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright==1.63.0", "pillow>=10,<14"]
# ///
"""Probe a running public practice engine without resetting its active episode."""
import argparse
import base64
import hashlib
import io

from PIL import Image
from playwright.sync_api import APIRequestContext, sync_playwright


def get_json(client: APIRequestContext, path: str) -> dict:
    response = client.get(path)
    if response.status != 200:
        raise ValueError(f"{path} returned HTTP {response.status}")
    return response.json()


def check_engine(client: APIRequestContext) -> None:
    get_json(client, "/healthz")
    ready = get_json(client, "/readyz")
    catalog = get_json(client, "/tasks")
    expected = {"bolt_to_tray", "bolt_and_nut_to_fixture"}
    if ready["ready"] is not True or set(ready["tasks"]) != expected:
        raise ValueError(f"Unexpected readiness response: {ready}")
    if catalog["schema_version"] != 3 or {t["task_id"] for t in catalog["tasks"]} != expected:
        raise ValueError("Expected a schema-3 catalog containing both public tasks")

    for task in catalog["tasks"]:
        if set(task["goal"]) != {"wrist", "left", "right"}:
            raise ValueError(f"Missing or unexpected goal view for {task['task_id']}")
        for view, encoded in task["goal"].items():
            label = f"{task['task_id']} / {view}"
            raw = base64.b64decode(encoded, validate=True)
            meta = task["goal_metadata"]["views"][view]
            if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
                raise ValueError(f"{label} failed the advertised checksum")
            spec = task["obs_spec"]["goal"][view]
            with Image.open(io.BytesIO(raw)) as frame:
                frame.load()
                if frame.format != "JPEG" or frame.size != (spec["width"], spec["height"]):
                    raise ValueError(f"{label} disagrees with the advertised image format or size")
                print(f"PASS {label}: {frame.width}x{frame.height} JPEG")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default="http://127.0.0.1:18091")
    args = parser.parse_args()
    with sync_playwright() as playwright:
        client = playwright.request.new_context(base_url=args.engine, timeout=15000)
        try:
            check_engine(client)
        finally:
            client.dispose()
