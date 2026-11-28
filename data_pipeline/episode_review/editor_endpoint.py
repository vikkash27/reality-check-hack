"""Modal HTTPS handler for the Encord Custom agent form and its signed editor POSTs."""

import os
from pathlib import Path

import modal

PROJECT_ID = "56cf9a2a-b5a3-4bd9-8b4f-f2a4b57db541"
APP_NAME = "reality-check-native-review"
VOLUME_NAME = "reality-check-encord-agent-enrollments"
app = modal.App(APP_NAME)
volume = modal.Volume.from_name(
    VOLUME_NAME, create_if_missing=True, environment_name="main"
)
base = Path(__file__).resolve().parents[2]
image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "encord==0.2.3",
    "encord-agents==0.2.12",
    "fastapi",
    "pillow",
    "numpy",
    "opencv-python-headless",
)
# Modal reimports the declarations inside the image. Preserve reference names so
# the local and remote function dependency lists have the same length.
references = {
    key: os.environ[key]
    for key in ("RC_ENCORD_MODAL_SECRET", "RC_ENCORD_SDK_MODAL_SECRET")
    if os.environ.get(key)
}
if references:
    image = image.env(references)
for name in (
    "data_pipeline/episode_review/encord.py",
    "data_pipeline/episode_review/store.py",
    "data_pipeline/episode_review/learner.py",
    "evaluation/encord_review/encord_agent.py",
):
    image = image.add_local_file(base / name, "/root/" + name)


# Signing and SDK writes have independent credentials and rotation schedules.
def named_secret(variable, required_key):
    name = os.environ.get(variable)
    if not name:
        return []
    return [
        modal.Secret.from_name(
            name, environment_name="main", required_keys=[required_key]
        )
    ]


webhook_secrets = named_secret("RC_ENCORD_MODAL_SECRET", "ENCORD_WEBHOOK_SECRET")
sdk_secrets = named_secret("RC_ENCORD_SDK_MODAL_SECRET", "ENCORD_SSH_KEY")


@app.function(
    image=image,
    volumes={"/enrollment": volume},
    timeout=180,
    min_containers=0,
    max_containers=1,
    secrets=[*webhook_secrets, *sdk_secrets],
)
@modal.asgi_app()
def editor():
    from encord_agents.core.data_model import EditorAgentResponse, FrameData
    from encord_agents.core.utils import get_user_client
    from encord_agents.core.webhooks import WebhookVerificationError, verify_signature
    from encord_agents.fastapi.cors import get_encord_app
    from fastapi import HTTPException, Request

    from data_pipeline.episode_review.store import digest, read

    api = get_encord_app()

    @api.get("/health")
    def health():
        return {"service": APP_NAME, "protocol": "encord-editor-frame/v1"}

    @api.post("/", response_model=EditorAgentResponse)
    async def review(body: FrameData, request: Request):
        if str(body.project_hash) != PROJECT_ID:
            raise HTTPException(403, "Project is outside this agent's enrollment")
        signature = request.headers.get("X-Encord-Signature")
        timestamp = request.headers.get("X-Encord-Timestamp")
        if not signature or not timestamp:
            raise HTTPException(401, "A signed Encord request is required")
        if not os.environ.get("ENCORD_WEBHOOK_SECRET"):
            raise HTTPException(503, "Encord signing secret has not been bound")
        try:
            verify_signature(
                await request.body(), signature=signature, timestamp=timestamp
            )
        except WebhookVerificationError:
            raise HTTPException(401, "Invalid Encord request signature") from None
        volume.reload()
        path = Path("/enrollment/items") / (str(body.data_hash) + ".json")
        if not path.is_file():
            raise HTTPException(
                403, "Data unit is outside the private practice enrollment"
            )
        record = read(path)
        item = record["item"]
        if (
            record["project_id"] != PROJECT_ID
            or str(body.data_hash) != item["data_hash"]
            or digest(item) != record["sha256"]
            or body.frame >= item["frame_count"]
        ):
            raise HTTPException(409, "Practice enrollment or requested frame mismatch")
        if not os.environ.get("ENCORD_SSH_KEY"):
            raise HTTPException(503, "Project SDK identity has not been bound")
        try:
            from data_pipeline.episode_review.encord import label_one

            proof = label_one(get_user_client(), item)
        except Exception:
            # The runner or operator can retry. Never return a pathway for a failed save.
            raise HTTPException(
                503, "Label write or readback unavailable; task retained"
            ) from None
        return EditorAgentResponse(
            message="Machine labels verified; awaiting human review.",
            decision=proof["pathway_name"],
        )

    return api


@app.function(image=image, secrets=webhook_secrets, timeout=120)
def probe_signing():
    """Probe the deployed signature gate with a reserved, unenrolled UUID. No SDK identity."""
    import hashlib
    import hmac
    import json
    import time
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    secret = os.environ["ENCORD_WEBHOOK_SECRET"]
    body = json.dumps(
        {
            "projectHash": PROJECT_ID,
            "dataHash": "00000000-0000-0000-0000-000000000000",
            "frame": 0,
        }
    ).encode()
    timestamp = str(int(time.time()))
    signature = hmac.new(
        secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256
    ).hexdigest()
    url = "https://vikkash27--reality-check-native-review-editor.us-east.modal.run/"
    proof = {}
    for label, sig, expected in (
        ("bad_signature", "0" * 64, 401),
        ("signed_unenrolled_request", signature, 403),
    ):
        req = Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "X-Encord-Timestamp": timestamp,
                "X-Encord-Signature": sig,
            },
        )
        try:
            with urlopen(req, timeout=45) as response:
                status = response.status
        except HTTPError as error:
            status = error.code
        proof[label] = status
        if status != expected:
            raise ValueError(f"{label} returned {status}, expected {expected}")
    return proof


@app.local_entrypoint()
def enroll(manifest: str, enrollment: str, media_root: str):
    """Publish only verified label proposals. The HTTPS handler cannot accept enrollment writes."""
    import io
    import json

    from data_pipeline.episode_review.encord import bind
    from data_pipeline.episode_review.store import digest, encode

    items = bind(Path(manifest), Path(enrollment), Path(media_root))
    if any(not item["data_hash"] for item in items):
        raise ValueError(
            "Remote data IDs from completed operator registration are required"
        )
    for item in items:
        record = {"project_id": PROJECT_ID, "item": item, "sha256": digest(item)}
        name = "items/" + item["data_hash"] + ".json"
        try:
            saved = b"".join(volume.read_file(name))
        except FileNotFoundError:
            with volume.batch_upload() as uploader:
                uploader.put_file(io.BytesIO(encode(record)), name)
            saved = b"".join(volume.read_file(name))
        if saved != encode(record):
            raise ValueError("Conflicting remote enrollment")
    print(json.dumps({"enrolled": len(items), "volume": VOLUME_NAME}))
