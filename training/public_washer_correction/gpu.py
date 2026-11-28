"""One worker invocation. Extract each distinct release frame once and fit frozen heads."""

import base64
import gzip
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from .fit import fit
from .head import digest

BASE = "d540a6a8034004c43eb81758d2ca6ab645882126"
NATIVE_SHA = "70ebefe0869cb83aa4a0591ef4d62edeb950ac1bab035083a2ce1c3361aba735"


def work(root, output):
    import native
    from rc_sdk.server import PolicyServer

    from .online import LearnedWasherPolicy

    if digest(Path(native.__file__)) != NATIVE_SHA:
        raise ValueError("unexpected encoder implementation")
    start = time.monotonic()
    maps = root / "maps"
    maps.mkdir(exist_ok=True)
    weights = Path("/flux/models") / BASE
    for name in ("inventory.json", "video_vae.safetensors"):
        (root / name).symlink_to(weights / name)
    os.environ["RC_WEIGHTS_DIR"] = str(root)
    with gzip.open(root / "online-replay.jsonl.gz", "rt") as stream:
        requests = [json.loads(line) for line in stream]
    probe = hashlib.sha256(
        base64.b64decode(requests[-1]["packet"]["images"]["wrist"])
    ).hexdigest()
    paths = [
        p
        for p in sorted((root / "rgb").glob("*.jpg"))
        if p.stem != probe and not (maps / (p.stem + ".npy")).exists()
    ]
    encoder = native.Encoder(root)

    def extract(batch, encoder):
        for p, latent in zip(
            batch, encoder.batch([p.read_bytes() for p in batch]), strict=True
        ):
            with (maps / (p.stem + ".npy")).open("xb") as f:
                np.save(f, latent, allow_pickle=False)

    for index in range(0, len(paths), 4):
        extract(paths[index : index + 4], encoder)
    fit(root, json.loads((root / "admission.json").read_text()))

    # Share the same loaded VAE between extraction and HTTP. Reload the frozen head from bytes.
    class Probe(LearnedWasherPolicy):
        def embedding(self, sample):
            key = sample["sha256"]
            path = maps / (key + ".npy")
            if path.exists():
                raise ValueError("online probe would repeat extraction")
            z = super().embedding(sample)
            with path.open("xb") as f:
                np.save(f, z, allow_pickle=False)
            self.online_sha = key
            return z

    policy = Probe()
    # Release the extraction instance before the actual participant loads from its mounted files.
    import gc

    del encoder
    gc.collect()
    import torch

    torch.cuda.empty_cache()
    server = PolicyServer(0, policy)
    server.start_load()
    if not server.ready.wait(60):
        raise RuntimeError(f"HTTP load failed: {server.load_error}")
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    url = f"http://127.0.0.1:{server.server_port}/act"
    latencies = []
    receipt = {}
    try:
        for row in requests:
            packet = row["packet"]
            req = Request(
                url,
                data=json.dumps(packet).encode(),
                headers={"Content-Type": "application/json"},
            )
            tick = time.monotonic()
            with urlopen(req, timeout=20) as response:
                answer = json.load(response)
                if (
                    response.headers["X-RC-Step"] != str(packet["step"])
                    or answer["episode_id"] != packet["episode_id"]
                ):
                    raise ValueError("runtime echo mismatch")
            latencies.append(time.monotonic() - tick)
        receipt.update(
            head=policy.head_info,
            step=packet["step"],
            online_frame=getattr(policy, "online_sha", None),
            cpu_reference=row["classical"]["actions"][0],
            gpu_action=answer["action"]["actions"][0],
            calls=len(requests),
            cumulative_s=sum(latencies),
            release_call_s=latencies[-1],
        )
    except Exception as exc:
        receipt["error"] = repr(exc)
    finally:
        server.shutdown()
        server.server_close()
    if not (maps / (probe + ".npy")).exists():
        # Preserve the feature panel if architecture-sensitive router replay missed the probe.
        z = policy.encoder.batch([(root / "rgb" / (probe + ".jpg")).read_bytes()])[0]
        np.save(maps / (probe + ".npy"), z, allow_pickle=False)
    receipt.update(
        expected_frame=probe,
        peak_bytes=torch.cuda.max_memory_allocated(),
        gpu=torch.cuda.get_device_name(),
        extraction_and_http_s=time.monotonic() - start,
        torch_version=torch.__version__,
    )
    (root / "http.json").write_text(json.dumps(receipt, indent=2))
    import tarfile

    with tarfile.open(output, "x:gz") as tar:
        for name in (
            "frozen.json",
            "flux.npz",
            "rgb.npz",
            "rgb_only.npz",
            "maps",
            "http.json",
        ):
            tar.add(root / name, arcname=name)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    work(Path(sys.argv[1]), Path(sys.argv[2]))
