"""Extract the spatial patch projection of the pinned KinoVAE on a CPU volume mount."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

BASE = "d540a6a8034004c43eb81758d2ca6ab645882126"
SHA = "db1c3211548371cf42c7230d52b5a99df5072f246d6bdfdc8fee99208ef58f01"


def extract():
    path = Path("/flux/models") / BASE / "video_vae.safetensors"
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("base VAE checksum mismatch")
        f.seek(0)
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
        tensors = {}
        for key, spec in header.items():
            if "encoder.patch_embed." in key:
                start, end = spec["data_offsets"]
                f.seek(8 + size + start)
                tensors[key] = dict(
                    spec, data=base64.b64encode(f.read(end - start)).decode()
                )
        if not tensors:
            raise ValueError(list(header)[:20])
    return dict(base=BASE, vae_sha256=SHA, tensors=tensors)


if __name__ == "__main__":
    import modal

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    app = modal.App("scale-public-pretrained-stem")
    volume = modal.Volume.from_name(
        "reality-check-flux3-pilot", environment_name="main"
    )
    fn = app.function(volumes={"/flux": volume}, cpu=1, memory=512, timeout=180)(
        extract
    )
    with app.run(environment_name="main"):
        args.output.write_text(json.dumps(fn.remote(), sort_keys=True))
