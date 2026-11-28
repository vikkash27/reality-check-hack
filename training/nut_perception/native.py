"""Frozen FLUX.3 Action KinoVAE spatial maps. Can encode new wire JPEGs online."""
import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np

BASE = "d540a6a8034004c43eb81758d2ca6ab645882126"
INVENTORY = "a21a55995a699671e96cdd18e42b31b182b767e06f1c114ce39ea3a2df78fdbc"


class Encoder:
    def __init__(self, weights):
        import torch
        from flux_action.models.video_vae import load_video_vae, Natten3D
        weights = Path(weights)
        inventory = (weights / "inventory.json").read_bytes()
        if hashlib.sha256(inventory).hexdigest() != INVENTORY:
            raise ValueError("unexpected base inventory")
        path = weights / "video_vae.safetensors"
        # Hash the actual VAE file before use; no other model component is loaded.
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != json.loads(inventory)[path.name]["sha256"]:
                raise ValueError("unexpected visual encoder")
        self.model = load_video_vae(str(path), device="cuda", compile_model=False)
        for module in self.model.module.modules():
            if isinstance(module, Natten3D) and module.qk_norm:
                for norm in (module.q_norm, module.k_norm):
                    norm.register_forward_hook(lambda m, inputs, out: out.to(inputs[0].dtype))
        self.torch = torch

    def batch(self, jpegs):
        from PIL import Image
        images = []
        for jpg in jpegs:
            with Image.open(io.BytesIO(jpg)) as im:
                rgb = np.asarray(im.convert("RGB"))
            if rgb.shape != (360, 640, 3):
                raise ValueError("expected schema 3 side camera")
            images.append(np.pad(rgb, ((0, 24), (0, 0), (0, 0)), mode="edge"))
        torch = self.torch
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to("cuda").float()/127.5 - 1
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.model.encode_frame(x)
        if tuple(z.shape[1:]) != (96, 1, 12, 20) or not torch.isfinite(z).all():
            raise ValueError("invalid native output")
        return z[:, :, 0].permute(0, 2, 3, 1).float().cpu().numpy().astype(np.float16)

    def __call__(self, jpeg):
        return self.batch([base64.b64decode(jpeg)])[0].astype(np.float32)


if __name__ == "__main__":
    import sys
    import time
    weights, images, output = map(Path, sys.argv[1:])
    output.mkdir(parents=True, exist_ok=False)
    files = sorted(images.glob("*.jpg"))
    encoder = Encoder(weights)
    for start in range(0, len(files), 4):
        batch = files[start:start+4]
        contents = [p.read_bytes() for p in batch]
        assert all(hashlib.sha256(b).hexdigest() == p.stem for b, p in zip(contents, batch))
        for p, z in zip(batch, encoder.batch(contents)):
            np.save(output / (p.stem + ".npy"), z, allow_pickle=False)
        print(f"{start + len(batch)}/{len(files)}", flush=True)
    (output / "complete.json").write_text(json.dumps({"frames": len(files), "base": BASE,
        "gpu": encoder.torch.cuda.get_device_name(), "torch": encoder.torch.__version__,
        "peak_bytes": encoder.torch.cuda.max_memory_allocated(), "time": time.time()}))
