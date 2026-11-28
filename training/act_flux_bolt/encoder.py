import io

import numpy as np
from PIL import Image
import torch
from native_flux_reference import Encoder


class SpatialEncoder(Encoder):
    """Native frozen single-frame KinoVAE with ACT's input resize."""

    def batch(self, jpeg):
        images = []
        for payload in jpeg:
            with Image.open(io.BytesIO(payload)) as im:
                rgb = np.asarray(
                    im.convert("RGB").resize((192, 108), Image.Resampling.BILINEAR)
                )
            images.append(np.pad(rgb, ((0, 52), (0, 0), (0, 0)), mode="edge"))
        x = (
            torch.from_numpy(np.stack(images)).to("cuda").permute(0, 3, 1, 2).float()
            / 127.5
            - 1
        )
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.model.encode_frame(x)[:, :, 0].half().contiguous()
        if z.shape[1:] != (96, 5, 6) or not torch.isfinite(z).all():
            raise ValueError(f"Unexpected KinoVAE output {z.shape}")
        return z
