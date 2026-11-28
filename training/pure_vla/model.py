"""Standalone, randomly initialised policy. Requires only torch and numpy at inference."""
import hashlib
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn


def tokenize(instruction):
    # A deterministic open vocabulary. Learned embeddings are the only token semantics.
    pieces = re.findall(r"\w+|[^\w\s]", instruction.casefold())[:64]
    ids = [1 + int.from_bytes(hashlib.blake2s(t.encode(), digest_size=4).digest(), "little") % 4095 for t in pieces]
    return ids + [0] * (64 - len(ids))


class DirectPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.eye = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Flatten(), nn.Linear(32 * 3 * 5, 64), nn.LayerNorm(64),
        )
        self.embed = nn.Embedding(4096, 32, padding_idx=0)
        self.words = nn.Conv1d(32, 48, 3, padding=1)
        self.proprio = nn.Sequential(nn.Linear(7, 64), nn.SiLU(), nn.Linear(64, 64))
        self.head = nn.Sequential(nn.Linear(9 * 64 + 48 + 64, 256), nn.LayerNorm(256),
                                  nn.SiLU(), nn.Linear(256, 192), nn.SiLU(), nn.Linear(192, 42))
        self.register_buffer("state_mean", torch.zeros(7))
        self.register_buffer("state_scale", torch.ones(7))

    def forward(self, images, tokens, state):
        b = images.shape[0]
        pixels = images.reshape(-1, 24, 40, 3).permute(0, 3, 1, 2).float() / 127.5 - 1
        eyes = self.eye(pixels).reshape(b, 6, 64)
        comparison = eyes[:, 3:] - eyes[:, :3]
        words = self.words(self.embed(tokens).transpose(1, 2)).relu()
        words = words.masked_fill((tokens == 0).unsqueeze(1), 0).amax(2)
        state = self.proprio((state - self.state_mean) / self.state_scale)
        fused = torch.cat((eyes.flatten(1), comparison.flatten(1), words, state), dim=1)
        raw = self.head(fused).reshape(b, 6, 7)
        return torch.cat((raw[..., :6].tanh() * .05, raw[..., 6:].sigmoid()), dim=-1)

    @torch.inference_mode()
    def act(self, images, instruction, state):
        device = self.state_mean.device
        images = np.asarray(images)
        state = np.asarray(state, dtype=np.float32)
        if images.shape != (6, 24, 40, 3) or images.dtype != np.uint8:
            raise ValueError("Expected six uint8 RGB views, each 24 by 40")
        if state.shape != (7,) or not np.isfinite(state).all():
            raise ValueError("Expected six measured joints and measured gripper opening")
        return self(torch.as_tensor(images.copy(), device=device)[None],
                    torch.tensor([tokenize(instruction)], device=device),
                    torch.as_tensor(state.copy(), device=device)[None])[0].cpu().numpy()


def load_policy(checkpoint, device="cpu"):
    data = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    if data["format"] != "pure-vla-1":
        raise ValueError("Unsupported direct policy checkpoint")
    model = DirectPolicy()
    model.load_state_dict(data["model"])
    return model.to(device).eval()
