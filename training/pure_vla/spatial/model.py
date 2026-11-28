"""A direct six-action policy with goal- and language-conditioned spatial features."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..model import tokenize


class SpatialPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.GroupNorm(6, 48), nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1), nn.GroupNorm(6, 48), nn.SiLU(),
        )
        self.embed = nn.Embedding(4096, 48, padding_idx=0)
        self.words = nn.Conv1d(48, 64, 3, padding=1)
        self.state = nn.Sequential(nn.Linear(7, 64), nn.SiLU(), nn.Linear(64, 64))
        self.view_ids = nn.Parameter(torch.empty(3, 32))
        nn.init.normal_(self.view_ids, std=.02)
        self.condition = nn.Linear(160, 96)
        self.compare = nn.Conv2d(3 * 48, 48, 1)
        self.heatmaps = nn.Conv2d(48, 16, 1)
        self.appearance = nn.Conv2d(48, 8, 1)
        self.coarse = nn.Conv2d(48, 8, 1)
        self.fuse = nn.Sequential(nn.Linear(3 * (16 * 10 + 8 * 3 * 6) + 128, 384),
                                  nn.LayerNorm(384), nn.SiLU(), nn.Linear(384, 256), nn.SiLU())
        self.joints = nn.Linear(256, 36)
        self.gripper = nn.Linear(256, 6)
        self.register_buffer("state_mean", torch.zeros(7))
        self.register_buffer("state_scale", torch.ones(7))
        y, x = torch.meshgrid(torch.linspace(-1, 1, 7), torch.linspace(-1, 1, 12), indexing="ij")
        self.register_buffer("grid", torch.stack([x, y], -1).reshape(84, 2))

    def encode(self, current, goal, tokens, state):
        b = len(state)
        six = torch.cat([current, goal], dim=1)
        images = six.reshape(-1, 54, 96, 3).permute(0, 3, 1, 2).float().div(127.5).sub(1)
        eyes = self.vision(images).reshape(b, 6, 48, 7, 12)
        current, goal = eyes[:, :3], eyes[:, 3:]
        paired = torch.cat([current, goal, goal - current], dim=2).reshape(-1, 144, 7, 12)
        feat = self.compare(paired)
        text = self.words(self.embed(tokens).transpose(1, 2)).relu()
        text = text.masked_fill(tokens[:, None] == 0, 0).amax(2)
        state = self.state((state - self.state_mean) / self.state_scale)
        context = torch.cat([text, state], dim=1)
        conditions = torch.cat([context[:, None].expand(-1, 3, -1), self.view_ids[None].expand(b, -1, -1)], -1)
        scale, bias = self.condition(conditions).reshape(-1, 96, 1, 1).chunk(2, dim=1)
        feat = F.silu(feat * (1 + scale) + bias)
        attention = self.heatmaps(feat).flatten(2).float().softmax(-1)
        xy = attention @ self.grid
        local = attention @ self.appearance(feat).flatten(2).transpose(1, 2).float()
        coarse = F.adaptive_avg_pool2d(self.coarse(feat), (3, 6))
        visual = torch.cat([xy.reshape(b,-1), local.reshape(b,-1), coarse.reshape(b,-1)], dim=1)
        return self.fuse(torch.cat([visual, context], dim=1))

    def forward(self, current, goal, tokens, state):
        b = len(state)
        fused = self.encode(current, goal, tokens, state)
        return torch.cat([.05 * self.joints(fused).float().tanh().reshape(b,6,6),
                          self.gripper(fused).float().sigmoid().reshape(b,6,1)], dim=-1)

    @torch.inference_mode()
    def act(self, images, instruction, state):
        images, state = np.asarray(images), np.asarray(state, dtype=np.float32)
        if images.shape != (6,54,96,3) or images.dtype != np.uint8:
            raise ValueError("Expected current/goal wrist, left, right 54x96 RGB arrays")
        if state.shape != (7,) or not np.isfinite(state).all():
            raise ValueError("Expected six finite joint positions and measured opening")
        device = self.grid.device
        tensor = torch.from_numpy(images.copy()).to(device).unsqueeze(0)
        token = torch.tensor([tokenize(instruction)], device=device)
        q = torch.tensor(state[None], device=device)
        return self(tensor[:, :3], tensor[:, 3:], token, q)[0].cpu().numpy()


def load_policy(path, device="cpu"):
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if state["format"] != "pure-spatial-v1":
        raise ValueError("Unexpected format")
    model = SpatialPolicy()
    model.load_state_dict(state["model"])
    return model.to(device).eval()
