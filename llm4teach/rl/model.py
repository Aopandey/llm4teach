"""Student actor-critic, same architecture as the authors' MLPBase (algos/model.py).

Three 3x3 conv layers (16, 32, 64 channels, padding 1) over the (W, H, 4) memory map, then
separate 64-unit actor and critic heads. ~850K parameters on a 10x10 map (the paper's "24K"
counts only the conv layers).
"""

import torch
from torch import nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    def __init__(self, obs_shape: tuple[int, int, int], n_actions: int):
        super().__init__()
        w, h, c = obs_shape
        self.conv = nn.Sequential(
            nn.Conv2d(c, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        emb = 64 * w * h
        self.actor = nn.Sequential(nn.Linear(emb, 64), nn.ReLU(), nn.Linear(64, n_actions))
        self.critic = nn.Sequential(nn.Linear(emb, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, obs: torch.Tensor) -> tuple[Categorical, torch.Tensor]:
        """obs: (N, W, H, C) uint8 or float. Returns (action distribution, value of shape (N,))."""
        x = self.conv(obs.float().permute(0, 3, 1, 2))
        return Categorical(logits=self.actor(x)), self.critic(x).squeeze(-1)
