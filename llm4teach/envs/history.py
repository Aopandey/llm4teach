"""Base environment with *historical* observations: the agent's memory map of the grid.

The paper's tasks give the agent a tiny 3x3 field of view, but the policy observes everything
it has seen so far. This class keeps a persistent ``seen`` mask and builds that observation.
"""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from minigrid.core.constants import OBJECT_TO_IDX
from minigrid.minigrid_env import MiniGridEnv

NO_AGENT = 4  # value of the direction channel at every cell the agent is not on
EMPTY = OBJECT_TO_IDX["empty"]


class HistoryEnv(MiniGridEnv):
    """MiniGrid env whose observation is the whole grid *as the agent remembers it*.

    After every reset/step, the cells inside the agent's occlusion-aware field of view
    (MiniGrid's own ``gen_obs_grid`` visibility) are added to a persistent ``seen`` mask.

    Observation ``image`` is a (W, H, 4) uint8 array:
      * channels 0-2: MiniGrid (type, color, state) codes of remembered cells. Never-seen
        cells are (0, 0, 0) = "unseen". The agent's own cell shows what it is carrying
        (or "empty"), so the policy can tell whether it holds a key.
      * channel 3: the agent's direction (0=E, 1=S, 2=W, 3=N) at its cell, 4 elsewhere.

    This is the same observation layout as the authors' ``env/historicalobs.py``; the
    visibility computation is MiniGrid's standard one rather than their custom propagation.
    """

    def __init__(self, mission_space, width, height, max_steps, agent_view_size=3, **kwargs):
        super().__init__(
            mission_space=mission_space,
            width=width,
            height=height,
            max_steps=max_steps,
            agent_view_size=agent_view_size,
            see_through_walls=False,
            **kwargs,
        )
        self._init_memory()

    def _init_memory(self) -> None:
        """Memory mask + (W, H, 4) observation space. Also called by envs that reuse this class's methods."""
        self.seen = np.zeros((self.width, self.height), dtype=bool)
        self.observation_space = spaces.Dict(
            {
                "image": spaces.Box(0, 255, (self.width, self.height, 4), dtype=np.uint8),
                "direction": self.observation_space["direction"],
                "mission": self.observation_space["mission"],
            }
        )

    def reset(self, *, seed=None, options=None):
        # Clear memory *before* MiniGridEnv.reset, which calls gen_obs() on the new grid.
        self.seen = np.zeros((self.width, self.height), dtype=bool)
        return super().reset(seed=seed, options=options)

    def _update_seen(self) -> None:
        """Mark every cell currently visible to the agent as seen (world coordinates)."""
        _, vis_mask = self.gen_obs_grid()  # egocentric view, occlusion-aware
        sz = self.agent_view_size
        hs = sz // 2
        ax, ay = self.agent_pos
        dx, dy = self.dir_vec
        rx, ry = self.right_vec
        # The agent sits at view cell (hs, sz-1), looking "up" the view.
        # Inverse of MiniGridEnv.get_view_coords: world = agent + (vx-hs)*right + (sz-1-vy)*forward
        for vx in range(sz):
            for vy in range(sz):
                if vis_mask[vx, vy]:
                    x = ax + (vx - hs) * rx + (sz - 1 - vy) * dx
                    y = ay + (vx - hs) * ry + (sz - 1 - vy) * dy
                    if 0 <= x < self.width and 0 <= y < self.height:
                        self.seen[x, y] = True
        self.seen[ax, ay] = True

    def gen_obs(self):
        self._update_seen()
        image = np.empty((self.width, self.height, 4), dtype=np.uint8)
        image[:, :, :3] = self.grid.encode(self.seen)
        ax, ay = self.agent_pos
        image[ax, ay, :3] = self.carrying.encode() if self.carrying else (EMPTY, 0, 0)
        image[:, :, 3] = NO_AGENT
        image[ax, ay, 3] = self.agent_dir
        return {"image": image, "direction": self.agent_dir, "mission": self.mission}

    def render_memory(self, tile_size: int = 32) -> np.ndarray:
        """RGB frame of the true grid with never-seen cells greyed out (for figures)."""
        frame = self.get_frame(highlight=False, tile_size=tile_size).astype(np.float32)
        grey = np.array([200.0, 200.0, 200.0])
        for x in range(self.width):
            for y in range(self.height):
                if not self.seen[x, y]:
                    tile = frame[y * tile_size:(y + 1) * tile_size, x * tile_size:(x + 1) * tile_size]
                    tile[:] = 0.25 * tile + 0.75 * grey
        return frame.astype(np.uint8)
