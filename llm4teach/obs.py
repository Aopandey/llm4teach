"""Read-only helper over a historical observation (W, H, 4). Used by the parser and the options.

Everything here works from the observation alone, never from the true environment state, so
the teacher only "knows" what the agent has seen, exactly like in the paper.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from minigrid.core.constants import IDX_TO_COLOR, IDX_TO_OBJECT, OBJECT_TO_IDX, STATE_TO_IDX

from .envs.history import NO_AGENT

UNSEEN = OBJECT_TO_IDX["unseen"]
EMPTY = OBJECT_TO_IDX["empty"]
WALL = OBJECT_TO_IDX["wall"]
DOOR = OBJECT_TO_IDX["door"]
KEY = OBJECT_TO_IDX["key"]
GOAL = OBJECT_TO_IDX["goal"]
LAVA = OBJECT_TO_IDX["lava"]
DOOR_OPEN = STATE_TO_IDX["open"]
DOOR_CLOSED = STATE_TO_IDX["closed"]  # unlocked: one toggle opens it (KeyCorridor); DoorKey doors are all locked
DOOR_LOCKED = STATE_TO_IDX["locked"]

# Direction index -> (dx, dy): 0=E, 1=S, 2=W, 3=N (MiniGrid convention)
DIR_VECS = ((1, 0), (0, 1), (-1, 0), (0, -1))


@dataclass(frozen=True)
class SeenObject:
    type: str
    color: str
    pos: tuple[int, int]
    state: int = 0


class ObsView:
    def __init__(self, image: np.ndarray):
        self.image = image
        self.types = image[:, :, 0]
        self.colors = image[:, :, 1]
        self.states = image[:, :, 2]
        self.width, self.height = self.types.shape
        ax, ay = np.argwhere(image[:, :, 3] != NO_AGENT)[0]
        self.agent_pos = (int(ax), int(ay))
        self.agent_dir = int(image[ax, ay, 3])
        held = int(self.types[ax, ay])
        self.carrying = (
            None
            if held == EMPTY
            else SeenObject(IDX_TO_OBJECT[held], IDX_TO_COLOR[int(self.colors[ax, ay])], self.agent_pos)
        )

    def objects(self, type_name: str) -> list[SeenObject]:
        """All remembered objects of a type, excluding the one being carried.

        Order is np.argwhere order (by x, then y), the same order the authors' parser uses.
        """
        out = []
        for x, y in np.argwhere(self.types == OBJECT_TO_IDX[type_name]):
            pos = (int(x), int(y))
            if pos != self.agent_pos:
                out.append(SeenObject(type_name, IDX_TO_COLOR[int(self.colors[x, y])], pos, int(self.states[x, y])))
        return out

    def passable_mask(self, lava_passable: bool) -> np.ndarray:
        """Cells the agent may step onto, using remembered information only."""
        t = self.types
        # closed-but-unlocked doors count as walkable: the options open them on the way (see options._first_action)
        mask = (t == EMPTY) | (t == GOAL) | ((t == DOOR) & (self.states != DOOR_LOCKED))
        if lava_passable:
            mask |= t == LAVA
        mask[self.agent_pos] = True
        return mask

    def front_pos(self) -> tuple[int, int]:
        dx, dy = DIR_VECS[self.agent_dir]
        return self.agent_pos[0] + dx, self.agent_pos[1] + dy
