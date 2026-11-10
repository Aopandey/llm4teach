"""The paper's four MiniGrid tasks, rebuilt to match the authors' released specs (env/*.py).

All tasks: one walled room anchored at the top-left of the grid, a locked exit door, a 3x3
agent view, a 150-step limit, mission "open the door". Success = a `toggle` that opens a door,
rewarded 1 - 0.9 * steps / max_steps (MiniGrid's standard success reward).
"""

from __future__ import annotations

from minigrid.core.constants import COLOR_NAMES
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Door, Key, Lava

from .history import HistoryEnv

EAST, SOUTH, WEST, NORTH = 0, 1, 2, 3
COLORS = sorted(COLOR_NAMES)


def _mission() -> str:
    return "open the door"


class _DoorKeyBase(HistoryEnv):
    """Shared room drawing, door placement and success check."""

    def __init__(self, min_room=5, max_room=10, agent_view_size=3, max_steps=150, **kwargs):
        self.min_room = min_room
        self.max_room = max_room
        self.doors: list[Door] = []
        super().__init__(
            mission_space=MissionSpace(mission_func=_mission),
            width=max_room,
            height=max_room,
            max_steps=max_steps,
            agent_view_size=agent_view_size,
            **kwargs,
        )

    def _draw_room(self) -> tuple[int, int]:
        sx = int(self._rand_int(self.min_room, self.max_room + 1))
        sy = int(self._rand_int(self.min_room, self.max_room + 1))
        self.grid = Grid(self.width, self.height)
        self.grid.wall_rect(0, 0, sx, sy)
        self.room_size = (sx, sy)
        return sx, sy

    def _wall_cell(self, sx: int, sy: int, wall: int) -> tuple[tuple[int, int], tuple[int, int]]:
        """A random non-corner cell on `wall`, and the interior cell in front of it."""
        if wall == EAST:
            j = self._rand_int(1, sy - 1)
            return (sx - 1, j), (sx - 2, j)
        if wall == SOUTH:
            i = self._rand_int(1, sx - 1)
            return (i, sy - 1), (i, sy - 2)
        if wall == WEST:
            j = self._rand_int(1, sy - 1)
            return (0, j), (1, j)
        i = self._rand_int(1, sx - 1)  # NORTH
        return (i, 0), (i, 1)

    def _add_door(self, pos: tuple[int, int], color: str) -> None:
        door = Door(color, is_locked=True)
        self.grid.set(*pos, door)
        self.doors.append(door)

    def _gen_grid(self, width, height):
        self.doors = []
        self._build()
        self.mission = _mission()

    def _build(self) -> None:
        raise NotImplementedError

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if action == self.actions.toggle and any(d.is_open for d in self.doors):
            reward = self._reward()
            terminated = True
        info["success"] = bool(terminated and reward > 0)
        return obs, reward, terminated, truncated, info


class SimpleDoorKeyEnv(_DoorKeyBase):
    """Find the key, pick it up, open the (same-colored) locked door."""

    def _build(self):
        sx, sy = self._draw_room()
        door_pos, _ = self._wall_cell(sx, sy, self._rand_int(0, 4))
        color = self._rand_elem(COLORS)
        self._add_door(door_pos, color)
        self.place_agent((0, 0), (sx, sy), rand_dir=True)
        self.place_obj(Key(color), (0, 0), (sx, sy))


class ColoredDoorKeyEnv(_DoorKeyBase):
    """The door is always blue; one blue key and (num_keys - 1) red distractor keys."""

    def __init__(self, min_keys=2, max_keys=2, **kwargs):
        self.min_keys = min_keys
        self.max_keys = max_keys
        super().__init__(**kwargs)

    def _build(self):
        sx, sy = self._draw_room()
        door_pos, front = self._wall_cell(sx, sy, self._rand_int(0, 4))
        self._add_door(door_pos, "blue")
        self.place_agent((0, 0), (sx, sy), rand_dir=True)
        not_in_front = lambda env, pos: tuple(pos) == front  # noqa: E731
        self.place_obj(Key("blue"), (0, 0), (sx, sy), reject_fn=not_in_front)
        for _ in range(self._rand_int(self.min_keys, self.max_keys + 1) - 1):
            self.place_obj(Key("red"), (0, 0), (sx, sy), reject_fn=not_in_front)


class LavaDoorKeyEnv(_DoorKeyBase):
    """SimpleDoorKey plus one lava tile (never in front of the door). Lava ends the episode."""

    def _build(self):
        sx, sy = self._draw_room()
        door_pos, front = self._wall_cell(sx, sy, self._rand_int(0, 4))
        color = self._rand_elem(COLORS)
        self._add_door(door_pos, color)
        self.place_agent((0, 0), (sx, sy), rand_dir=True)
        self.place_obj(Key(color), (0, 0), (sx, sy))
        not_in_front = lambda env, pos: tuple(pos) == front  # noqa: E731
        self.place_obj(Lava(), (0, 0), (sx, sy), reject_fn=not_in_front)


class DivergedDoorKeyEnv(_DoorKeyBase):
    """Two same-colored locked doors on opposite walls; the key is in the room's central 2x2.

    Opening either door succeeds (the authors' ``twodoor.py``).

    Default size: a 10x10 room with a 60-step limit. The authors' repo registers a 20x20 room
    with 150 steps, but the paper's Table 3 implies a ~60-step limit for this task (every method's
    return/length/success triple fits T = 60), and a 10x10 room reproduces their best numbers.
    Pass ``min_room=20, max_room=20, max_steps=150`` for the repo configuration.
    """

    def __init__(self, min_room=10, max_room=10, max_steps=60, **kwargs):
        super().__init__(min_room=min_room, max_room=max_room, max_steps=max_steps, **kwargs)

    def _build(self):
        sx, sy = self._draw_room()
        walls = (EAST, WEST) if self._rand_int(0, 2) == 0 else (SOUTH, NORTH)
        color = self._rand_elem(COLORS)
        for wall in walls:
            door_pos, _ = self._wall_cell(sx, sy, wall)
            self._add_door(door_pos, color)
        self.place_obj(Key(color), (sx // 2 - 1, sy // 2 - 1), (2, 2))
        self.place_agent((0, 0), (sx, sy), rand_dir=True)
