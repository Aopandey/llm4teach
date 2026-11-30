"""Generalization task: MiniGrid's standard KeyCorridor (not used by the paper's authors).

Rooms hang off a central corridor and are joined by closed (unlocked) doors. The goal ball is in a
room behind a locked door; its key is in a room on the other side. Mission: "pick up the <color> ball".
We keep MiniGrid's layout and step limit (30 * room_size^2 = 270 for S3R3) and give the agent the
same memory-map observation and 3x3 view as the paper's tasks, so only the task changes.
"""

from minigrid.envs import KeyCorridorEnv as _MiniGridKeyCorridor

from .history import HistoryEnv


class KeyCorridorEnv(HistoryEnv, _MiniGridKeyCorridor):
    """KeyCorridorS3R3 with HistoryEnv's memory observation (methods from HistoryEnv, layout from MiniGrid)."""

    def __init__(self, room_size=3, num_rows=3, agent_view_size=3, **kwargs):
        _MiniGridKeyCorridor.__init__(self, room_size=room_size, num_rows=num_rows,
                                      agent_view_size=agent_view_size, **kwargs)
        self._init_memory()

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info["success"] = bool(terminated and reward > 0)  # picked up the ball
        return obs, reward, terminated, truncated, info
