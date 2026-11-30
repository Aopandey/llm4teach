"""Task registry. Use ``make_env("ColoredDoorKey")`` or ``gym.make("LLM4Teach/ColoredDoorKey-v0")``."""

import gymnasium as gym

from .doorkey import ColoredDoorKeyEnv, DivergedDoorKeyEnv, LavaDoorKeyEnv, SimpleDoorKeyEnv
from .history import NO_AGENT, HistoryEnv
from .keycorridor import KeyCorridorEnv

TASKS = {
    "SimpleDoorKey": SimpleDoorKeyEnv,
    "ColoredDoorKey": ColoredDoorKeyEnv,
    "LavaDoorKey": LavaDoorKeyEnv,
    "DivergedDoorKey": DivergedDoorKeyEnv,
    "KeyCorridor": KeyCorridorEnv,  # generalization test
}


def make_env(task: str, **kwargs) -> HistoryEnv:
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; choose from {sorted(TASKS)}")
    return TASKS[task](**kwargs)


for _name, _cls in TASKS.items():
    _id = f"LLM4Teach/{_name}-v0"
    if _id not in gym.registry:
        gym.register(id=_id, entry_point=f"{_cls.__module__}:{_cls.__name__}")

__all__ = ["TASKS", "make_env", "HistoryEnv", "NO_AGENT"]
