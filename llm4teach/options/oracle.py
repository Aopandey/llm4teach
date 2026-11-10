"""A scripted "perfect planner" over the options: the best an LLM teacher could do.

Not part of the paper's method. It checks that the environments + options can solve every
task, and gives an upper bound to compare the LLM teachers against.
"""

from __future__ import annotations

from ..obs import ObsView
from .options import Explore, GoTo, Open, Pickup


def _nearest(view: ObsView, objects):
    ax, ay = view.agent_pos
    return min(objects, key=lambda o: abs(o.pos[0] - ax) + abs(o.pos[1] - ay))


def oracle_plan(view: ObsView, task: str, lava_passable: bool = False) -> list:
    doors = view.objects("door")
    if view.carrying is not None and view.carrying.type == "key":
        usable = [d for d in doors if d.color == view.carrying.color]
        if usable:
            return [GoTo(_nearest(view, usable).pos, lava_passable), Open]
        return [Explore(lava_passable)]

    keys = view.objects("key")
    if task == "ColoredDoorKey":  # only a key that matches a door we have seen is useful
        door_colors = {d.color for d in doors}
        keys = [k for k in keys if k.color in door_colors]
    if keys:
        return [GoTo(_nearest(view, keys).pos, lava_passable), Pickup]
    return [Explore(lava_passable)]
