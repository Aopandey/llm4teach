"""c(s): the templated text description of a state that is sent to the LLM teacher.

Format (matches the authors' mediator.py):
    "Agent sees <key>, <door>, holds <nothing>."
Keys are listed first, then doors. Everything the agent has *ever* seen is listed, because the
observation is the agent's memory map.

Per-task naming, as in the authors' code:
  * SimpleDoorKey / LavaDoorKey: no colors ("key", "door").
  * ColoredDoorKey: with colors ("blue key", "red key", "blue door").
  * DivergedDoorKey: no colors; doors are numbered ("door1", "door2").
Lava is NOT mentioned by default, again matching the authors (their LavaDoorKey reuses the
SimpleDoorKey description). ``mention_lava=True`` is available for our own experiments.
"""

from __future__ import annotations

from ..obs import ObsView


def describe(view: ObsView, task: str, mention_lava: bool = False) -> tuple[str, dict[str, tuple[int, int]]]:
    """Return (description text, {object name used in the text: grid position})."""
    use_color = task == "ColoredDoorKey"
    names: list[str] = []
    coords: dict[str, tuple[int, int]] = {}

    def add(name: str, pos: tuple[int, int]) -> None:
        names.append(name)
        coords[name] = pos

    for key in view.objects("key"):
        add(f"{key.color} key" if use_color else "key", key.pos)
    for i, door in enumerate(view.objects("door"), start=1):
        if task == "DivergedDoorKey":
            add(f"door{i}", door.pos)
        else:
            add(f"{door.color} door" if use_color else "door", door.pos)
    if mention_lava:
        for lava in view.objects("lava"):
            add("lava", lava.pos)

    seen = ", ".join(f"<{n}>" for n in names) if names else "<nothing>"
    if view.carrying is None:
        held = "nothing"
    elif use_color:
        held = f"{view.carrying.color} {view.carrying.type}"
    else:
        held = view.carrying.type
    return f"Agent sees {seen}, holds <{held}>.", coords
