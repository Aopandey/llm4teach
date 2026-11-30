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

from itertools import permutations

from ..obs import DOOR_LOCKED, ObsView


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
    for ball in view.objects("ball"):  # only KeyCorridor has a ball
        add("ball", ball.pos)
    for i, door in enumerate(view.objects("door"), start=1):
        if task == "KeyCorridor":
            # ordinary closed doors are handled by the options; only the locked door matters to the plan
            if door.state == DOOR_LOCKED:
                add("locked door", door.pos)
        elif task == "DivergedDoorKey":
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


def all_descriptions(task: str) -> list[tuple[str, list[str], str | None]]:
    """Every c(s) that `describe` can produce for a task: (text, object names, held name or None).

    The set is tiny (6 / 18 / 6 / 9 / 12 per task), which is why the LLM teacher is a lookup table.
    Must stay in sync with `describe` (checked in tests/test_teacher.py).
    """
    ball_sets = [[]]
    if task == "KeyCorridor":  # holding the ball ends the episode, so it is never "held" in a description
        keys, door_sets, held_options, ball_sets = ["key"], [[], ["locked door"]], ["key"], [[], ["ball"]]
    elif task == "ColoredDoorKey":
        keys, door_sets, held_options = ["red key", "blue key"], [[], ["blue door"]], ["red key", "blue key"]
    elif task == "DivergedDoorKey":
        keys, door_sets, held_options = ["key"], [[], ["door1"], ["door1", "door2"]], ["key"]
    else:
        keys, door_sets, held_options = ["key"], [[], ["door"]], ["key"]
    out = []
    for held in [None, *held_options]:
        free = [k for k in keys if k != held]
        for n in range(len(free) + 1):
            for seen_keys in permutations(free, n):  # keys appear in map order, so any order is possible
                for balls in ball_sets:
                    for doors in door_sets:
                        names = [*seen_keys, *balls, *doors]
                        seen = ", ".join(f"<{x}>" for x in names) if names else "<nothing>"
                        out.append((f"Agent sees {seen}, holds <{held or 'nothing'}>.", names, held))
    return out
