"""Turn the LLM's text answer into a plan of options.

The LLM answers in free text ending with e.g.  "Action: {go to <blue key>, pick up <blue key>}".
We take the last "Action: {...}", split it on commas, and map each step to an option:

    explore            -> Explore
    go to <object>     -> GoTo(position of that object)
    pick up <object>   -> Pickup          (primitive, as in the authors' code)
    drop <object>      -> Drop            (primitive)
    open <object>      -> Open            (primitive toggle)

A step we cannot ground (unknown verb, or an object the agent has not seen) becomes the
no-op action, like the authors' parser. That is how LLM mistakes reach the environment.
"""

from __future__ import annotations

import re

from ..options import DONE, Drop, Explore, GoTo, Open, Pickup, Primitive

# Tolerates markdown bold ("**Action**: {...}"), which Qwen3 often adds; the reasoning is unaffected.
_ACTION = re.compile(r"action[s]?[\s*_]*:[\s*_]*\{([^{}]*)\}", re.IGNORECASE)
_ANGLE = re.compile(r"<([^<>]*)>")
NOOP = Primitive(DONE)


def extract_plan(response: str) -> str | None:
    """The normalised content of the last "Action: {...}" in a response, or None."""
    matches = _ACTION.findall(response)
    if not matches:
        return None
    steps = [" ".join(step.lower().split()) for step in matches[-1].split(",")]
    plan = ", ".join(step for step in steps if step)
    return plan or None


def _resolve(obj: str, coords: dict[str, tuple[int, int]]) -> tuple[int, int] | None:
    """Match an object name from the LLM to a seen object: exact, else a unique partial match."""
    obj = obj.strip().lower()
    if obj in coords:
        return coords[obj]
    hits = [name for name in coords if name in obj or obj in name]
    return coords[hits[0]] if len(hits) == 1 else None


def _object(step: str, verb: str) -> str:
    angle = _ANGLE.search(step)
    return angle.group(1) if angle else step.split(verb, 1)[1]


def plan_to_options(plan: str, coords: dict[str, tuple[int, int]], lava_passable: bool = True, drop=Drop) -> list:
    options = []
    for step in plan.split(","):
        step = step.strip()
        if "explore" in step:
            options.append(Explore(lava_passable))
        elif "go to" in step:
            target = _resolve(_object(step, "go to"), coords)
            options.append(GoTo(target, lava_passable) if target else NOOP)
        elif "pick up" in step:
            options.append(Pickup if _resolve(_object(step, "pick up"), coords) else NOOP)
        elif "drop" in step:
            options.append(drop)  # the held object is not "seen" on the map, so no lookup
        elif "open" in step:
            options.append(Open if _resolve(_object(step, "open"), coords) else NOOP)
        else:
            options.append(NOOP)
    return options
