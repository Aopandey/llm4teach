"""The five options {explore, go to, pickup, drop, open} and plan execution.

Each option is *stateless*: given the current observation it returns
    (primitive action or None, terminated)
so the teacher can be evaluated at any state, which Eq. (1) of the paper needs:
    pi_T(a|s) = sum_k Pr_LLM(k | c(s)) * pi_k(a|s).
Every option is deterministic, so pi_k(.|s) is a one-hot (Dirac) distribution.

Behaviour follows the authors' released code (see PLAN.md section 8b):
  * pickup / drop / open are single primitive actions (no automatic dropping or turning);
  * go-to and explore treat lava as walkable unless ``lava_passable=False``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..obs import DIR_VECS, UNSEEN, ObsView
from .astar import astar, facing_poses, manhattan_to

PICKUP, DROP, TOGGLE, DONE = 3, 4, 5, 6  # MiniGrid primitive actions (6 = "done", a no-op here)


@dataclass(frozen=True)
class GoTo:
    """Walk to the cell next to `target` and face it (A* over remembered, passable cells)."""

    target: tuple[int, int]
    lava_passable: bool = True

    def __call__(self, view: ObsView) -> tuple[int | None, bool]:
        passable = view.passable_mask(self.lava_passable)
        goals = facing_poses(self.target, passable)
        start = (*view.agent_pos, view.agent_dir)
        if start in goals:
            return None, True  # arrived
        path = astar(start, goals, passable, manhattan_to(goals) if goals else None)
        if path is None:
            return None, False  # unreachable with what the agent knows: stuck, not finished
        return path[0], False


def _reachable_unseen(view: ObsView, passable: np.ndarray) -> np.ndarray:
    """Unseen cells that could still be inside the explorable area.

    Start from frontier cells (unseen cells next to a remembered walkable cell) and flood-fill
    through unseen cells. Cells sealed off by remembered walls (e.g. outside the room) drop out.
    """
    unseen = view.types == UNSEEN
    walkable_seen = passable & ~unseen
    w, h = unseen.shape
    reach = np.zeros_like(unseen)
    stack = []
    for x, y in np.argwhere(unseen):
        for dx, dy in DIR_VECS:
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and walkable_seen[nx, ny]:
                reach[x, y] = True
                stack.append((int(x), int(y)))
                break
    while stack:
        x, y = stack.pop()
        for dx, dy in DIR_VECS:
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and unseen[nx, ny] and not reach[nx, ny]:
                reach[nx, ny] = True
                stack.append((nx, ny))
    return reach


@dataclass(frozen=True)
class Explore:
    """Walk to the nearest frontier: a pose facing an unseen cell that may still be in the room.

    Breadth-first search over poses (A* with h = 0) finds the closest such pose; re-planned every
    step. Terminates when no unseen cell is reachable. (The paper describes a row-by-row scan;
    the authors' code uses a greedy forward/turn rule. A re-implementation of that rule spiralled
    along the walls and did worse, so we use frontier exploration; see PLAN.md section 9.)
    """

    lava_passable: bool = True

    def __call__(self, view: ObsView) -> tuple[int | None, bool]:
        passable = view.passable_mask(self.lava_passable)
        goals = set()
        for x, y in np.argwhere(_reachable_unseen(view, passable)):
            goals |= facing_poses((int(x), int(y)), passable)
        path = astar((*view.agent_pos, view.agent_dir), goals, passable)
        if not path:
            return None, True  # nothing (reachable) left to explore
        return path[0], False


@dataclass(frozen=True)
class Primitive:
    """pickup / drop / open: one primitive action, then the option terminates."""

    action: int

    def __call__(self, view: ObsView) -> tuple[int | None, bool]:
        return self.action, True


Pickup = Primitive(PICKUP)
Drop = Primitive(DROP)
Open = Primitive(TOGGLE)


def execute_plan(plan: list, view: ObsView) -> int:
    """First primitive action of a plan (a list of options), re-evaluated from scratch each step.

    Options that have already terminated are skipped; an option that is stuck (no action,
    not terminated) stops the plan. With nothing to do, return DONE (a no-op). This is the
    same composition rule as the authors' TeacherPolicy.get_action.
    """
    for option in plan:
        action, terminated = option(view)
        if action is not None:
            return action
        if not terminated:
            break
    return DONE


__all__ = ["GoTo", "Explore", "Primitive", "Pickup", "Drop", "Open", "execute_plan",
           "PICKUP", "DROP", "TOGGLE", "DONE"]
