"""A* search over agent poses (x, y, direction) with MiniGrid's motion model.

A pose's successors are: turn left (action 0), turn right (action 1), and move forward
(action 2) if the cell ahead is passable. Every action costs 1, so path cost = number of steps.

This planner powers the "go to <object>" and "explore" options. (The authors' code uses
uniform-cost search, i.e. A* with h = 0; we add an admissible Manhattan heuristic.)
"""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Callable, Iterable

import numpy as np

from ..obs import DIR_VECS

TURN_LEFT, TURN_RIGHT, FORWARD = 0, 1, 2
Pose = tuple[int, int, int]


def _successors(pose: Pose, passable: np.ndarray) -> Iterable[tuple[int, Pose]]:
    x, y, d = pose
    yield TURN_LEFT, (x, y, (d - 1) % 4)
    yield TURN_RIGHT, (x, y, (d + 1) % 4)
    dx, dy = DIR_VECS[d]
    nx, ny = x + dx, y + dy
    if 0 <= nx < passable.shape[0] and 0 <= ny < passable.shape[1] and passable[nx, ny]:
        yield FORWARD, (nx, ny, d)


def astar(
    start: Pose,
    goals: set[Pose],
    passable: np.ndarray,
    heuristic: Callable[[Pose], float] | None = None,
) -> list[int] | None:
    """Shortest action sequence from `start` to any pose in `goals`, or None if unreachable.

    `heuristic` must never overestimate the remaining cost (admissible); None means h = 0,
    which makes this Dijkstra / breadth-first search.
    """
    if not goals:
        return None
    h = heuristic or (lambda pose: 0)
    tie = itertools.count()
    frontier = [(h(start), next(tie), start)]
    best_g = {start: 0}
    parent: dict[Pose, tuple[Pose, int]] = {}
    while frontier:
        _, _, pose = heapq.heappop(frontier)
        if pose in goals:
            actions = []
            while pose != start:
                pose, action = parent[pose]
                actions.append(action)
            return actions[::-1]
        g = best_g[pose]
        for action, nxt in _successors(pose, passable):
            if g + 1 < best_g.get(nxt, float("inf")):
                best_g[nxt] = g + 1
                parent[nxt] = (pose, action)
                heapq.heappush(frontier, (g + 1 + h(nxt), next(tie), nxt))
    return None


def facing_poses(cell: tuple[int, int], passable: np.ndarray) -> set[Pose]:
    """Poses standing next to `cell` and facing it (from a passable neighbour)."""
    poses = set()
    for d, (dx, dy) in enumerate(DIR_VECS):
        sx, sy = cell[0] - dx, cell[1] - dy
        if 0 <= sx < passable.shape[0] and 0 <= sy < passable.shape[1] and passable[sx, sy]:
            poses.add((sx, sy, d))
    return poses


def manhattan_to(goals: set[Pose]) -> Callable[[Pose], float]:
    cells = {(gx, gy) for gx, gy, _ in goals}
    return lambda pose: min(abs(pose[0] - gx) + abs(pose[1] - gy) for gx, gy in cells)
