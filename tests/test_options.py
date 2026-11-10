import numpy as np
import pytest
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX

from llm4teach.envs import TASKS, make_env
from llm4teach.envs.history import NO_AGENT
from llm4teach.obs import ObsView
from llm4teach.options import DONE, Explore, GoTo, Open, Pickup, execute_plan, oracle_plan
from llm4teach.options.astar import FORWARD, TURN_LEFT, TURN_RIGHT, astar, facing_poses
from llm4teach.text import describe

E, W, K, D, L = (OBJECT_TO_IDX[n] for n in ("empty", "wall", "key", "door", "lava"))


def make_view(rows: list[str], agent=(1, 1), direction=0, carrying=None) -> ObsView:
    """Build an observation from ASCII rows: '#' wall, '.' empty, 'k' key, 'd' locked door,
    'l' lava, '?' unseen. rows[y][x]."""
    codes = {"#": (W, 5, 0), ".": (E, 0, 0), "k": (K, COLOR_TO_IDX["red"], 0),
             "d": (D, COLOR_TO_IDX["red"], 2), "l": (L, 0, 0), "?": (0, 0, 0)}
    h, w = len(rows), len(rows[0])
    img = np.zeros((w, h, 4), dtype=np.uint8)
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            img[x, y, :3] = codes[ch]
    img[agent[0], agent[1], :3] = carrying or (E, 0, 0)
    img[:, :, 3] = NO_AGENT
    img[agent[0], agent[1], 3] = direction
    return ObsView(img)


def test_astar_straight_line_and_turns():
    view = make_view(["#####", "#...#", "#####"], agent=(1, 1), direction=0)
    passable = view.passable_mask(lava_passable=False)
    assert astar((1, 1, 0), {(3, 1, 0)}, passable) == [FORWARD, FORWARD]
    assert astar((1, 1, 0), {(1, 1, 2)}, passable) in ([TURN_LEFT, TURN_LEFT], [TURN_RIGHT, TURN_RIGHT])
    assert astar((1, 1, 0), {(9, 9, 0)}, passable) is None


def test_goto_detours_around_lava_only_when_told_to():
    rows = ["#######",
            "#.l..k#",
            "#.....#",
            "#######"]
    target = (5, 1)
    avoid = make_view(rows, agent=(1, 1), direction=0)
    # Walkable lava (authors' skills): straight east into the lava.
    assert GoTo(target, lava_passable=True)(avoid) == (FORWARD, False)
    # Lava-aware: must not step east onto the lava at (2, 1).
    action, _ = GoTo(target, lava_passable=False)(avoid)
    assert action in (TURN_LEFT, TURN_RIGHT)


def test_goto_terminates_when_facing_target():
    view = make_view(["#####", "#.k.#", "#####"], agent=(1, 1), direction=0)
    assert GoTo((2, 1))(view) == (None, True)
    assert execute_plan([GoTo((2, 1)), Pickup], view) == Pickup.action


def test_plan_stops_at_stuck_option():
    view = make_view(["#####", "#.#k#", "#####"], agent=(1, 1), direction=0)
    # Key is walled off: GoTo is stuck (not terminated), so we must not skip ahead to Pickup.
    assert execute_plan([GoTo((3, 1)), Pickup], view) == DONE


def test_explore_finishes_when_room_fully_seen():
    view = make_view(["#####", "#...#", "#####"], agent=(1, 1), direction=0)
    assert Explore()(view) == (None, True)
    unseen = make_view(["#####", "#..?#", "#####"], agent=(1, 1), direction=0)
    assert Explore()(unseen) == (FORWARD, False)


def test_facing_poses_only_from_walkable_neighbours():
    view = make_view(["#####", "#.k.#", "#####"], agent=(1, 1), direction=0)
    poses = facing_poses((2, 1), view.passable_mask(False))
    assert poses == {(1, 1, 0), (3, 1, 2)}


@pytest.mark.parametrize("task", TASKS)
def test_oracle_solves_every_task(task):
    successes = 0
    for seed in range(100):
        env = make_env(task)
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            view = ObsView(obs["image"])
            obs, _, term, trunc, info = env.step(execute_plan(oracle_plan(view, task), view))
            done = term or trunc
        successes += info["success"]
    assert successes >= 98, f"{task}: oracle solved only {successes}/100"


def test_describe_matches_authors_format():
    view = make_view(["#####", "#.kd#", "#####"], agent=(1, 1), direction=0)
    text, coords = describe(view, "SimpleDoorKey")
    assert text == "Agent sees <key>, <door>, holds <nothing>."
    assert coords == {"key": (2, 1), "door": (3, 1)}
    text, _ = describe(view, "ColoredDoorKey")
    assert text == "Agent sees <red key>, <red door>, holds <nothing>."
    held = make_view(["#####", "#..d#", "#####"], agent=(1, 1), carrying=(K, COLOR_TO_IDX["blue"], 0))
    assert describe(held, "ColoredDoorKey")[0] == "Agent sees <red door>, holds <blue key>."
    assert describe(held, "SimpleDoorKey")[0] == "Agent sees <door>, holds <key>."
    nothing = make_view(["#####", "#...#", "#####"])
    assert describe(nothing, "DivergedDoorKey")[0] == "Agent sees <nothing>, holds <nothing>."
    lava = make_view(["#####", "#.l.#", "#####"])
    assert describe(lava, "LavaDoorKey")[0] == "Agent sees <nothing>, holds <nothing>."  # authors never mention lava
    assert describe(lava, "LavaDoorKey", mention_lava=True)[0] == "Agent sees <lava>, holds <nothing>."


def test_diverged_doors_are_numbered():
    env = make_env("DivergedDoorKey")
    for seed in range(30):
        obs, _ = env.reset(seed=seed)
        # walk with the oracle until both doors are seen
        for _ in range(60):
            view = ObsView(obs["image"])
            if len(view.objects("door")) == 2:
                text, coords = describe(view, "DivergedDoorKey")
                assert "<door1>" in text and "<door2>" in text and set(coords) >= {"door1", "door2"}
                return
            obs, _, term, trunc, _ = env.step(execute_plan([Explore()], view))
            if term or trunc:
                break
    pytest.skip("no seed revealed both doors")


def test_open_is_toggle():
    assert Open.action == 5
