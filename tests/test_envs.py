import numpy as np
import pytest

from llm4teach.envs import NO_AGENT, TASKS, make_env
from llm4teach.envs.doorkey import DivergedDoorKeyEnv

SEEDS = range(20)


@pytest.mark.parametrize("task", TASKS)
def test_observation_layout(task):
    env = make_env(task)
    obs, _ = env.reset(seed=0)
    img = obs["image"]
    assert img.shape == (env.width, env.height, 4) and img.dtype == np.uint8
    assert (img[:, :, 3] != NO_AGENT).sum() == 1  # exactly one agent cell
    assert (img[~env.seen][:, :3] == 0).all()  # never-seen cells are hidden
    assert env.observation_space["image"].contains(img)


@pytest.mark.parametrize("task", TASKS)
def test_memory_only_grows(task):
    env = make_env(task)
    env.reset(seed=1)
    rng = np.random.default_rng(0)
    prev = env.seen.copy()
    for _ in range(40):
        _, _, term, trunc, _ = env.step(int(rng.integers(0, 3)))
        assert (env.seen | prev == env.seen).all()  # nothing is forgotten
        prev = env.seen.copy()
        if term or trunc:
            break
    assert env.seen.sum() > 9  # moving reveals more than the first 3x3 view


@pytest.mark.parametrize("seed", SEEDS)
def test_colored_layout(seed):
    env = make_env("ColoredDoorKey")
    env.reset(seed=seed)
    keys = [o for o in env.grid.grid if o is not None and o.type == "key"]
    assert [d.color for d in env.doors] == ["blue"]
    assert sorted(k.color for k in keys) == ["blue", "red"]


@pytest.mark.parametrize("seed", SEEDS)
def test_lava_never_in_front_of_door(seed):
    env = make_env("LavaDoorKey")
    env.reset(seed=seed)
    lava = [(x, y) for x in range(env.width) for y in range(env.height)
            if (o := env.grid.get(x, y)) is not None and o.type == "lava"]
    door = next((x, y) for x in range(env.width) for y in range(env.height)
                if (o := env.grid.get(x, y)) is not None and o.type == "door")
    assert len(lava) == 1
    assert abs(lava[0][0] - door[0]) + abs(lava[0][1] - door[1]) >= 1
    neighbours = {(door[0] + dx, door[1] + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))}
    assert lava[0] not in neighbours  # the interior cell in front of the door stays free


@pytest.mark.parametrize("seed", SEEDS)
def test_diverged_two_doors_on_opposite_walls(seed):
    env = make_env("DivergedDoorKey")
    env.reset(seed=seed)
    doors = [(x, y) for x in range(env.width) for y in range(env.height)
             if (o := env.grid.get(x, y)) is not None and o.type == "door"]
    assert len(doors) == 2 and len({d.color for d in env.doors}) == 1
    (x1, y1), (x2, y2) = doors
    assert {x1, x2} == {0, env.room_size[0] - 1} or {y1, y2} == {0, env.room_size[1] - 1}
    assert env.max_steps == 60


def test_diverged_repo_configuration_available():
    env = DivergedDoorKeyEnv(min_room=20, max_room=20, max_steps=150)
    obs, _ = env.reset(seed=0)
    assert obs["image"].shape == (20, 20, 4) and env.max_steps == 150
