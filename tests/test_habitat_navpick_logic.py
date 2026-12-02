"""Logic test for scripts/habitat_navpick.py with a fake Habitat (no habitat-sim on this machine).

Checks the parts that do not depend on the simulator: navigation stepping toward the object, the
reach check, magic grasp, plan composition, and success/episode accounting.
"""

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np


class FakePath:
    def __init__(self):
        self.requested_start = self.requested_end = None
        self.points = []


class FakePathfinder:
    is_loaded = True

    def snap_point(self, p):
        return np.array([p[0], 0.0, p[2]])  # floor point under the object

    def find_path(self, path):
        path.points = [np.array(path.requested_start), np.array(path.requested_end)]
        return True


class FakeAgent:
    def __init__(self, pos):
        self.base_pos, self.base_rot = np.array(pos, dtype=float), 0.0


class FakeGrasp:
    def __init__(self):
        self.is_grasped, self.snap_idx = False, None

    def snap_to_obj(self, obj_id):
        self.is_grasped, self.snap_idx = True, obj_id


class FakeEnv:
    def __init__(self, start, obj, max_steps=300):
        self.start, self.obj, self.max_steps = start, obj, max_steps

    def reset(self):
        self.sim = types.SimpleNamespace(
            articulated_agent=FakeAgent(self.start), pathfinder=FakePathfinder(), grasp_mgr=FakeGrasp(),
            scene_obj_ids=[7, 42], get_scene_pos=lambda: np.array([[0, 0, 0], self.obj], dtype=float))
        self.task = types.SimpleNamespace(abs_targ_idx=1, actions={"arm_action": None, "base_velocity": None})
        self.t = 0
        return {"head_depth": None}

    def step(self, action):
        assert action["action"] == "base_velocity" and not np.any(action["action_args"]["base_vel"])
        self.t += 1

    def get_metrics(self):
        ok = self.sim.grasp_mgr.snap_idx == 42
        return {"pick_success": ok, "pick_reward": 10.0 if ok else -0.005}

    @property
    def episode_over(self):
        return self.get_metrics()["pick_success"] or self.t >= self.max_steps


def load_script():
    for name in ("habitat", "habitat_sim", "magnum"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["habitat_sim"].ShortestPath = FakePath
    sys.modules["magnum"].Vector3 = lambda *a: np.array(a, dtype=float)
    path = Path(__file__).resolve().parents[1] / "scripts" / "habitat_navpick.py"
    spec = importlib.util.spec_from_file_location("habitat_navpick", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hn = load_script()


def test_scripted_navigates_then_picks():
    env = FakeEnv(start=[0.0, 0.5, 0.0], obj=[5.0, 0.8, 0.0])  # 5 m away
    opts = hn.Options(env, reach=1.2, step=0.25)
    success, steps, ret = hn.run_episode(env, "scripted", opts, None, np.random.default_rng(0))
    # (5.0 - 1.2) / 0.25 = 15.2 -> 16 moves to get within reach, then 1 pick step
    assert success and steps == 17 and ret > 0
    assert abs(env.sim.articulated_agent.base_pos[1] - 0.5) < 1e-9  # base height unchanged


def test_teacher_mode_uses_cached_plans():
    env = FakeEnv(start=[0.0, 0.5, 0.0], obj=[3.0, 0.8, 0.0])
    opts = hn.Options(env, reach=1.2, step=0.25)
    cache = {hn.FAR: {"probs": {"navigate to <object>, pick up <object>": 1.0}},
             hn.NEAR: {"probs": {"pick up <object>": 1.0}}}
    success, steps, _ = hn.run_episode(env, "teacher", opts, cache, np.random.default_rng(0))
    assert success and steps == 9  # ceil(1.8 / 0.25) = 8 moves + 1 pick


def test_wrong_teacher_gets_stuck_and_times_out():
    env = FakeEnv(start=[0.0, 0.5, 0.0], obj=[4.0, 0.8, 0.0], max_steps=40)
    opts = hn.Options(env, reach=1.2, step=0.25)
    cache = {hn.FAR: {"probs": {"pick up <object>": 1.0}}, hn.NEAR: {"probs": {"pick up <object>": 1.0}}}
    success, steps, _ = hn.run_episode(env, "teacher", opts, cache, np.random.default_rng(0))
    assert not success and steps == 40  # picking from far away never succeeds


def test_unparsable_plan_is_a_noop():
    env = FakeEnv(start=[0.0, 0.5, 0.0], obj=[4.0, 0.8, 0.0])
    env.reset()
    opts = hn.Options(env, reach=1.2, step=0.25)
    before = env.sim.articulated_agent.base_pos.copy()
    hn.execute(hn.plan_to_options("dance around", opts))
    assert np.allclose(before, env.sim.articulated_agent.base_pos) and not env.sim.grasp_mgr.is_grasped
