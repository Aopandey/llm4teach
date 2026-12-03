"""Logic test for scripts/habitat_navpick.py with a fake Habitat (no habitat-sim on this machine).

Checks the parts that do not depend on the simulator: navigation stepping toward the object, the
reach check, magic grasp, plan composition, the fixed evaluation set, the navmesh check and the
check-mode gate that stops the Slurm job, and success/episode accounting.
"""

import csv
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest


class FakePath:
    def __init__(self):
        self.requested_start = self.requested_end = None
        self.points, self.geodesic_distance = [], float("inf")


class FakePathfinder:
    is_loaded, navigable_area = True, 50.0

    def find_path(self, path):
        a, b = np.array(path.requested_start), np.array(path.requested_end)
        path.points, path.geodesic_distance = [a, b], float(np.linalg.norm((b - a)[[0, 2]]))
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
    """snap_gap: how far (x) the closest navigable floor point is from the object; > reach = unreachable."""

    def __init__(self, start, obj, max_steps=300, snap_gap=0.0, scenes=("sc_b", "sc_a", "sc_b", "sc_a", "sc_c")):
        self.start, self.obj, self.max_steps, self.snap_gap = start, obj, max_steps, snap_gap
        self.episodes = [types.SimpleNamespace(scene_id=f"data/replica_cad/configs/scenes/{s}.scene_instance.json",
                                               episode_id=str(i)) for i, s in enumerate(scenes)]
        self.current_episode, self.seeds = None, []

    def seed(self, s):
        self.seeds.append(s)

    def reset(self):
        self.sim = types.SimpleNamespace(
            articulated_agent=FakeAgent(self.start), pathfinder=FakePathfinder(), grasp_mgr=FakeGrasp(),
            safe_snap_point=lambda p: np.array([p[0] - self.snap_gap, 0.0, p[2]]),  # floor point near the object
            scene_obj_ids=[7, 42], get_scene_pos=lambda: np.array([[0, 0, 0], self.obj], dtype=float))
        self.task = types.SimpleNamespace(abs_targ_idx=1)
        self.t = 0
        return {"head_depth": None}

    def step(self, action):
        assert action["action"] == "base_velocity" and not np.any(action["action_args"]["base_vel"])
        self.t += 1

    def get_metrics(self):
        ok = self.sim.grasp_mgr.snap_idx == 42
        return {"pick_success": ok, "pick_reward": 10.0 if ok else -0.005, "ee_to_rest_distance": 0.0}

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


def run(env, mode, cache=None):
    env.reset()
    return hn.run_episode(env, mode, hn.Options(env, reach=1.2, step=0.25), cache, np.random.default_rng(0))


def test_scripted_navigates_then_picks():
    env = FakeEnv(start=[0.0, 0.5, 0.0], obj=[5.0, 0.8, 0.0])  # 5 m away
    success, steps, ret = run(env, "scripted")
    # (5.0 - 1.2) / 0.25 = 15.2 -> 16 moves to get within reach, then 1 pick step
    assert success and steps == 17 and ret > 0
    assert abs(env.sim.articulated_agent.base_pos[1] - 0.5) < 1e-9  # base height unchanged


def test_teacher_mode_uses_cached_plans():
    env = FakeEnv(start=[0.0, 0.5, 0.0], obj=[3.0, 0.8, 0.0])
    cache = {hn.FAR: {"probs": {"navigate to <object>, pick up <object>": 1.0}},
             hn.NEAR: {"probs": {"pick up <object>": 1.0}}}
    success, steps, _ = run(env, "teacher", cache)
    assert success and steps == 9  # ceil(1.8 / 0.25) = 8 moves + 1 pick


def test_wrong_teacher_gets_stuck_and_times_out():
    env = FakeEnv(start=[0.0, 0.5, 0.0], obj=[4.0, 0.8, 0.0], max_steps=40)
    cache = {hn.FAR: {"probs": {"pick up <object>": 1.0}}, hn.NEAR: {"probs": {"pick up <object>": 1.0}}}
    success, steps, _ = run(env, "teacher", cache)
    assert not success and steps == 40  # picking from far away never succeeds


def test_unparsable_plan_is_a_noop():
    env = FakeEnv(start=[0.0, 0.5, 0.0], obj=[4.0, 0.8, 0.0])
    env.reset()
    opts = hn.Options(env, reach=1.2, step=0.25)
    before = env.sim.articulated_agent.base_pos.copy()
    hn.execute(hn.plan_to_options("dance around", opts))
    assert np.allclose(before, env.sim.articulated_agent.base_pos) and not env.sim.grasp_mgr.is_grasped


def test_evaluation_set_is_fixed_and_grouped_by_scene():
    env = FakeEnv(start=[0, 0, 0], obj=[1, 0, 0])
    a, b = hn.select_episodes(env, 4, seed=0), hn.select_episodes(env, 4, seed=0)
    assert [e.episode_id for e in a] == [e.episode_id for e in b] and len(a) == 4
    assert [e.scene_id for e in a] == sorted(e.scene_id for e in a)
    assert len(hn.select_episodes(env, 99, seed=0)) == 5  # capped at the dataset size


def test_navmesh_check_flags_unreachable_objects():
    near = FakeEnv(start=[0.0, 0.5, 0.0], obj=[4.0, 0.8, 0.0])
    near.reset()
    row = hn.navmesh_check(near, reach=1.2)
    assert row["navmesh_loaded"] and row["path_found"] and row["reachable"] and row["geodesic_m"] == 4.0
    far = FakeEnv(start=[0.0, 0.5, 0.0], obj=[4.0, 0.8, 0.0], snap_gap=2.0)  # floor ends 2 m from the object
    far.reset()
    row = hn.navmesh_check(far, reach=1.2)
    assert row["path_found"] and not row["reachable"] and row["goal_to_obj_m"] == 2.0


def run_main(monkeypatch, tmp_path, mode, **env_kwargs):
    monkeypatch.setattr(hn, "REPO", tmp_path)  # results go to tmp_path/results/habitat
    monkeypatch.setattr(hn, "make_env", lambda spawn, max_steps: FakeEnv(
        start=[0.0, 0.5, 0.0], obj=[3.0, 0.8, 0.0], max_steps=max_steps, **env_kwargs))
    monkeypatch.setattr(sys, "argv", ["habitat_navpick.py", "--mode", mode, "--episodes", "4", "--smoke", "2"])
    hn.main()


def test_check_mode_passes_and_smoke_tests_distinct_scenes(monkeypatch, tmp_path):
    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, tmp_path, "check")
    assert exit_info.value.code == 0
    with (tmp_path / "results" / "habitat" / "navpick_check_episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    smoked = [r for r in rows if r["smoke_success"]]
    assert len(rows) == 4 and len(smoked) == 2 and len({r["scene"] for r in smoked}) == 2
    assert all(r["smoke_success"] == "1" and r["reachable"] == "True" for r in smoked)


def test_check_mode_fails_the_job_when_the_object_is_unreachable(monkeypatch, tmp_path):
    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, tmp_path, "check", snap_gap=2.0)
    assert exit_info.value.code == 1


def test_teacher_mode_with_the_real_qwen3_8b_cache(monkeypatch, tmp_path):
    run_main(monkeypatch, tmp_path, "teacher")
    summary = json.loads((tmp_path / "results" / "habitat" / "navpick_teacher_summary.json").read_text())
    assert summary["episodes"] == 4 and summary["success_rate"] == 1.0 and summary["mean_steps"] == 9.0
