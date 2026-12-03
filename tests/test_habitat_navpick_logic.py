"""Logic test for scripts/habitat_navpick.py with a fake Habitat (no habitat-sim on this machine).

Checks the parts that do not depend on the simulator: navigation stepping toward the object, the
reach check, the multi-step pick (grasp once, then the arm controller brings the end effector to rest),
holding-aware descriptions, plan composition, the fixed evaluation set, the navmesh check and the
check-mode gate that stops the Slurm job, the end-of-episode log, and success/episode accounting.
The fake arm has linear forward kinematics, so its Jacobian is known exactly.
"""

import csv
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REST = np.array([0.5, 0.0, 1.0])  # habitat.task.desired_resting_position
ARM = np.array([[0.30, -0.20, 0.10, 0.25, 0.00, 0.10, 0.00],  # fake d(EE)/d(arm joints)
                [0.10, 0.00, 0.30, 0.00, 0.20, 0.00, 0.10],
                [0.00, 0.35, 0.00, -0.20, 0.10, 0.15, 0.05]])
EE0 = REST + np.array([0.20, -0.15, -0.15])  # EE at zero arm joints: 0.29 m from rest, like the real starts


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
    """Joint vector: 2 non-arm joints, then the 7 arm joints (habitat ids 15..21). Base frame = world."""

    def __init__(self, pos):
        self.base_pos, self.base_rot = np.array(pos, dtype=float), 0.0
        self.sim_obj = types.SimpleNamespace(joint_positions=[0.0] * 9, object_id=99,
                                             get_link_name=lambda i: f"link{i}")
        self.params = types.SimpleNamespace(arm_joints=list(range(15, 22)))
        self.joint_pos_indices = {j: j - 13 for j in range(15, 22)}
        identity = types.SimpleNamespace(transform_point=lambda p: p)
        self.base_transformation = types.SimpleNamespace(inverted=lambda: identity)

    def arm_q(self):
        return np.array(self.sim_obj.joint_positions[2:])

    def ee_transform(self):
        return types.SimpleNamespace(translation=EE0 + ARM @ self.arm_q())


class FakeGrasp:
    def __init__(self):
        self.is_grasped, self.snap_idx, self.snaps = False, None, 0

    def snap_to_obj(self, obj_id):
        self.is_grasped, self.snap_idx, self.snaps = True, obj_id, self.snaps + 1


class FakeEnv:
    """snap_gap: how far (x) the closest navigable floor point is from the object; > reach = unreachable."""

    def __init__(self, start, obj, max_steps=300, snap_gap=0.0, scenes=("sc_b", "sc_a", "sc_b", "sc_a", "sc_c"),
                 ends_on_success=True, explode_scene=None, spike_body=77):
        self.start, self.obj, self.max_steps, self.snap_gap = start, obj, max_steps, snap_gap
        self.ends_on_success = ends_on_success  # real habitat.Env: False (only its RL wrapper ends on success)
        self.explode_scene, self.reset_log = explode_scene, []  # explode_scene: force_terminate at step 2
        self.spike_body = spike_body  # body in the spike contact: 77 = a scene object, 99 = the robot
        self.episodes = [types.SimpleNamespace(scene_id=f"data/replica_cad/configs/scenes/{s}.scene_instance.json",
                                               episode_id=str(i)) for i, s in enumerate(scenes)]
        self.current_episode, self.seeds = None, []

    def seed(self, s):
        self.seeds.append(s)

    def reset(self):
        self.sim = types.SimpleNamespace(
            articulated_agent=FakeAgent(self.start), pathfinder=FakePathfinder(), grasp_mgr=FakeGrasp(),
            safe_snap_point=lambda p: np.array([p[0] - self.snap_gap, 0.0, p[2]]),  # floor point near the object
            scene_obj_ids=[7, 42], get_scene_pos=lambda: np.array([[0, 0, 0], self.obj], dtype=float),
            get_physics_contact_points=self.contacts,
            get_rigid_object_manager=lambda: types.SimpleNamespace(
                get_object_by_id=lambda i: types.SimpleNamespace(handle="002_master_chef_can") if i == 42 else None),
            get_articulated_object_manager=lambda: types.SimpleNamespace(get_object_by_id=lambda i: None))
        self.task = types.SimpleNamespace(abs_targ_idx=1, desired_resting=REST)
        self.t, self.arm_steps = 0, 0
        self.reset_log.append(self.current_episode.episode_id if self.current_episode else None)
        self.exploding = bool(self.explode_scene and self.current_episode
                              and self.explode_scene in self.current_episode.scene_id)
        return {"head_depth": None}

    def contacts(self):
        """Robot link 3 on the stage, the target object on the stage; from step 2 in an exploding scene, a
        2.45e9 N contact between spike_body and the stage."""
        out = [types.SimpleNamespace(object_id_a=99, link_id_a=3, object_id_b=-1, link_id_b=-1,
                                     normal_force=12.5, contact_distance=-0.01),
               types.SimpleNamespace(object_id_a=42, link_id_a=-1, object_id_b=-1, link_id_b=-1,
                                     normal_force=-3.0, contact_distance=0.0)]
        if self.exploding and self.t >= 2:
            out.append(types.SimpleNamespace(object_id_a=self.spike_body, link_id_a=-1, object_id_b=-1,
                                             link_id_b=-1, normal_force=2.45e9, contact_distance=-0.025))
        return out

    def step(self, action):
        args = action["action_args"]
        if action["action"] == "base_velocity":
            assert not np.any(args["base_vel"])
        else:  # ArmRelPosAction: joint targets move by clip(a) * delta_pos_limit; grip >= 0 keeps the grasp
            assert action["action"] == "arm_action" and args["grip_action"][0] >= 0 and len(args["arm_action"]) == 7
            joints = self.sim.articulated_agent.sim_obj.joint_positions
            joints[2:] = list(np.array(joints[2:]) + np.clip(args["arm_action"], -1, 1) * 0.0125)
            self.arm_steps += 1
        self.t += 1

    def get_metrics(self):
        ee_to_rest = float(np.linalg.norm(REST - self.sim.articulated_agent.ee_transform().translation))
        ok = self.sim.grasp_mgr.snap_idx == 42 and ee_to_rest < 0.15  # habitat's pick_success
        spike = self.exploding and self.t >= 2
        return {"pick_success": ok, "pick_reward": 10.0 if ok else -0.005, "ee_to_rest_distance": ee_to_rest,
                "force_terminate": spike, "articulated_agent_force": {"accum": 0.0, "instant": 2.45e9 if spike else 0.0},
                "robot_collisions": {"total_collisions": 0}, "did_violate_hold_constraint": False}

    @property
    def episode_over(self):
        metrics = self.get_metrics()
        return ((self.ends_on_success and metrics["pick_success"]) or metrics["force_terminate"]
                or self.t >= self.max_steps)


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
GOOD_TEACHER = {hn.FAR: {"probs": {"navigate to <object>, pick up <object>": 1.0}},
                hn.NEAR: {"probs": {"pick up <object>": 1.0}},
                hn.HOLD: {"probs": {"pick up <object>": 1.0}}}


def run(env, mode, cache=None):
    env.reset()
    return hn.run_episode(env, mode, hn.Options(env, reach=1.2, step=0.25), cache, np.random.default_rng(0))


def test_scripted_navigates_grasps_once_then_brings_the_arm_to_rest():
    env = FakeEnv(start=[0.0, 0.5, 0.0], obj=[5.0, 0.8, 0.0])  # 5 m away
    success, steps, ret = run(env, "scripted")
    # (5.0 - 1.2) / 0.25 = 15.2 -> 16 moves to get within reach, 1 grasp step, then arm steps until rest
    assert success and env.sim.grasp_mgr.snaps == 1 and ret > 0
    assert steps == 17 + env.arm_steps and 0 < env.arm_steps <= 60
    assert env.get_metrics()["ee_to_rest_distance"] < 0.15
    assert abs(env.sim.articulated_agent.base_pos[1] - 0.5) < 1e-9  # base height unchanged


def test_teacher_mode_uses_cached_plans():
    env = FakeEnv(start=[0.0, 0.5, 0.0], obj=[3.0, 0.8, 0.0])
    success, steps, _ = run(env, "teacher", GOOD_TEACHER)
    assert success and steps == 9 + env.arm_steps  # ceil(1.8 / 0.25) = 8 moves + 1 grasp, then the arm


def test_wrong_teacher_gets_stuck_and_times_out():
    env = FakeEnv(start=[0.0, 0.5, 0.0], obj=[4.0, 0.8, 0.0], max_steps=40)
    cache = {hn.FAR: {"probs": {"pick up <object>": 1.0}}, hn.NEAR: {"probs": {"pick up <object>": 1.0}}}
    success, steps, _ = run(env, "teacher", cache)
    assert not success and steps == 40 and env.sim.grasp_mgr.snaps == 0  # picking from far never grasps


class RecordingCache(dict):
    """Teacher cache that records which descriptions the teacher was asked about."""

    def __init__(self, *args):
        super().__init__(*args)
        self.asked = []

    def __getitem__(self, text):
        self.asked.append(text)
        return super().__getitem__(text)


def test_teacher_is_not_asked_while_pick_runs():
    env = FakeEnv(start=[0.0, 0.5, 0.0], obj=[3.0, 0.8, 0.0], max_steps=60)
    cache = RecordingCache(dict(GOOD_TEACHER, **{hn.HOLD: {"probs": {"do nothing": 1.0}}}))  # Qwen3-8B's answer
    success, steps, _ = run(env, "teacher", cache)
    assert success and env.sim.grasp_mgr.snaps == 1 and env.arm_steps > 0
    assert hn.HOLD not in cache.asked and len(cache.asked) == 9  # 8 navigate steps + the step that grasps
    assert steps == 9 + env.arm_steps


def test_scripted_mode_runs_pick_the_same_way(capsys):
    env = FakeEnv(start=[0.0, 0.5, 0.0], obj=[3.0, 0.8, 0.0])
    env.reset()
    hn.run_episode(env, "scripted", hn.Options(env, reach=1.2, step=0.25), None, None, verbose=True)
    trace = [line for line in capsys.readouterr().out.splitlines() if "t=" in line and "end t=" not in line]
    assert "pick running, no new plan" in trace[-1] and "pick running" not in trace[0]


def test_unparsable_plan_is_a_noop():
    env = FakeEnv(start=[0.0, 0.5, 0.0], obj=[4.0, 0.8, 0.0])
    env.reset()
    opts = hn.Options(env, reach=1.2, step=0.25)
    before = env.sim.articulated_agent.base_pos.copy()
    assert hn.execute(hn.plan_to_options("dance around", opts)) == (None, None)
    assert np.allclose(before, env.sim.articulated_agent.base_pos) and not env.sim.grasp_mgr.is_grasped


def test_description_reflects_the_holding_state():
    env = FakeEnv(start=[0.0, 0.5, 0.0], obj=[1.0, 0.8, 0.0])
    env.reset()
    assert hn.describe(env, 1.2) == hn.NEAR
    env.sim.grasp_mgr.snap_to_obj(42)
    assert hn.describe(env, 1.2) == hn.HOLD
    env.sim.articulated_agent.base_pos[0] = -3.0
    assert hn.describe(env, 1.2) == hn.FAR_HOLD


def test_jacobian_matches_kinematics_and_restores_the_joints():
    env = FakeEnv(start=[0.0, 0.5, 0.0], obj=[1.0, 0.8, 0.0])
    env.reset()
    agent = env.sim.articulated_agent
    agent.sim_obj.joint_positions[2:] = [0.1] * 7
    before = list(agent.sim_obj.joint_positions)
    ee, jac = hn.ee_jacobian(agent)
    assert agent.sim_obj.joint_positions == before and np.allclose(jac, ARM, atol=1e-6)
    assert np.allclose(ee, EE0 + ARM @ np.full(7, 0.1))
    agent.ee_transform = lambda: types.SimpleNamespace(translation=EE0)  # links not updated by the nudges
    with pytest.raises(RuntimeError):
        hn.ee_jacobian(agent)


def test_episode_end_logs_why_it_ended(capsys):
    env = FakeEnv(start=[0.0, 0.5, 0.0], obj=[4.0, 0.8, 0.0], max_steps=5)
    run(env, "scripted")
    end = [line for line in capsys.readouterr().out.splitlines() if "end t=" in line]
    assert len(end) == 1 and "force_terminate=False" in end[0] and "did_violate_hold_constraint=False" in end[0]
    assert "articulated_agent_force=" in end[0] and "robot_collisions=" in end[0]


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


def write_faults(tmp_path, ids):
    path = tmp_path / "scripts" / "slurm" / "navpick_sim_faults.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"faults": [{"episode_id": i} for i in ids]}))


def run_main(monkeypatch, tmp_path, mode, *extra, faults=(), **env_kwargs):
    monkeypatch.setattr(hn, "REPO", tmp_path)  # results go to tmp_path/results/habitat
    if faults is not None:
        write_faults(tmp_path, faults)
    monkeypatch.setattr(hn, "make_env", lambda spawn, max_steps: FakeEnv(
        start=[0.0, 0.5, 0.0], obj=[3.0, 0.8, 0.0], max_steps=max_steps, **env_kwargs))
    monkeypatch.setattr(sys, "argv", ["habitat_navpick.py", "--mode", mode, "--episodes", "4", "--smoke", "2", *extra])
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
    # Qwen3-8B answers "do nothing" when holding, but is not asked then: the running pick finishes first
    assert summary["episodes"] == 4 and summary["success_rate"] == 1.0


def test_episode_stops_at_the_first_success_even_if_the_env_does_not():
    env = FakeEnv(start=[0.0, 0.5, 0.0], obj=[3.0, 0.8, 0.0], ends_on_success=False)
    success, steps, _ = run(env, "scripted")
    assert success and steps == 9 + env.arm_steps < 300  # not run on to max_steps after succeeding


def test_diagnose_replays_one_episode_four_ways(monkeypatch, tmp_path, capsys):
    episode_id = hn.select_episodes(FakeEnv(start=[0, 0, 0], obj=[1, 0, 0]), 4, seed=0)[2].episode_id
    run_main(monkeypatch, tmp_path, "diagnose", "--episode-id", episode_id, "--diag-steps", "3")
    out = capsys.readouterr().out
    assert f"episode {episode_id} (sc_b), evaluation index 2, reset seed 2" in out and "DIAGNOSE DONE" in out
    assert out.count("SAME start as the evaluation") == 4  # no check run on disk: compared with variant 1
    blocks = out.split("== ")[1:]
    assert len(blocks) == 4 and all(block.count("  t=") == 3 for block in blocks)
    assert "ROBOT[link3] | stage  N=12.5 distance=-0.010" in out and "002_master_chef_can | stage  N=3" in out
    assert "moved 0.250 m" in blocks[0] and "turned +0.0" in blocks[1] and "moved 0.083 m" in blocks[2]
    assert "moved 0.000 m" in blocks[3] and "moved 0.250" not in blocks[3]
    assert "force instant=0 accum=0 force_terminate=False" in out


def test_diagnose_resets_the_preceding_evaluation_episode_first(monkeypatch, tmp_path, capsys):
    """The spawn depends on whether the reset reloads the scene, so each variant repeats the evaluation order."""
    envs = []
    monkeypatch.setattr(hn, "REPO", tmp_path)
    monkeypatch.setattr(hn, "make_env", lambda spawn, max_steps: envs.append(
        FakeEnv(start=[0.0, 0.5, 0.0], obj=[3.0, 0.8, 0.0])) or envs[-1])
    evaluation = hn.select_episodes(FakeEnv(start=[0, 0, 0], obj=[1, 0, 0]), 4, seed=0)
    target_id, before_id = evaluation[2].episode_id, evaluation[1].episode_id
    (tmp_path / "results" / "habitat").mkdir(parents=True)  # a check run whose start differs from the replay's
    (tmp_path / "results" / "habitat" / "navpick_check_episodes.csv").write_text(
        f"episode,episode_id,start_dist_m\n2,{target_id},9.99\n")
    monkeypatch.setattr(sys, "argv", ["habitat_navpick.py", "--mode", "diagnose", "--episodes", "4",
                                      "--episode-id", target_id, "--diag-steps", "1"])
    hn.main()
    assert envs[0].reset_log == [before_id, target_id] * 4
    out = capsys.readouterr().out
    assert out.count("DIFFERENT start as the evaluation, 9.99 m") == 4


def test_screen_finds_episodes_ended_by_force_with_the_robot_still(monkeypatch, tmp_path, capsys):
    run_main(monkeypatch, tmp_path, "screen", explode_scene="sc_b")
    with (tmp_path / "results" / "habitat" / "navpick_screen_episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    bad = [r for r in rows if r["force_terminate"] == "True"]
    assert len(rows) == 4 and bad and all(r["scene"] == "sc_b" and r["noop_steps"] == "2" for r in bad)
    assert all(r["noop_steps"] == "300" for r in rows if r["scene"] != "sc_b")
    out = capsys.readouterr().out
    assert f"SCREEN: {len(bad)}/4 evaluation episodes end by force_terminate with the robot standing still" in out


# Fake evaluation set (4 of 5, seed 0): episode 1 and 3 in sc_a, 2 in sc_b, 4 in sc_c.

def test_check_and_eval_refuse_to_run_without_the_frozen_fault_list(monkeypatch, tmp_path):
    for mode in ("check", "scripted", "teacher"):
        with pytest.raises(SystemExit) as exit_info:
            run_main(monkeypatch, tmp_path, mode, faults=None)
        assert "navpick_sim_faults.json is missing" in str(exit_info.value.code)


def test_smoke_uses_the_next_valid_episode_in_the_same_scene(monkeypatch, tmp_path):
    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, tmp_path, "check", faults=["1"])
    assert exit_info.value.code == 0
    with (tmp_path / "results" / "habitat" / "navpick_check_episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["episode_id"] for r in rows if r["smoke_success"]] == ["3", "2"]  # 3 replaces 1 in sc_a
    assert [r["sim_fault"] for r in rows] == ["1", "0", "0", "0"]


def test_smoke_moves_to_the_next_scene_when_a_scene_has_no_valid_episode(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        run_main(monkeypatch, tmp_path, "check", faults=["1", "3"])
    with (tmp_path / "results" / "habitat" / "navpick_check_episodes.csv").open() as f:
        assert [r["episode_id"] for r in csv.DictReader(f) if r["smoke_success"]] == ["2", "4"]


def test_summary_reports_all_episodes_first_and_then_without_frozen_faults(monkeypatch, tmp_path):
    for mode in ("scripted", "teacher"):  # the faulty scene really fails, and both modes count it the same way
        run_main(monkeypatch, tmp_path, mode, faults=["4"], explode_scene="sc_c")
        summary = json.loads((tmp_path / "results" / "habitat" / f"navpick_{mode}_summary.json").read_text())
        assert summary["episodes"] == 4 and summary["success_rate"] == 0.75
        assert summary["episodes_excl_sim_faults"] == 3 and summary["success_rate_excl_sim_faults"] == 1.0
        assert summary["sim_faults"] == ["4"]


def test_screen_lists_only_early_faults_without_the_robot(monkeypatch, tmp_path, capsys):
    run_main(monkeypatch, tmp_path, "screen", faults=None, explode_scene="sc_c")
    out = capsys.readouterr().out
    assert "EARLY FAULT CANDIDATES (force_terminate within 5 steps, robot not in the contact): ['4']" in out


def test_robot_force_terminations_are_not_candidates(monkeypatch, tmp_path, capsys):
    run_main(monkeypatch, tmp_path, "screen", faults=None, explode_scene="sc_c", spike_body=99)
    out = capsys.readouterr().out
    assert "SCREEN: 1/4" in out and "robot not in the contact): []" in out


def test_late_force_terminations_are_not_candidates(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(hn, "EARLY_FAULT_STEPS", 1)  # the fake explodes at step 2: now "late"
    run_main(monkeypatch, tmp_path, "screen", faults=None, explode_scene="sc_c")
    out = capsys.readouterr().out
    assert "SCREEN: 1/4" in out and "robot not in the contact): []" in out
