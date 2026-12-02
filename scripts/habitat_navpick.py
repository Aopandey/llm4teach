"""Habitat Tier 1: Nav&Pick with scripted options, and the Qwen3-8B teacher acting alone.

Runs inside the Habitat conda env (Python 3.9), from the habitat-lab folder (its configs use data/...):
    cd /projects/privAI/pandey.av/habitat-lab
    python /projects/privAI/pandey.av/LLM4Teach/scripts/habitat_navpick.py --mode probe
    python .../habitat_navpick.py --mode scripted --episodes 50
    python .../habitat_navpick.py --mode teacher  --episodes 50

Task: habitat-lab's RearrangePick (Fetch robot, ReplicaCAD apartment, YCB object on a table), but the robot
spawns up to --spawn-dist metres from the object, so it has to navigate first (paper: "Nav & Pick").
Success = habitat-lab's own pick_success measure (target object held, arm at rest).

Options (scripted stand-ins for the paper's pre-trained ResNet skills, see PLAN.md section 13):
  navigate  - follow the navmesh shortest path to the object, --step metres per env step, kinematically
              (the same path planning as habitat-lab's OracleNavAction). Done when within --reach.
  pick      - "magic grasp": if within --reach, snap the object to the gripper (grasp_mgr.snap_to_obj,
              what habitat-lab's MagicGraspAction does); otherwise it does nothing (like MiniGrid's
              primitive pickup when not adjacent).
Teacher: the description c(s) is "Agent is far from <object>, holds <nothing>." or "... next to ...";
the Qwen3-8B answers were pre-computed (results/teacher_cache/Qwen3-8B/NavPick_sample.json), so no LLM
is needed here. Each step a plan is sampled from the cached plan distribution, as in the MiniGrid eval.
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import habitat
import habitat_sim
import magnum as mn
import numpy as np

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "results" / "teacher_cache" / "Qwen3-8B" / "NavPick_sample.json"
FAR = "Agent is far from <object>, holds <nothing>."
NEAR = "Agent is next to <object>, holds <nothing>."


def make_env(spawn_dist, max_steps):
    config = habitat.get_config(
        "benchmark/rearrange/skills/pick.yaml",
        overrides=[
            f"habitat.task.spawn_max_dist_to_obj={spawn_dist}",
            f"habitat.environment.max_episode_steps={max_steps}",
        ],
    )
    return habitat.Env(config=config)


def noop(env):
    return env.step({"action": "base_velocity", "action_args": {"base_vel": np.zeros(2, dtype=np.float32)}})


def target(env):
    """(object id, object position) of this episode's pick target."""
    idx = env.task.abs_targ_idx
    return env.sim.scene_obj_ids[idx], np.array(env.sim.get_scene_pos()[idx])


def dist2d(a, b):
    return float(np.linalg.norm((np.asarray(a) - np.asarray(b))[[0, 2]]))


def face(agent, point):
    d = np.asarray(point) - np.array(agent.base_pos)
    agent.base_rot = math.atan2(-d[2], d[0])  # local +x is the robot's forward; yaw about +y


class Options:
    def __init__(self, env, reach, step):
        self.env, self.reach, self.step = env, reach, step

    def navigate(self):
        """Returns (acted, terminated)."""
        sim, agent = self.env.sim, self.env.sim.articulated_agent
        _, obj = target(self.env)
        base = np.array(agent.base_pos)
        if dist2d(base, obj) < self.reach:
            return False, True
        path = habitat_sim.ShortestPath()
        path.requested_start = agent.base_pos
        path.requested_end = sim.pathfinder.snap_point(mn.Vector3(*obj))
        if not sim.pathfinder.find_path(path) or len(path.points) < 2:
            return False, True  # nowhere closer to go: hand over to the next option
        nxt = np.array(path.points[1])
        gap = dist2d(nxt, base)
        new = base.copy()
        new[[0, 2]] += (nxt - base)[[0, 2]] * min(1.0, self.step / max(gap, 1e-6))
        agent.base_pos = mn.Vector3(*new)
        face(agent, nxt)
        return True, False

    def pick(self):
        obj_id, obj = target(self.env)
        if dist2d(self.env.sim.articulated_agent.base_pos, obj) >= self.reach:
            return False, False  # out of reach: stuck, like MiniGrid's pickup when not adjacent
        self.env.sim.grasp_mgr.snap_to_obj(obj_id)
        return True, True


def plan_to_options(plan, opts):
    out = []
    for step in plan.split(","):
        step = step.strip().lower()
        if "navigate" in step or "go to" in step or "move" in step:
            out.append(opts.navigate)
        elif "pick" in step:
            out.append(opts.pick)
        else:
            out.append(lambda: (False, False))  # unparsable step: no-op, stops the plan
    return out


def execute(plan_options):
    """Same composition rule as MiniGrid's execute_plan: first option that acts wins."""
    for option in plan_options:
        acted, terminated = option()
        if acted or not terminated:
            return
    # every option terminated without acting: nothing to do this step


def run_episode(env, mode, opts, cache, rng, verbose=False):
    env.reset()
    ret, t = 0.0, 0
    while not env.episode_over:
        _, obj = target(env)
        text = NEAR if dist2d(env.sim.articulated_agent.base_pos, obj) < opts.reach else FAR
        if mode == "scripted":
            plan = "navigate to <object>, pick up <object>"
        else:
            plans, probs = zip(*cache[text]["probs"].items())
            plan = plans[rng.choice(len(plans), p=np.array(probs) / sum(probs))]
        execute(plan_to_options(plan, opts))
        noop(env)
        metrics = env.get_metrics()
        ret += float(metrics.get("pick_reward", 0.0))
        t += 1
        if verbose and (t <= 3 or t % 25 == 0 or env.episode_over):
            print(f"  t={t:3d} {text!r:48s} plan={plan!r:45s} dist={dist2d(env.sim.articulated_agent.base_pos, obj):.2f}"
                  f" holding={env.sim.grasp_mgr.is_grasped} pick_success={metrics.get('pick_success')}", flush=True)
    return bool(env.get_metrics().get("pick_success", False)), t, ret


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["probe", "scripted", "teacher"], required=True)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--spawn-dist", type=float, default=6.0, help="pick task default is 2.0 (no navigation needed)")
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--reach", type=float, default=1.2, help="metres (2D) from base to object counted as 'next to'")
    p.add_argument("--step", type=float, default=0.25, help="metres moved per navigate step")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    env = make_env(args.spawn_dist, args.max_steps)
    opts = Options(env, args.reach, args.step)
    rng = np.random.default_rng(args.seed)
    cache = json.loads(CACHE.read_text()) if args.mode == "teacher" else None
    if cache is not None:
        for text in (FAR, NEAR):
            print(f"teacher plans for {text!r}: {cache[text]['probs']}")

    if args.mode == "probe":
        obs = env.reset()
        obj_id, obj = target(env)
        agent = env.sim.articulated_agent
        print("observations:", sorted(obs.keys()))
        print("actions:", list(env.task.actions.keys()))
        print("metrics:", sorted(env.get_metrics().keys()))
        print(f"robot base {np.round(np.array(agent.base_pos), 2)}, target object id {obj_id} at {np.round(obj, 2)},"
              f" 2D distance {dist2d(agent.base_pos, obj):.2f} m, navmesh loaded: {env.sim.pathfinder.is_loaded}")
        print("one scripted episode, verbose:")
        success, steps, ret = run_episode(env, "scripted", opts, None, rng, verbose=True)
        print(f"PROBE DONE: success={success} steps={steps} return={ret:.2f}")
        return

    start, rows = time.time(), []
    for ep in range(args.episodes):
        success, steps, ret = run_episode(env, args.mode, opts, cache, rng, verbose=(ep == 0))
        rows.append({"episode": ep, "success": int(success), "steps": steps, "return": round(ret, 3)})
        print(f"episode {ep:3d}: success={success} steps={steps} return={ret:.2f}", flush=True)
    sr = np.mean([r["success"] for r in rows])
    summary = {"mode": args.mode, "episodes": args.episodes, "success_rate": round(float(sr), 3),
               "mean_steps": round(float(np.mean([r["steps"] for r in rows])), 1),
               "mean_return": round(float(np.mean([r["return"] for r in rows])), 3),
               "spawn_dist": args.spawn_dist, "reach": args.reach, "minutes": round((time.time() - start) / 60, 1)}
    out = REPO / "results" / "habitat"
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"navpick_{args.mode}_episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (out / f"navpick_{args.mode}_summary.json").open("w") as f:
        json.dump(summary, f, indent=1)
    print(f"SUMMARY {args.mode}: {summary}")


if __name__ == "__main__":
    main()
