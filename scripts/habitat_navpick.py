"""Habitat Tier 1: Nav&Pick with scripted options, and the Qwen3-8B teacher acting alone.

Runs inside the Habitat conda env (Python 3.9), from the habitat-lab folder (its configs use data/...):
    cd /projects/privAI/pandey.av/habitat-lab
    python /projects/privAI/pandey.av/LLM4Teach/scripts/habitat_navpick.py --mode check --episodes 50
    python .../habitat_navpick.py --mode scripted --episodes 50
    python .../habitat_navpick.py --mode teacher  --episodes 50

All modes use the same fixed evaluation set: --episodes episodes drawn once (with --seed) from the pick
dataset, each reset with its own fixed seed, so target object and robot spawn are identical across modes.
  check    - navmesh verification on every evaluation episode, then a scripted navigate+pick smoke test on
             the first episode of up to --smoke scenes. RearrangeSim rebuilds the navmesh from the scene on
             every scene load (_recompute_navmesh), so the .navmesh files the scene dataset reports missing
             are never read; this checks the rebuilt one (loaded, non-empty, a path from the robot to within
             --reach of the object). Exits 1, stopping the Slurm job, unless every scene's navmesh loaded
             and every smoke episode succeeded.
  scripted - the plan "navigate, pick" every step: upper bound of the options, no LLM.
  teacher  - Qwen3-8B acting alone: each step a plan is sampled from its cached answers.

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
is needed here.
"""

import argparse
import csv
import json
import math
import sys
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


def select_episodes(env, n, seed):
    """The fixed evaluation set: n dataset episodes drawn once with `seed`, grouped by scene (fewer reloads)."""
    idx = sorted(np.random.default_rng(seed).choice(len(env.episodes), size=min(n, len(env.episodes)), replace=False))
    return sorted((env.episodes[i] for i in idx), key=lambda ep: ep.scene_id)


def reset_fixed(env, episode, seed):
    """Same episode + same seed -> same target and spawn (the task samples both from np.random / the navmesh RNG)."""
    env.current_episode = episode
    env.seed(seed)
    env.reset()


def scene_name(episode):
    return Path(episode.scene_id).name.split(".")[0]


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
        # safe_snap_point: closest point on the largest indoor island (a plain snap could land on a tabletop)
        path.requested_end = mn.Vector3(*sim.safe_snap_point(obj))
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
    """Runs the already-reset episode to the end."""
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
                  f" holding={env.sim.grasp_mgr.is_grasped} ee_to_rest={metrics.get('ee_to_rest_distance')}"
                  f" pick_success={metrics.get('pick_success')}", flush=True)
    return bool(env.get_metrics().get("pick_success", False)), t, ret


def navmesh_check(env, reach):
    """Is the rebuilt navmesh there, and does it lead from the robot to within reach of the target?"""
    sim, pf = env.sim, env.sim.pathfinder
    _, obj = target(env)
    row = {"navmesh_loaded": bool(pf.is_loaded), "navigable_m2": round(float(pf.navigable_area), 1)}
    try:
        goal = np.array(sim.safe_snap_point(obj))
    except AssertionError:  # no navigable point anywhere near the object
        return dict(row, path_found=False, geodesic_m=math.inf, goal_to_obj_m=math.inf, reachable=False)
    path = habitat_sim.ShortestPath()
    path.requested_start = sim.articulated_agent.base_pos
    path.requested_end = mn.Vector3(*goal)
    found = bool(pf.find_path(path))
    row.update(path_found=found, geodesic_m=round(float(path.geodesic_distance), 2),
               goal_to_obj_m=round(dist2d(goal, obj), 2))
    row["reachable"] = found and math.isfinite(row["geodesic_m"]) and row["goal_to_obj_m"] < reach
    return row


def check_passed(rows, reach):
    scenes = sorted({r["scene"] for r in rows})
    no_mesh = sorted({r["scene"] for r in rows if not (r["navmesh_loaded"] and r["navigable_m2"] > 0)})
    on_disk = sum((Path("data/replica_cad/navmeshes") / f"{s}.navmesh").exists() for s in scenes)
    smoke = [r["smoke_success"] for r in rows if "smoke_success" in r]
    print(f"NAVMESH: rebuilt navmesh loaded and non-empty in {len(scenes) - len(no_mesh)}/{len(scenes)} evaluation"
          f" scenes {no_mesh or ''}; .navmesh file on disk for {on_disk}/{len(scenes)} (not read by RearrangeSim)")
    print(f"REACHABLE: {sum(r['reachable'] for r in rows)}/{len(rows)} episodes have a navmesh path to within"
          f" {reach} m of the object")
    print(f"SMOKE: {sum(smoke)}/{len(smoke)} scripted navigate+pick episodes succeeded")
    return not no_mesh and len(smoke) > 0 and all(smoke)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["check", "scripted", "teacher"], required=True)
    p.add_argument("--episodes", type=int, default=50, help="size of the fixed evaluation set")
    p.add_argument("--smoke", type=int, default=5, help="check: smoke-test the first episode of this many scenes")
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
    episodes = select_episodes(env, args.episodes, args.seed)
    print(f"evaluation set: {len(episodes)} of {len(env.episodes)} dataset episodes,"
          f" {len({ep.scene_id for ep in episodes})} scenes", flush=True)

    start, rows, smoked = time.time(), [], set()
    for i, ep in enumerate(episodes):
        reset_fixed(env, ep, args.seed * 100_000 + i)
        _, obj = target(env)
        row = {"episode": i, "episode_id": ep.episode_id, "scene": scene_name(ep),
               "start_dist_m": round(dist2d(env.sim.articulated_agent.base_pos, obj), 2)}
        if args.mode == "check":
            if i == 0:
                print("metrics:", sorted(env.get_metrics()))
            row.update(navmesh_check(env, args.reach))
            if row["scene"] not in smoked and len(smoked) < args.smoke:
                smoked.add(row["scene"])
                print(f"smoke test, episode {i} ({row['scene']}):")
                success, steps, _ = run_episode(env, "scripted", opts, None, rng, verbose=True)
                row.update(smoke_success=int(success), smoke_steps=steps)
        else:
            success, steps, ret = run_episode(env, args.mode, opts, cache, rng, verbose=(i == 0))
            row.update({"success": int(success), "steps": steps, "return": round(ret, 3)})
        rows.append(row)
        print(f"episode {i:3d}: {row}", flush=True)

    out = REPO / "results" / "habitat"
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"navpick_{args.mode}_episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    if args.mode == "check":
        passed = check_passed(rows, args.reach)
        print("CHECK PASSED" if passed else "CHECK FAILED: stopping before the evaluation", flush=True)
        sys.exit(0 if passed else 1)

    summary = {"mode": args.mode, "episodes": len(rows), "seed": args.seed,
               "success_rate": round(float(np.mean([r["success"] for r in rows])), 3),
               "mean_steps": round(float(np.mean([r["steps"] for r in rows])), 1),
               "mean_return": round(float(np.mean([r["return"] for r in rows])), 3),
               "spawn_dist": args.spawn_dist, "reach": args.reach, "minutes": round((time.time() - start) / 60, 1)}
    with (out / f"navpick_{args.mode}_summary.json").open("w") as f:
        json.dump(summary, f, indent=1)
    print(f"SUMMARY {args.mode}: {summary}")


if __name__ == "__main__":
    main()
