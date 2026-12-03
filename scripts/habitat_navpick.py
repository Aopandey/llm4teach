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
  diagnose - replay one fixed evaluation episode (--episode-id) from the same reset several ways (as in
             the smoke test, without turning, with base_velocity-sized steps, standing still) and print,
             each step, the base movement and rotation, the force measures, and the largest contacts with
             the bodies involved. The force limit counts every contact in the scene, not only the robot's.
  screen   - every evaluation episode, reset as in the evaluation, with the robot standing still (no-op)
             until it ends: which episodes the force limit ends without any robot motion, at which step,
             and the largest contact at the end; prints the early-fault candidates (see load_faults).

Simulator faults: scripts/slurm/navpick_sim_faults.json is the frozen list of confirmed early simulator faults,
decided from the screen before any evaluation. check, scripted and teacher refuse to run without it. Summaries
report success over all evaluation episodes (headline) and over the episodes not on the list; the smoke test
skips listed episodes (the next valid episode in the same scene takes its place).

Task: habitat-lab's RearrangePick (Fetch robot, ReplicaCAD apartment, YCB object on a table), but the robot
spawns up to --spawn-dist metres from the object, so it has to navigate first (paper: "Nav & Pick").
Success = habitat-lab's own pick_success measure (target object held, arm at rest). The episode ends at the
first success, as pick.yaml's end_on_success intends (habitat.Env leaves that to its RL wrapper).

Options (scripted stand-ins for the paper's pre-trained ResNet skills, see PLAN.md section 13), used
unchanged by the scripted and teacher modes:
  navigate  - follow the navmesh shortest path to the object, --step metres per env step, kinematically
              (the same path planning as habitat-lab's OracleNavAction). Done when within --reach.
  pick      - multi-step. Grasp once: if within --reach, snap the object to the gripper (grasp_mgr.
              snap_to_obj, what habitat-lab's MagicGraspAction does); out of reach it does nothing (like
              MiniGrid's pickup when not adjacent). Then, holding it, drive the arm with the task's own arm
              controller (arm_action, joint deltas <= delta_pos_limit per step, grip kept on) until the end
              effector is at the task's desired_resting_position, which pick_success requires.
              Once pick has grasped it keeps control until it finishes (call-and-return): no new plan
              is requested meanwhile, in either mode. navigate is re-planned every step, as in MiniGrid.
Teacher: the description c(s) is "Agent is {far from|next to} <object>, holds {<nothing>|<object>}.";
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
HOLD = "Agent is next to <object>, holds <object>."
FAR_HOLD = "Agent is far from <object>, holds <object>."  # not expected (the object is in the hand), cached anyway
ARM_STEP = 0.0125  # rad: habitat.task.actions.arm_action.delta_pos_limit (default, not overridden for pick)
SCRIPTED_PLAN = "navigate to <object>, pick up <object>"
REST_TOL = 0.05  # m: the pick option stops moving the arm this close to rest (pick_success needs < 0.15)
EARLY_FAULT_STEPS = 5  # a stand-still force_terminate this early is a simulator fault; later ones never qualify
END_KEYS = ("pick_success", "force_terminate", "articulated_agent_force", "robot_collisions",
            "did_violate_hold_constraint")


def make_env(spawn_dist, max_steps):
    config = habitat.get_config(
        "benchmark/rearrange/skills/pick.yaml",
        overrides=[
            f"habitat.task.spawn_max_dist_to_obj={spawn_dist}",
            f"habitat.environment.max_episode_steps={max_steps}",
        ],
    )
    return habitat.Env(config=config)


def load_faults():
    """Episode ids of the frozen list of confirmed early simulator faults (scripts/slurm/navpick_sim_faults.json),
    decided from the stand-still screen before any evaluation and used identically by check, scripted and teacher.
    A fault qualifies only if, reset as in the evaluation with the robot standing still, force_terminate fires
    within EARLY_FAULT_STEPS steps and the contact that triggers it does not involve the robot."""
    path = REPO / "scripts" / "slurm" / "navpick_sim_faults.json"
    if not path.exists():
        sys.exit(f"{path} is missing: freeze the simulator-fault list from the stand-still screen first")
    return {str(f["episode_id"]) for f in json.loads(path.read_text())["faults"]}


def select_episodes(env, n, seed):
    """The fixed evaluation set: n dataset episodes drawn once with `seed`, grouped by scene (fewer reloads)."""
    idx = sorted(np.random.default_rng(seed).choice(len(env.episodes), size=min(n, len(env.episodes)), replace=False))
    return sorted((env.episodes[i] for i in idx), key=lambda ep: ep.scene_id)


def reset_fixed(env, episode, seed):
    """Same episode + same seed -> same target and spawn, provided the reset also reloads the scene (or not) the
    same way: replay 12371746 got a different spawn when the scene was already loaded. Every mode resets the
    evaluation episodes in the same order, so scripted, teacher and screen runs see identical starts."""
    env.current_episode = episode
    env.seed(seed)
    env.reset()


def scene_name(episode):
    return Path(episode.scene_id).name.split(".")[0]


def noop_action():
    return {"action": "base_velocity", "action_args": {"base_vel": np.zeros(2, dtype=np.float32)}}


def arm_action(delta):
    """delta in [-1, 1] per joint (x delta_pos_limit rad); grip_action >= 0 keeps the grasp."""
    return {"action": "arm_action", "action_args": {"arm_action": np.asarray(delta, dtype=np.float32),
                                                    "grip_action": np.ones(1, dtype=np.float32)}}


def describe(env, reach):
    _, obj = target(env)
    where = "next to" if dist2d(env.sim.articulated_agent.base_pos, obj) < reach else "far from"
    holds = "<object>" if env.sim.grasp_mgr.is_grasped else "<nothing>"
    return f"Agent is {where} <object>, holds {holds}."


def ee_in_base(agent):
    """End-effector position in the robot base frame, as the task's ee_to_rest_distance measures it."""
    return np.array(agent.base_transformation.inverted().transform_point(agent.ee_transform().translation))


def ee_jacobian(agent, eps=1e-3):
    """d(EE in base frame)/d(arm joints) from the simulator's own kinematics: nudge one arm joint at a time
    and read the EE back. Setting sim_obj.joint_positions runs Bullet forward kinematics at once and leaves
    motors and velocities alone; the original positions are restored before any physics step."""
    so = agent.sim_obj
    q0 = list(so.joint_positions)
    p0 = ee_in_base(agent)
    cols = []
    for j in agent.params.arm_joints:
        q = list(q0)
        q[agent.joint_pos_indices[j]] += eps
        so.joint_positions = q
        cols.append((ee_in_base(agent) - p0) / eps)
    so.joint_positions = q0
    jac = np.stack(cols, axis=1)
    if np.abs(jac).max() < 1e-6:
        raise RuntimeError("end effector did not move when nudging arm joints: link poses not updated")
    return p0, jac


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
    def __init__(self, env, reach, step, turn=True):
        self.env, self.reach, self.step, self.turn = env, reach, step, turn  # turn=False: diagnose only

    # Each option returns (action, terminated): the env action to take this step, or None if it did not act.

    def navigate(self):
        sim, agent = self.env.sim, self.env.sim.articulated_agent
        _, obj = target(self.env)
        base = np.array(agent.base_pos)
        if dist2d(base, obj) < self.reach:
            return None, True
        path = habitat_sim.ShortestPath()
        path.requested_start = agent.base_pos
        # safe_snap_point: closest point on the largest indoor island (a plain snap could land on a tabletop)
        path.requested_end = mn.Vector3(*sim.safe_snap_point(obj))
        if not sim.pathfinder.find_path(path) or len(path.points) < 2:
            return None, True  # nowhere closer to go: hand over to the next option
        nxt = np.array(path.points[1])
        gap = dist2d(nxt, base)
        new = base.copy()
        new[[0, 2]] += (nxt - base)[[0, 2]] * min(1.0, self.step / max(gap, 1e-6))
        agent.base_pos = mn.Vector3(*new)
        if self.turn:
            face(agent, nxt)
        return noop_action(), False

    def pick(self):
        sim, agent = self.env.sim, self.env.sim.articulated_agent
        if not sim.grasp_mgr.is_grasped:  # phase 1: grasp once
            obj_id, obj = target(self.env)
            if dist2d(agent.base_pos, obj) >= self.reach:
                return None, False  # out of reach: stuck, like MiniGrid's pickup when not adjacent
            sim.grasp_mgr.snap_to_obj(obj_id)
            return noop_action(), False
        # phase 2: holding it, bring the end effector to the resting position with the arm controller
        ee, jac = ee_jacobian(agent)
        err = np.asarray(self.env.task.desired_resting) - ee
        if np.linalg.norm(err) < REST_TOL:
            return None, True
        dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-2 * np.eye(3), err)  # damped least squares
        return arm_action(dq / max(ARM_STEP, np.abs(dq).max())), False  # largest joint moves <= ARM_STEP


def plan_to_options(plan, opts):
    out = []
    for step in plan.split(","):
        step = step.strip().lower()
        if "navigate" in step or "go to" in step or "move" in step:
            out.append(opts.navigate)
        elif "pick" in step:
            out.append(opts.pick)
        else:
            out.append(lambda: (None, False))  # unparsable step: no-op, stops the plan
    return out


def execute(plan_options):
    """Same composition rule as MiniGrid's execute_plan: the first option that acts wins. Returns (its action,
    that option), or (None, None) if no option acted (the step is then a no-op)."""
    for option in plan_options:
        action, terminated = option()
        if action is not None:
            return action, option
        if not terminated:
            break
    return None, None


def run_episode(env, mode, opts, cache, rng, verbose=False):
    """Runs the already-reset episode to the end. The description is read before the step, the trace after.
    A pick that has started acting keeps control until it stops acting (arm at rest, or it cannot go on);
    only then is a new plan chosen (call-and-return), so the teacher cannot interrupt it halfway."""
    ret, t, prev, running = 0.0, 0, None, None
    while not env.episode_over:
        text = describe(env, opts.reach)
        action, plan = None, "(pick running, no new plan)"
        if running is not None:
            action, _ = running()
            if action is None:
                running = None  # pick finished: back to choosing plans
        if action is None:
            if mode == "scripted":
                plan = SCRIPTED_PLAN
            else:
                plans, probs = zip(*cache[text]["probs"].items())
                plan = plans[rng.choice(len(plans), p=np.array(probs) / sum(probs))]
            action, chosen = execute(plan_to_options(plan, opts))
            running = chosen if chosen == opts.pick else None  # bound methods: == not `is`
        env.step(action or noop_action())
        metrics = env.get_metrics()
        ret += float(metrics.get("pick_reward", 0.0))
        t += 1
        if verbose and (t <= 3 or t % 10 == 0 or text != prev or env.episode_over):
            _, obj = target(env)
            print(f"  t={t:3d} {text!r:46s} plan={plan!r:42s} dist={dist2d(env.sim.articulated_agent.base_pos, obj):.2f}"
                  f" now holding={env.sim.grasp_mgr.is_grasped} ee_to_rest={metrics.get('ee_to_rest_distance', -1):.3f}"
                  f" pick_success={metrics.get('pick_success')}", flush=True)
        prev = text
        if metrics.get("pick_success"):
            break  # end_on_success: habitat.Env does not apply it (only habitat's RL env wrapper does)
    metrics = env.get_metrics()
    print(f"  end t={t}: " + " ".join(f"{k}={metrics.get(k)}" for k in END_KEYS)
          + f" holding={env.sim.grasp_mgr.is_grasped}", flush=True)
    return bool(metrics.get("pick_success", False)), t, ret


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


def body(sim, obj_id, link_id):
    """Readable name of one side of a contact."""
    robot = sim.articulated_agent.sim_obj
    try:
        if obj_id == -1:  # habitat-sim's id for the static stage (walls, floor, fixed furniture)
            return "stage"
        if obj_id == robot.object_id:
            return f"ROBOT[{robot.get_link_name(link_id) if link_id >= 0 else 'base'}]"
        ro = sim.get_rigid_object_manager().get_object_by_id(obj_id)
        if ro is not None:
            return ro.handle
        ao = sim.get_articulated_object_manager().get_object_by_id(obj_id)
        if ao is not None:
            return f"{ao.handle}[{ao.get_link_name(link_id) if link_id >= 0 else 'base'}]"
    except Exception as e:  # a failed name lookup must not hide the force numbers
        return f"id{obj_id}/link{link_id} ({type(e).__name__})"
    return f"id{obj_id}/link{link_id}"


def top_contacts(sim, n=3):
    contacts = sorted(sim.get_physics_contact_points(), key=lambda c: -abs(c.normal_force))[:n]
    return [f"{body(sim, c.object_id_a, c.link_id_a)} | {body(sim, c.object_id_b, c.link_id_b)}"
            f"  N={abs(c.normal_force):.3g} distance={getattr(c, 'contact_distance', float('nan')):.3f}"
            for c in contacts]


def force_line(metrics):
    force = metrics.get("articulated_agent_force") or {}
    return (f"force instant={force.get('instant', float('nan')):.3g} accum={force.get('accum', float('nan')):.3g}"
            f" force_terminate={metrics.get('force_terminate')} robot_collisions={metrics.get('robot_collisions')}")


def diagnose(env, episodes, args):
    """Replay one fixed evaluation episode from its exact reset, several ways, logging each step. Before each
    variant the episode that precedes it in the evaluation order is reset first, so the scene is reloaded (or
    not) exactly as in the evaluation; the start is compared with the check run's."""
    index = [str(ep.episode_id) for ep in episodes].index(args.episode_id)  # ValueError: not in the eval set
    ep, seed = episodes[index], args.seed * 100_000 + index
    if index > 0:
        before, before_seed = episodes[index - 1], seed - 1
    else:  # first in the evaluation: the scene was freshly loaded, so load another scene first
        before, before_seed = next(e for e in env.episodes if e.scene_id != ep.scene_id), seed
    check_csv = REPO / "results" / "habitat" / "navpick_check_episodes.csv"
    ref = None
    if check_csv.exists():
        with check_csv.open() as f:
            ref = next((float(r["start_dist_m"]) for r in csv.DictReader(f) if r["episode_id"] == str(ep.episode_id)), None)
    variants = [("as in the smoke test: 0.25 m per step, turn to the waypoint", Options(env, args.reach, 0.25)),
                ("no turning: 0.25 m per step, keep the spawn heading", Options(env, args.reach, 0.25, turn=False)),
                ("small steps: 0.083 m per step (base_velocity's maximum), turn", Options(env, args.reach, 10 / 120)),
                ("standing still: no-op only", None)]
    print(f"episode {ep.episode_id} ({scene_name(ep)}), evaluation index {index}, reset seed {seed}")
    for name, opts in variants:
        reset_fixed(env, before, before_seed)
        reset_fixed(env, ep, seed)
        agent, (_, obj) = env.sim.articulated_agent, target(env)
        start = round(dist2d(agent.base_pos, obj), 2)
        ref = start if ref is None else ref  # no check run on disk: compare the variants with the first one
        print(f"== {name}\n  reset: base {np.round(np.array(agent.base_pos), 3)} yaw {math.degrees(agent.base_rot):.1f} deg,"
              f" object {np.round(obj, 3)}, 2D distance {start:.2f} m"
              f" ({'SAME' if abs(start - ref) < 0.011 else 'DIFFERENT'} start as the evaluation, {ref:.2f} m);"
              f" {force_line(env.get_metrics())}")
        for line in top_contacts(env.sim):
            print(f"    contact {line}")
        for t in range(1, args.diag_steps + 1):
            pos0, yaw0 = np.array(agent.base_pos), agent.base_rot
            action = noop_action() if opts is None else execute(plan_to_options(SCRIPTED_PLAN, opts))[0]
            pos1, yaw1 = np.array(agent.base_pos), agent.base_rot  # the option's teleport, before physics
            env.step(action or noop_action())
            pos2, yaw2 = np.array(agent.base_pos), agent.base_rot  # after the physics step
            print(f"  t={t}: base {np.round(pos0[[0, 2]], 3)} -> {np.round(pos1[[0, 2]], 3)} (moved {dist2d(pos0, pos1):.3f} m,"
                  f" height {pos0[1]:.3f} -> {pos1[1]:.3f}), yaw {math.degrees(yaw0):.1f} -> {math.degrees(yaw1):.1f} deg"
                  f" (turned {(math.degrees(yaw1 - yaw0) + 180) % 360 - 180:+.1f}); after physics: moved {dist2d(pos1, pos2):.3f} m,"
                  f" yaw {math.degrees(yaw2):.1f}; {force_line(env.get_metrics())}")
            for line in top_contacts(env.sim):
                print(f"    contact {line}")
            if env.episode_over:
                print(f"  episode over at t={t}")
                break
    print("DIAGNOSE DONE")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["check", "scripted", "teacher", "diagnose", "screen"], required=True)
    p.add_argument("--episode-id", default="35555", help="diagnose: the evaluation episode to replay")
    p.add_argument("--diag-steps", type=int, default=6, help="diagnose: steps per variant")
    p.add_argument("--episodes", type=int, default=50, help="size of the fixed evaluation set")
    p.add_argument("--smoke", type=int, default=5,
                   help="check: smoke-test the first episode of this many scenes that is not a frozen simulator fault")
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
        for text in (FAR, NEAR, HOLD, FAR_HOLD):  # KeyError here = cache missing a description
            print(f"teacher plans for {text!r}: {cache[text]['probs']}")
    episodes = select_episodes(env, args.episodes, args.seed)
    print(f"evaluation set: {len(episodes)} of {len(env.episodes)} dataset episodes,"
          f" {len({ep.scene_id for ep in episodes})} scenes", flush=True)
    if args.mode == "diagnose":
        return diagnose(env, episodes, args)
    faults = load_faults() if args.mode in ("check", "scripted", "teacher") else None
    if faults is not None:
        print(f"frozen simulator faults in the evaluation set: {sorted(faults & {str(e.episode_id) for e in episodes})}")

    start, rows, smoked = time.time(), [], set()
    for i, ep in enumerate(episodes):
        reset_fixed(env, ep, args.seed * 100_000 + i)
        _, obj = target(env)
        row = {"episode": i, "episode_id": ep.episode_id, "scene": scene_name(ep),
               "start_dist_m": round(dist2d(env.sim.articulated_agent.base_pos, obj), 2)}
        if faults is not None:
            row["sim_fault"] = int(str(ep.episode_id) in faults)
        if args.mode == "check":
            if i == 0:
                print("metrics:", sorted(env.get_metrics()))
            row.update(navmesh_check(env, args.reach))
            # a faulty episode is skipped: the next valid one in its scene (if any) is that scene's smoke test
            if not row["sim_fault"] and row["scene"] not in smoked and len(smoked) < args.smoke:
                smoked.add(row["scene"])
                print(f"smoke test, episode {i} ({row['scene']}):")
                success, steps, _ = run_episode(env, "scripted", opts, None, rng, verbose=True)
                row.update(smoke_success=int(success), smoke_steps=steps)
        elif args.mode == "screen":  # robot never moves: does the episode end anyway?
            t = 0
            while not env.episode_over:
                env.step(noop_action())
                t += 1
            metrics = env.get_metrics()
            row.update(noop_steps=t, force_terminate=bool(metrics.get("force_terminate")),
                       instant_force=(metrics.get("articulated_agent_force") or {}).get("instant"),
                       top_contact=(top_contacts(env.sim, 1) or [""])[0])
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
    if args.mode == "screen":
        bad = [r for r in rows if r["force_terminate"]]
        print(f"SCREEN: {len(bad)}/{len(rows)} evaluation episodes end by force_terminate with the robot standing still")
        for r in bad:
            print(f"  {r['episode_id']} ({r['scene']}) at step {r['noop_steps']}: {r['top_contact']}")
        early = [r["episode_id"] for r in bad if r["noop_steps"] <= EARLY_FAULT_STEPS and "ROBOT[" not in r["top_contact"]]
        print(f"EARLY FAULT CANDIDATES (force_terminate within {EARLY_FAULT_STEPS} steps, robot not in the contact):"
              f" {early}")
        return
    if args.mode == "check":
        passed = check_passed(rows, args.reach)
        print("CHECK PASSED" if passed else "CHECK FAILED: stopping before the evaluation", flush=True)
        sys.exit(0 if passed else 1)

    valid = [r for r in rows if not r["sim_fault"]]
    summary = {"mode": args.mode, "episodes": len(rows), "seed": args.seed,
               "success_rate": round(float(np.mean([r["success"] for r in rows])), 3),  # headline: all episodes
               "episodes_excl_sim_faults": len(valid),
               "success_rate_excl_sim_faults": round(float(np.mean([r["success"] for r in valid])), 3) if valid else None,
               "sim_faults": [r["episode_id"] for r in rows if r["sim_fault"]],
               "mean_steps": round(float(np.mean([r["steps"] for r in rows])), 1),
               "mean_return": round(float(np.mean([r["return"] for r in rows])), 3),
               "spawn_dist": args.spawn_dist, "reach": args.reach, "minutes": round((time.time() - start) / 60, 1)}
    with (out / f"navpick_{args.mode}_summary.json").open("w") as f:
        json.dump(summary, f, indent=1)
    print(f"SUMMARY {args.mode}: {summary}")


if __name__ == "__main__":
    main()
