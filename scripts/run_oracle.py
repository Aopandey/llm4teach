"""Phase 1 check: can the options solve every task when a perfect planner picks them?

Runs the scripted oracle planner on N seeds per task and reports success rate, mean return
and mean episode length. Also saves a filmstrip figure per task (memory view of the agent).

    .venv/Scripts/python.exe scripts/run_oracle.py --episodes 1000
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from llm4teach.envs import TASKS, make_env  # noqa: E402
from llm4teach.obs import ObsView  # noqa: E402
from llm4teach.options import execute_plan, oracle_plan  # noqa: E402
from llm4teach.text import describe  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def run_episode(task: str, seed: int, lava_passable: bool, record: bool = False, env_kwargs=None):
    env = make_env(task, **(env_kwargs or {}))
    obs, _ = env.reset(seed=seed)
    frames, captions = [], []
    ret, length, success, done = 0.0, 0, False, False
    while not done:
        view = ObsView(obs["image"])
        if record:
            frames.append(env.render_memory())
            captions.append(describe(view, task)[0])
        action = execute_plan(oracle_plan(view, task, lava_passable), view)
        obs, reward, terminated, truncated, info = env.step(action)
        ret += reward
        length += 1
        success = info["success"]
        done = terminated or truncated
    if record:
        frames.append(env.render_memory())
        captions.append("SUCCESS" if success else "FAILED")
    return ret, length, success, frames, captions


def filmstrip(task: str, frames, captions, path: Path, n: int = 6) -> None:
    idx = np.unique(np.linspace(0, len(frames) - 1, n).round().astype(int))
    fig, axes = plt.subplots(1, len(idx), figsize=(3.2 * len(idx), 3.9))
    for ax, i in zip(np.atleast_1d(axes), idx):
        ax.imshow(frames[i])
        ax.set_title(f"t={i}\n{captions[i]}", fontsize=7, wrap=True)
        ax.axis("off")
    fig.suptitle(f"{task}: scripted oracle over the 5 options (grey = never seen)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500)
    args = parser.parse_args()

    fig_dir = ROOT / "results" / "figures" / "phase1"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    repo_diverged = {"min_room": 20, "max_room": 20, "max_steps": 150}
    configs = [(t, False, None, "") for t in TASKS] + [
        ("LavaDoorKey", True, None, " (lava walkable, as in authors' skills)"),
        ("DivergedDoorKey", False, repo_diverged, " (repo config: 20x20 room, 150 steps)"),
    ]
    for task, lava_passable, env_kwargs, note in configs:
        stats = [run_episode(task, seed, lava_passable, env_kwargs=env_kwargs)[:3] for seed in range(args.episodes)]
        returns, lengths, successes = map(np.array, zip(*stats))
        label = task + note
        rows.append({
            "task": label,
            "episodes": args.episodes,
            "success_rate": round(float(successes.mean()), 4),
            "mean_return": round(float(returns.mean()), 4),
            "mean_length": round(float(lengths.mean()), 2),
        })
        print(f"{label:60s} success {successes.mean():6.1%}  return {returns.mean():.3f}  length {lengths.mean():6.1f}")
        if not note:
            _, _, _, frames, captions = run_episode(task, seed=0, lava_passable=False, record=True)
            filmstrip(task, frames, captions, fig_dir / f"oracle_{task}.png")

    out = ROOT / "results" / "phase1_oracle.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {out.relative_to(ROOT)} and figures in {fig_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
