"""Baseline "LLM solely": the LLM teacher acts on its own (no student, no learning).

Each step the action is sampled from pi_T(.|s), exactly like the authors' teacher evaluation.
Every LLM answer is cached in results/teacher_cache/<model>/<task>_<method>.json, so this run
also builds the cache that training will reuse.

    .venv/Scripts/python.exe scripts/eval_llm_solely.py --model Qwen/Qwen3-1.7B --episodes 500
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from llm4teach.envs import TASKS, make_env
from llm4teach.teacher import LLMTeacher
from llm4teach.teacher.llm import HFChatLLM
from llm4teach.text.describe import all_descriptions

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--tasks", nargs="*", default=list(TASKS))
    parser.add_argument("--method", default="sample", choices=["sample", "logits", "hard"])
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--n-samples", type=int, default=10)
    parser.add_argument("--load-in-4bit", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(0)
    llm = HFChatLLM(args.model, load_in_4bit=args.load_in_4bit)
    short = args.model.split("/")[-1]
    out = ROOT / "results" / f"llm_solely_{short}_{args.method}.csv"
    rows = []
    for task in args.tasks:
        cache = ROOT / "results" / "teacher_cache" / short / f"{task}_{args.method}.json"
        teacher = LLMTeacher(task, llm, method=args.method, n_samples=args.n_samples, cache_path=cache)
        for text, names, held in all_descriptions(task):  # fill the cache completely, so training never needs the LLM
            teacher.plan_distribution(text, {n: (0, 0) for n in names}, held)
        rng = np.random.default_rng(0)
        returns, lengths, successes = [], [], []
        start = time.time()
        for seed in range(args.episodes):
            env = make_env(task)
            obs, _ = env.reset(seed=seed)
            done, ret, t = False, 0.0, 0
            while not done:
                action = rng.choice(7, p=teacher(obs["image"]))
                obs, reward, terminated, truncated, info = env.step(int(action))
                ret, t, done = ret + reward, t + 1, terminated or truncated
            returns.append(ret)
            lengths.append(t)
            successes.append(info["success"])
        row = {
            "task": task, "model": short, "method": args.method, "episodes": args.episodes,
            "success_rate": round(float(np.mean(successes)), 4),
            "mean_return": round(float(np.mean(returns)), 4),
            "mean_length": round(float(np.mean(lengths)), 2),
            "unique_descriptions": len(teacher.cache), "llm_queries": teacher.llm_calls,
            "minutes": round((time.time() - start) / 60, 1),
        }
        rows.append(row)
        print(row, flush=True)
    if out.exists():  # keep earlier rows for tasks not re-run this time
        done = {r["task"] for r in rows}
        with out.open(newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["task"] not in done] + rows
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
