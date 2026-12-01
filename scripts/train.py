"""Train one student (paper Algorithm 1) and log learning curves.

    --method baseline   flat PPO from scratch                     ("Baseline RL")
    --method llm4teach  PPO + lambda_i * KL(pi_T || pi_theta)     (the paper's method)
    --method hrl        PPO whose actions are the options         ("Hierarchical RL")

    .venv/Scripts/python.exe scripts/train.py --task SimpleDoorKey --method llm4teach --teacher Qwen3-8B --iters 3000

Hyperparameters are the paper's Table 1. The LLM teacher is read from its cache
(results/teacher_cache/<teacher>/<task>_<teacher-method>.json), so no GPU/LLM is needed here.
Logs go to results/runs/<task>/<label>/seed<seed>/log.csv (one row per evaluation).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from llm4teach.envs import make_env
from llm4teach.options.hrl import OptionActions
from llm4teach.rl import distill, ppo
from llm4teach.rl.model import ActorCritic
from llm4teach.rl.rollout import collect, evaluate
from llm4teach.teacher import LLMTeacher

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> Path:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--method", required=True, choices=["baseline", "llm4teach", "hrl"])
    p.add_argument("--teacher", default="Qwen3-8B")
    p.add_argument("--teacher-method", default="sample", choices=["sample", "logits", "hard"])
    p.add_argument("--confidence-weighting", action="store_true",
                   help="our improvement: weight each state's KL by the teacher's confidence 1 - H(pi_T)/log|A|")
    p.add_argument("--iters", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lam0", type=float, default=10.0)
    p.add_argument("--lam-c", type=float, default=0.1)
    p.add_argument("--i1", type=int, default=1000)
    p.add_argument("--i2", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate (paper Table 1: 1e-3)")
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--label", default=None, help="run folder name (default: method[_teacher_teachermethod])")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    # 1 thread locally; under Slurm use the CPUs the job asked for (4 threads ~2.2x faster network updates)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    rng = np.random.default_rng(args.seed)
    env, eval_env = make_env(args.task), make_env(args.task)
    if args.method == "hrl":
        kc = args.task == "KeyCorridor"
        env, eval_env = OptionActions(env, drop_nearby=kc), OptionActions(eval_env, drop_nearby=kc)
    env.reset(seed=args.seed)  # later resets continue this RNG stream

    model = ActorCritic(env.observation_space["image"].shape, env.action_space.n)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-8)
    teacher = None
    if args.method == "llm4teach":
        cache_method = "sample" if args.teacher_method == "hard" else args.teacher_method  # hard = commit to one sampled plan
        cache = ROOT / "results" / "teacher_cache" / args.teacher / f"{args.task}_{cache_method}.json"
        if not cache.exists():
            raise SystemExit(f"no teacher cache at {cache}; run scripts/eval_llm_solely.py first")
        teacher = LLMTeacher(args.task, None, method=args.teacher_method, cache_path=cache, seed=args.seed)

    label = args.label or (args.method if teacher is None else f"llm4teach_{args.teacher}_{args.teacher_method}"
                                                               + ("_cw" if args.confidence_weighting else ""))
    out = ROOT / "results" / "runs" / args.task / label / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "log.csv").open("w", newline="")
    writer = None
    start, total_steps = time.time(), 0

    for it in range(args.iters):
        lam = distill.lambda_schedule(it, args.lam0, args.lam_c, args.i1, args.i2) if teacher else 0.0
        batch, stats = collect(env, model, teacher if lam > 0 else None)  # skip teacher calls once disconnected
        total_steps += stats["steps"]

        n = len(batch["actions"])
        for _ in range(3):  # epochs per iteration
            for idx in torch.randperm(n).split(128):  # minibatches
                dist, values = model(batch["obs"][idx])
                loss = ppo.ppo_loss(
                    dist.log_prob(batch["actions"][idx]), batch["old_log_probs"][idx], batch["advantages"][idx],
                    values, batch["old_values"][idx], batch["returns"][idx], dist.entropy(),
                )
                if lam > 0:
                    teacher_probs = batch["teacher_probs"][idx]
                    weights = None
                    if args.confidence_weighting:  # 1 when the teacher is certain, 0 when it is uniform over all actions
                        weights = 1 + torch.xlogy(teacher_probs, teacher_probs).sum(-1) / math.log(teacher_probs.shape[-1])
                    loss = loss + lam * distill.distill_loss(dist.logits, teacher_probs, weights)  # logits = log-probs
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()

        if it % args.eval_every == 0 or it == args.iters - 1:
            row = {"iteration": it, "env_steps": total_steps, "lambda": round(lam, 4), **stats,
                   **evaluate(eval_env, model, args.eval_episodes, rng), "minutes": round((time.time() - start) / 60, 2)}
            if writer is None:
                writer = csv.DictWriter(log, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            log.flush()
            print(f"[{args.task} {label} s{args.seed}] it {it:5d}  lam {lam:5.2f}  eval success {row['eval_success']:.2f}"
                  f"  return {row['eval_return']:.2f}  ({row['minutes']} min)", flush=True)

    log.close()
    torch.save(model.state_dict(), out / "model.pt")
    return out


if __name__ == "__main__":
    main()
