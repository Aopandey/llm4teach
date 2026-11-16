"""Collect on-policy experience, as in the authors' Game.collect + Buffer.

One iteration = at least `n_traj` episodes and at least `min_steps` transitions. For every step
we store the observation, action, its log-probability, the critic's value and (when a teacher is
given) the teacher's action distribution pi_T(.|s), so the distillation loss can be computed on
the student's own states (E_{s ~ pi_theta} in paper Eq. 2).

Returns are discounted Monte-Carlo returns, bootstrapped with V(s_T) when an episode is cut off
by the step limit. Advantage = return - value, normalised over the batch. (The authors' buffer
does exactly this; its GAE lambda argument is unused.)
"""

from __future__ import annotations

import numpy as np
import torch


def discounted_returns(rewards: list[float], gamma: float, bootstrap: float) -> list[float]:
    out, g = [], bootstrap
    for r in reversed(rewards):
        g = r + gamma * g
        out.append(g)
    return out[::-1]


@torch.no_grad()
def collect(env, model, teacher=None, n_traj: int = 10, min_steps: int = 256, gamma: float = 0.99) -> dict:
    obs_buf, act_buf, logp_buf, val_buf, ret_buf, teach_buf = [], [], [], [], [], []
    ep_returns, ep_success = [], []
    while len(ep_returns) < n_traj or len(obs_buf) < min_steps:
        obs, _ = env.reset()
        rewards, done = [], False
        while not done:
            image = obs["image"]
            dist, value = model(torch.as_tensor(image)[None])
            action = dist.sample()
            obs_buf.append(image)
            act_buf.append(action.item())
            logp_buf.append(dist.log_prob(action).item())
            val_buf.append(value.item())
            if teacher is not None:
                teach_buf.append(teacher(image))
            obs, reward, terminated, truncated, info = env.step(action.item())
            rewards.append(reward)
            done = terminated or truncated
        bootstrap = 0.0 if terminated else model(torch.as_tensor(obs["image"])[None])[1].item()
        ret_buf += discounted_returns(rewards, gamma, bootstrap)
        ep_returns.append(sum(rewards))
        ep_success.append(info["success"])

    returns = torch.tensor(ret_buf, dtype=torch.float32)
    values = torch.tensor(val_buf, dtype=torch.float32)
    adv = returns - values
    batch = {
        "obs": torch.as_tensor(np.stack(obs_buf)),
        "actions": torch.tensor(act_buf),
        "old_log_probs": torch.tensor(logp_buf),
        "old_values": values,
        "returns": returns,
        "advantages": (adv - adv.mean()) / (adv.std() + 1e-5),
    }
    if teacher is not None:
        batch["teacher_probs"] = torch.tensor(np.stack(teach_buf), dtype=torch.float32)
    stats = {"train_return": float(np.mean(ep_returns)), "train_success": float(np.mean(ep_success)),
             "episodes": len(ep_returns), "steps": len(obs_buf)}
    return batch, stats


@torch.no_grad()
def evaluate(env, model, episodes: int, rng: np.random.Generator) -> dict:
    """Paper protocol: random test seeds, actions sampled from the policy."""
    rets, lens, succ = [], [], []
    for _ in range(episodes):
        obs, _ = env.reset(seed=int(rng.integers(1_000_000)))
        done, ret, t = False, 0.0, 0
        while not done:
            action = model(torch.as_tensor(obs["image"])[None])[0].sample().item()
            obs, reward, terminated, truncated, info = env.step(action)
            ret, t, done = ret + reward, t + 1, terminated or truncated
        rets.append(ret)
        lens.append(t)
        succ.append(info["success"])
    return {"eval_return": float(np.mean(rets)), "eval_success": float(np.mean(succ)), "eval_length": float(np.mean(lens))}
