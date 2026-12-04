"""Paper Table 3 side by side: our lr 1e-3 grid, our lr 3e-4 re-run, and the published numbers.

    .venv/Scripts/python.exe scripts/table3_lr.py

Our two grids are compared at a MATCHED env-step budget per task: the fewest total env steps reached by
any of that task's 18 runs (3 methods x 2 learning rates x 3 seeds). Each seed is scored on its last 10
evaluations before the budget (summarize.at_budget); cells are mean +- std over the 3 seeds.
The end-of-run block is each run's own last 10 evaluations at the end of its training (lr 1e-3 grid:
10k iterations on SimpleDoorKey, 20k on the other three; lr 3e-4 re-run: 10k on all four), the closest
thing we have to the paper's "asymptotic" numbers; it is not budget-matched and is only there for the
paper comparison.
Writes results/summary/table3_lr.csv and results/summary/table3_lr.md.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("summarize", ROOT / "scripts" / "summarize.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

METHODS = [("llm4teach_Qwen3-8B_sample", "LLM4Teach (Qwen3-8B)"), ("hrl", "Hierarchical RL"), ("baseline", "Baseline PPO")]
LRS = [("1e-3", ""), ("3e-4", "_lr3e-4")]  # learning rate -> run-folder suffix
PAPER = {  # paper Table 3 (page 12): avg episode length, avg return, success %
    "SimpleDoorKey": {"llm4teach_Qwen3-8B_sample": (30.49, 0.81, 96.4), "hrl": (49.83, 0.70, 96.0), "baseline": (143.99, 0.05, 10.1)},
    "ColoredDoorKey": {"llm4teach_Qwen3-8B_sample": (36.27, 0.78, 94.0), "hrl": (42.69, 0.74, 95.8), "baseline": (145.84, 0.03, 6.6)},
    "LavaDoorKey": {"llm4teach_Qwen3-8B_sample": (36.84, 0.75, 90.9), "hrl": (43.05, 0.63, 85.1), "baseline": (149.61, 0.00, 5.0)},
    "DivergedDoorKey": {"llm4teach_Qwen3-8B_sample": (30.65, 0.53, 93.1), "hrl": (27.21, 0.59, 98.0), "baseline": (59.63, 0.01, 1.9)},
}
TASK_NOTE = {"LavaDoorKey": " ‡", "DivergedDoorKey": " †"}


def score(runs, b):
    """summarize.at_budget plus mean episode length over the same last 10 evaluations."""
    r = S.at_budget(runs, b)
    r["length_mean"] = np.mean([s[s["env_steps"] <= b].tail(S.SMOOTH)["eval_length"].mean() for s in runs])
    return r


def end_score(runs):
    """Each seed's own last 10 evaluations (its final 100 iterations), whatever env steps it used to get there."""
    tails = [s.tail(S.SMOOTH) for s in runs]
    out = {"seeds": len(runs), "iterations": int(max(s["iteration"].max() for s in runs)) + 1,
           "env_steps_min": min(s["env_steps"].max() for s in runs),
           "env_steps_max": max(s["env_steps"].max() for s in runs)}
    for col, key in (("eval_success", "success"), ("eval_return", "return"), ("eval_length", "length")):
        per_seed = [t[col].mean() for t in tails]
        out[f"{key}_mean"], out[f"{key}_std"] = np.mean(per_seed), np.std(per_seed, ddof=1)
    return out


def removal(runs):
    """Per seed: success just before the teacher is removed, the worst smoothed success after it, and at the end."""
    out = []
    for s in runs:
        before, after = s[s["iteration"] < S.TEACHER_OFF_ITER], s[s["iteration"] >= S.TEACHER_OFF_ITER]
        out.append((before.tail(S.SMOOTH)["eval_success"].mean(), after["smooth_success"].min(),
                    s.tail(S.SMOOTH)["eval_success"].mean()))
    return out


def pct(m, sd=None):
    return f"{100 * m:.0f}%" if sd is None else f"{100 * m:.0f} ± {100 * sd:.0f}%"


def main():
    data = S.load(ROOT / "results" / "runs")
    data = data[data["complete"]]
    rows, budget_md, end_md, removal_md = [], [], [], []
    for task in S.DOORKEY:
        folders = [m + suf for m, _ in METHODS for _, suf in LRS]
        assert all(len(S.seeds_of(data, task, f)) == 3 for f in folders), f"{task}: expected 3 completed seeds per run folder"
        b = S.budget(data, task, folders)
        for m, name in METHODS:
            plen, pret, psucc = PAPER[task][m]
            cells = {}
            for lr, suf in LRS:
                runs = S.seeds_of(data, task, m + suf)
                cells[lr] = (score(runs, b), end_score(runs))
                for kind, r in zip(("matched_budget", "end_of_run"), cells[lr]):
                    rows.append({"task": task, "method": m, "lr": lr, "budget_kind": kind, **r,
                                 "paper_success": psucc / 100, "paper_return": pret, "paper_length": plen})
            (m1, e1), (m3, e3) = cells["1e-3"], cells["3e-4"]
            label = f"{task}{TASK_NOTE.get(task, '')}"
            budget_md.append(f"| {label} | {name} | {b / 1e6:.2f}M | {pct(m1['success_mean'], m1['success_std'])} | "
                             f"**{pct(m3['success_mean'], m3['success_std'])}** | {psucc:.1f}% | "
                             f"{m1['return_mean']:.2f} ± {m1['return_std']:.2f} | **{m3['return_mean']:.2f} ± {m3['return_std']:.2f}** | {pret:.2f} |")
            end_md.append(f"| {label} | {name} | " + " | ".join(
                f"{pct(e['success_mean'], e['success_std'])} / {e['return_mean']:.2f} / {e['length_mean']:.0f}"
                f" ({e['iterations'] // 1000}k it, {e['env_steps_min'] / 1e6:.1f}–{e['env_steps_max'] / 1e6:.1f}M)"
                for e in (e1, e3)) + f" | {psucc:.1f}% / {pret:.2f} / {plen:.0f} |")
        for lr, suf in LRS:
            seeds = removal(S.seeds_of(data, task, METHODS[0][0] + suf))
            removal_md.append(f"| {task} | {lr} | " + " | ".join(
                f"{pct(a)} → {pct(lo)} → {pct(z)}" for a, lo, z in seeds) + " |")
    out = ROOT / "results" / "summary"
    pd.DataFrame(rows).round(4).to_csv(out / "table3_lr.csv", index=False)
    (out / "table3_lr.md").write_text("\n".join([
        "# Table 3 side by side: lr 1e-3 (paper's rate) vs lr 3e-4 vs the paper",
        "",
        "Generated by `scripts/table3_lr.py` from completed runs only (3 seeds per cell).",
        "Training length: the lr 1e-3 grid ran 10k iterations on SimpleDoorKey and 20k on the other three tasks;",
        "the lr 3e-4 re-run ran 10k iterations on all four.",
        "",
        "## Our two grids at a matched env-step budget",
        "",
        "Budget per task = fewest total env steps reached by any of its 18 runs (3 methods × 2 rates × 3 seeds).",
        "Each seed is scored on its last 10 evaluations (100 test episodes) before the budget; mean ± std over seeds.",
        "The paper column is its asymptotic number, shown for reference; it is not at this budget.",
        "",
        "| Task | Method | Budget | Success 1e-3 | Success 3e-4 | Paper success | Return 1e-3 | Return 3e-4 | Paper return |",
        "|---|---|---|---|---|---|---|---|---|",
        *budget_md,
        "",
        "## End of each run, for comparison with the paper",
        "",
        "Not budget-matched: each seed's own last 10 evaluations (its final 100 iterations); brackets = training",
        "iterations and the env steps the seeds used (min–max). Success (mean ± std over seeds) / return / episode length.",
        "",
        "| Task | Method | Ours, lr 1e-3 | Ours, lr 3e-4 | Paper (Table 3) |",
        "|---|---|---|---|---|",
        *end_md,
        "",
        "## LLM4Teach after teacher removal (iteration 2000), per seed",
        "",
        "Success over the last 10 evaluations before removal → worst smoothed success after removal → last 10 evaluations.",
        "",
        "| Task | lr | Seed 0 | Seed 1 | Seed 2 |",
        "|---|---|---|---|---|",
        *removal_md,
        "",
        "## Differences from the paper's evaluation setup",
        "",
        "- **Teacher:** Qwen3-8B (ours) vs ChatGLM-turbo (paper, ~130B).",
        "- **Learning rate:** the paper's Table 1 uses 1e-3; the 3e-4 grid is our deviation (PLAN.md §14).",
        "- **Final numbers:** the paper's are asymptotic over 1000 test episodes with no seed variance; ours are 3 seeds × "
        "the last 10 evaluations (100 episodes per seed), sampled actions, random test seeds.",
        "- **Run length:** the lr 1e-3 grid follows the paper (10k iterations on SimpleDoorKey, 20k on the other three);"
        " the lr 3e-4 re-run stops every task at 10k, so on the three harder tasks its end-of-run numbers come from"
        " half as many iterations.",
        "- **x-axis:** the paper plots against iterations; we compare on environment steps because methods use very "
        "different numbers of steps per iteration.",
        "- † **DivergedDoorKey:** 10×10 room with a 60-step limit, inferred from Table 3 (the authors' repo uses 20×20, 150 steps).",
        "- ‡ **LavaDoorKey:** as in the authors' code, the teacher's and HRL's options treat lava as walkable, so even a"
        " perfect planner over them succeeds only 75.2% of the time (Phase 1 oracle). The LLM4Teach student acts with"
        " primitive actions and can learn to avoid lava.",
        "",
    ]), encoding="utf-8")
    print(f"wrote {out / 'table3_lr.csv'} and {out / 'table3_lr.md'}")


if __name__ == "__main__":
    main()
