"""Turn results/runs/<task>/<label>/seed<n>/log.csv into figures + tables for the talk.

    .venv/Scripts/python.exe scripts/summarize.py                    # completed runs only
    .venv/Scripts/python.exe scripts/summarize.py --include-partial  # preview while jobs still run

A run counts as complete when train.py saved model.pt at the very end (or a DONE marker was made
from it on the cluster). Partial runs are excluded unless --include-partial is given.

Methods use very different numbers of environment steps per iteration (a failing agent plays full
150-step episodes), so every comparison is made on ENVIRONMENT STEPS at a MATCHED BUDGET:
budget = the smallest total env steps reached by any included run in that comparison and task.

Outputs (results/summary/):
  comparisons.csv        per comparison x task x method, at two matched budgets (budget_kind):
                         full_run = smallest total env steps of any included run;
                         end_of_guidance = fewest env steps any teacher-guided run had used when its
                         teacher was removed (iteration 2000) - every method is cut there, so methods
                         are compared before the post-removal collapse:
                         success / return at budget (mean +- std over seeds of each seed's last 10
                         evaluations before the budget), env steps to 80% success (median over seeds;
                         seeds that never get there are counted), AUC = mean smoothed success over [0, budget]
  final_performance.csv  each method's own full run (Table-3 style), with its env-step budget shown
  <figure>.png           return / success vs env steps, mean over seeds, band = +-1 std
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DOORKEY = ["SimpleDoorKey", "ColoredDoorKey", "LavaDoorKey", "DivergedDoorKey"]
SMOOTH = 10        # evaluations (= 100 iterations, ~100 test episodes) in the rolling mean
THRESHOLD = 0.8    # success level for "env steps to 80% success"
GRID_POINTS = 200

# Colour follows the method in every figure (palette validated for colour-vision deficiency;
# light hues are below 3:1 contrast, so the CSV tables are the accompanying table view).
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, RED, GREEN, GREY = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#e34948", "#008300", "#8a8984")
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
METHODS = {  # run folder -> (legend name, colour, line style)
    "llm4teach_Qwen3-8B_sample": ("LLM4Teach, Qwen3-8B teacher", BLUE, "-"),
    "hrl": ("Hierarchical RL", ORANGE, "-"),
    "baseline": ("Baseline RL (PPO)", AQUA, "-"),
    "llm4teach_Qwen3-4B_sample": ("LLM4Teach, Qwen3-4B teacher", YELLOW, "-"),
    "llm4teach_Qwen3-1.7B_sample": ("LLM4Teach, Qwen3-1.7B teacher", MAGENTA, "-"),
    "llm4teach_random_sample": ("Random teacher (no LLM)", GREY, "-"),
    "llm4teach_Qwen3-8B_hard": ("Hard instructions (8B)", RED, "--"),
    "llm4teach_Qwen3-8B_logits": ("Soft, from logits (8B)", GREEN, ":"),
    **{f"llm4teach_{m}_sample_cw": (f"+ confidence weighting ({m})", c, "--")
       for m, c in [("Qwen3-8B", BLUE), ("Qwen3-4B", YELLOW), ("Qwen3-1.7B", MAGENTA)]},
    # collapse diagnostic: same method (LLM4Teach, 8B), so same hue; the variant is the line style
    "diag_never_remove": ("Teacher never removed", BLUE, "--"),
    "diag_code_schedule": ("Authors' code schedule (teacher off at 3000)", BLUE, ":"),
    "diag_lr3e-4": ("Learning rate 3e-4 (paper: 1e-3)", BLUE, "-."),
    # main grid re-run at learning rate 3e-4 (same methods, same colours)
    "llm4teach_Qwen3-8B_sample_lr3e-4": ("LLM4Teach, Qwen3-8B teacher", BLUE, "-"),
    "hrl_lr3e-4": ("Hierarchical RL", ORANGE, "-"),
    "baseline_lr3e-4": ("Baseline RL (PPO)", AQUA, "-"),
}
COMPARISONS = [  # (name, title, tasks, method folders, teacher acting alone)
    ("fig3_main", "Reproduction of paper Fig. 3", DOORKEY,
     ["llm4teach_Qwen3-8B_sample", "hrl", "baseline"], "Qwen3-8B"),
    ("ext_teacher_size", "Teacher scale: does a smaller LLM still help?", DOORKEY,
     ["llm4teach_Qwen3-8B_sample", "llm4teach_Qwen3-4B_sample", "llm4teach_Qwen3-1.7B_sample",
      "llm4teach_random_sample"], None),
    *[(f"ext_confidence_{m}", f"Confidence-weighted distillation, {m} teacher", DOORKEY,
       [f"llm4teach_{m}_sample", f"llm4teach_{m}_sample_cw"], m)
      for m in ("Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B")],
    ("fig4_instructions", "Paper Fig. 4: uncertainty-aware vs hard instructions", ["DivergedDoorKey"],
     ["llm4teach_Qwen3-8B_sample", "llm4teach_Qwen3-8B_logits", "llm4teach_Qwen3-8B_hard"], None),
    ("keycorridor", "Generalization: KeyCorridor (not in the paper)", ["KeyCorridor"],
     ["llm4teach_Qwen3-8B_sample", "hrl", "baseline"], "Qwen3-8B"),
    ("collapse_diagnostic", "Why the student collapses after the teacher is removed (LLM4Teach, Qwen3-8B)",
     ["DivergedDoorKey", "LavaDoorKey"],
     ["llm4teach_Qwen3-8B_sample", "diag_never_remove", "diag_code_schedule", "diag_lr3e-4"], "Qwen3-8B"),
    ("fig3_lr3e-4", "Reproduction of paper Fig. 3 at learning rate 3e-4 (all methods)", DOORKEY,
     ["llm4teach_Qwen3-8B_sample_lr3e-4", "hrl_lr3e-4", "baseline_lr3e-4"], "Qwen3-8B"),
]
TEACHER_OFF_ITER = 2000  # lambda_i reaches 0 (paper App. A.7)


def load(runs: Path) -> pd.DataFrame:
    frames = []
    for log in runs.glob("*/*/seed*/log.csv"):
        df = pd.read_csv(log)
        if len(df):
            run = log.parent
            df["task"], df["method"], df["seed"] = run.parts[-3], run.parts[-2], run.parts[-1]
            df["complete"] = (run / "model.pt").exists() or (run / "DONE").exists()
            df["smooth_success"] = df["eval_success"].rolling(SMOOTH, min_periods=1).mean()
            df["smooth_return"] = df["eval_return"].rolling(SMOOTH, min_periods=1).mean()
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def seeds_of(data: pd.DataFrame, task: str, method: str) -> list[pd.DataFrame]:
    return [g.sort_values("env_steps") for _, g in data.query("task == @task and method == @method").groupby("seed")]


def budget(data: pd.DataFrame, task: str, methods: list[str]) -> int | None:
    """Matched budget: the fewest total env steps reached by any run in this comparison."""
    ends = [s["env_steps"].max() for m in methods for s in seeds_of(data, task, m)]
    return int(min(ends)) if ends else None


def at_budget(runs: list[pd.DataFrame], b: int) -> dict:
    success, ret, reach, auc = [], [], [], []
    grid = np.linspace(0, b, GRID_POINTS)
    for s in runs:
        before = s[s["env_steps"] <= b]
        success.append(before.tail(SMOOTH)["eval_success"].mean())
        ret.append(before.tail(SMOOTH)["eval_return"].mean())
        hit = before[before["smooth_success"] >= THRESHOLD]
        reach.append(hit["env_steps"].iloc[0] if len(hit) else np.nan)
        auc.append(np.interp(grid, s["env_steps"], s["smooth_success"]).mean())
    reached = [r for r in reach if not np.isnan(r)]
    return {
        "seeds": len(runs), "budget_env_steps": b,
        "success_mean": np.mean(success), "success_std": np.std(success, ddof=1) if len(runs) > 1 else 0.0,
        "return_mean": np.mean(ret), "return_std": np.std(ret, ddof=1) if len(runs) > 1 else 0.0,
        "env_steps_to_80pct_median": np.median(reached) if reached else np.nan,
        "seeds_reaching_80pct": len(reached),
        "auc_success": np.mean(auc),
    }


def guidance_budget(data: pd.DataFrame, task: str, methods: list[str]) -> int | None:
    """End of guidance: the fewest env steps any teacher-guided run had used when its teacher was removed."""
    ends = [s.loc[s["iteration"] >= TEACHER_OFF_ITER, "env_steps"].min()
            for m in methods if m.startswith("llm4teach") for s in seeds_of(data, task, m)]
    ends = [e for e in ends if not np.isnan(e)]
    return int(min(ends)) if ends else None


def comparison_table(data: pd.DataFrame) -> pd.DataFrame:
    """Each comparison at two matched budgets: the full run, and the end of the teacher-guidance phase."""
    rows = []
    for name, _title, tasks, methods, _alone in COMPARISONS:
        for task in tasks:
            for kind, b in [("full_run", budget(data, task, methods)),
                            ("end_of_guidance", guidance_budget(data, task, methods))]:
                for m in methods:
                    runs = seeds_of(data, task, m)
                    if runs and b:
                        rows.append({"comparison": name, "budget_kind": kind, "task": task, "method": m,
                                     **at_budget(runs, b)})
    return pd.DataFrame(rows).round(3)


def final_table(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (task, m), g in data.groupby(["task", "method"]):
        runs = seeds_of(data, task, m)
        rows.append({"task": task, "method": m, "last_iteration": int(g["iteration"].max()),
                     "length_mean": np.mean([s.tail(SMOOTH)["eval_length"].mean() for s in runs]),
                     **at_budget(runs, int(min(s["env_steps"].max() for s in runs)))})
    return pd.DataFrame(rows).round(3)


def llm_alone(model: str, task: str, metric: str) -> float | None:
    path = ROOT / "results" / f"llm_solely_{model}_sample.csv"
    if not path.exists():
        return None
    row = pd.read_csv(path).query("task == @task")
    col = {"smooth_return": "mean_return", "smooth_success": "success_rate"}[metric]
    return float(row[col].iloc[0]) if len(row) else None


def figure(data, name, title, tasks, methods, alone, out: Path) -> bool:
    present = [m for m in methods if not data.query("method == @m and task in @tasks").empty]
    tasks = [t for t in tasks if budget(data, t, present)]  # no empty panels
    if not tasks:
        return False
    fig, axes = plt.subplots(2, len(tasks), figsize=(max(3.6 * len(tasks) + 0.6, 9.0), 6.0), squeeze=False,
                             facecolor=SURFACE)
    for col, task in enumerate(tasks):
        b = budget(data, task, present)
        for row, (metric, ylabel) in enumerate([("smooth_return", "Mean return"), ("smooth_success", "Success rate")]):
            ax = axes[row][col]
            ax.set_facecolor(SURFACE)
            off_marked = False
            for m in present:
                runs = seeds_of(data, task, m)
                if not runs or not b:
                    continue
                grid = np.linspace(0, b, GRID_POINTS)
                curves = np.array([np.interp(grid, s["env_steps"], s[metric]) for s in runs])
                mean, std = curves.mean(0), curves.std(0)
                label, color, style = METHODS[m]
                ax.plot(grid, mean, color=color, linestyle=style, linewidth=1.6, label=label)
                ax.fill_between(grid, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)
                if m.startswith("llm4teach") and not off_marked:  # where the first teacher-guided method drops its teacher
                    off = [s.loc[s["iteration"] >= TEACHER_OFF_ITER, "env_steps"].min() for s in runs]
                    off = [x for x in off if not np.isnan(x)]
                    if off and np.mean(off) <= b:
                        ax.axvline(np.mean(off), color=INK_2, linestyle=":", linewidth=1, alpha=0.7)
                    off_marked = True
            level = llm_alone(alone, task, metric) if alone else None
            if level is not None:
                ax.axhline(level, color=INK_2, linestyle=(0, (4, 3)), linewidth=1.2, label=f"{alone} teacher acting alone")
            ax.set_ylim(-0.03, 1.03)
            if b:
                ax.set_xlim(0, b)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1e6:g}M" if x else "0"))
            ax.grid(color=GRID, linewidth=0.8)
            ax.tick_params(colors=INK_2, labelsize=8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(GRID)
            if row == 0:
                ax.set_title(f"{task}\n(matched budget {b / 1e6:.2f}M env steps)" if b else task, color=INK, fontsize=9.5)
            else:
                ax.set_xlabel("Environment steps", color=INK_2, fontsize=9)
            if col == 0:
                ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    handles = {}
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    fig.legend(list(handles.values()), list(handles), loc="upper center",
               ncol=min(4 if len(tasks) >= 3 else 2, len(handles)), frameon=False, fontsize=8.5, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(title, color=INK, fontsize=12, y=0.995)
    fig.text(0.5, 0.005, "Completed runs only (seeds per panel: comparisons.csv). Mean over seeds, band = ±1 std, "
             "each seed smoothed over 10 evaluations.\nDotted line: teacher removed (iteration 2000).",
             ha="center", color=INK_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 0.9))
    fig.savefig(out / f"{name}.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=str(ROOT / "results" / "runs"))
    p.add_argument("--out", default=str(ROOT / "results" / "summary"))
    p.add_argument("--include-partial", action="store_true", help="preview: also use runs that have not finished")
    args = p.parse_args()
    data = load(Path(args.runs))
    if data.empty:
        raise SystemExit(f"no log.csv files under {args.runs}")
    partial = data.loc[~data["complete"], ["task", "method", "seed"]].drop_duplicates()
    if len(partial):
        print(f"{len(partial)} unfinished run(s) {'INCLUDED (preview)' if args.include_partial else 'excluded'}:")
        print(partial.to_string(index=False))
    if not args.include_partial:
        data = data[data["complete"]]
        if data.empty:
            raise SystemExit("no completed runs yet (use --include-partial for a preview)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    comparison_table(data).to_csv(out / "comparisons.csv", index=False)
    final_table(data).to_csv(out / "final_performance.csv", index=False)
    made = [c[0] for c in COMPARISONS if figure(data, *c, out)]
    print(f"\nwrote comparisons.csv, final_performance.csv and {len(made)} figures to {out}")


if __name__ == "__main__":
    main()
