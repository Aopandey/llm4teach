"""Turn every results/runs/<task>/<label>/seed<n>/log.csv into figures + one results table.

    .venv/Scripts/python.exe scripts/summarize.py            # works on partial results too

Outputs (results/summary/):
  final_performance.csv   per task x method: seeds, final eval success / return / episode length
                          (mean +- std over seeds of each seed's last 10 evaluations = last ~100
                          test episodes), and AUC = mean eval return over the first 5000 iterations
                          (sample efficiency: higher = learned sooner).
  fig3_main.png           paper Fig. 3 reproduction: LLM4Teach (8B) vs Hierarchical RL vs Baseline RL
  ext_teacher_size.png    teacher scale: 8B / 4B / 1.7B / random (no-LLM) teacher
  ext_confidence_*.png    our improvement: plain vs confidence-weighted distillation, per teacher size
  fig4_instructions.png   paper Fig. 4: soft (sampled) vs soft (logits) vs hard instructions
  keycorridor.png         generalization test
Curves: each seed's eval curve smoothed over 10 evaluations (100 iterations); line = mean over
seeds, band = +-1 std. Dashed grey line = the teacher acting alone; dotted line = teacher removed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DOORKEY = ["SimpleDoorKey", "ColoredDoorKey", "LavaDoorKey", "DivergedDoorKey"]

# Colour follows the method in every figure (palette validated for colour-vision deficiency;
# the light hues are below 3:1 contrast, so final_performance.csv is the accompanying table view).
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
}
FIGURES = [  # (file, title, tasks, method folders, x-axis limit, teacher acting alone)
    ("fig3_main", "Reproduction of paper Fig. 3", DOORKEY,
     ["llm4teach_Qwen3-8B_sample", "hrl", "baseline"], None, "Qwen3-8B"),
    ("ext_teacher_size", "Teacher scale: does a smaller LLM still help?", DOORKEY,
     ["llm4teach_Qwen3-8B_sample", "llm4teach_Qwen3-4B_sample", "llm4teach_Qwen3-1.7B_sample",
      "llm4teach_random_sample"], 5000, None),
    *[(f"ext_confidence_{m}", f"Confidence-weighted distillation, {m} teacher", DOORKEY,
       [f"llm4teach_{m}_sample", f"llm4teach_{m}_sample_cw"], 5000, m)
      for m in ("Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B")],
    ("fig4_instructions", "Paper Fig. 4: uncertainty-aware vs hard instructions", ["DivergedDoorKey"],
     ["llm4teach_Qwen3-8B_sample", "llm4teach_Qwen3-8B_logits", "llm4teach_Qwen3-8B_hard"], 5000, None),
    ("keycorridor", "Generalization: KeyCorridor (not in the paper)", ["KeyCorridor"],
     ["llm4teach_Qwen3-8B_sample", "hrl", "baseline"], 5000, "Qwen3-8B"),
]
TEACHER_OFF = 2000  # lambda_i reaches 0 (paper App. A.7)


def load(runs: Path) -> pd.DataFrame:
    frames = []
    for log in runs.glob("*/*/seed*/log.csv"):
        df = pd.read_csv(log)
        if len(df):
            df["task"], df["method"], df["seed"] = log.parts[-4], log.parts[-3], log.parts[-2]
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def final_table(data: pd.DataFrame) -> pd.DataFrame:
    per_seed = data.groupby(["task", "method", "seed"]).apply(lambda d: pd.Series({
        "last_iteration": d["iteration"].max(),
        "success": d.tail(10)["eval_success"].mean(),
        "return": d.tail(10)["eval_return"].mean(),
        "length": d.tail(10)["eval_length"].mean(),
        "auc_return_5k": d[d["iteration"] < 5000]["eval_return"].mean(),
    }), include_groups=False).reset_index()
    out = per_seed.groupby(["task", "method"]).agg(
        seeds=("seed", "count"), last_iteration=("last_iteration", "min"),
        success_mean=("success", "mean"), success_std=("success", "std"),
        return_mean=("return", "mean"), return_std=("return", "std"),
        length_mean=("length", "mean"), auc_return_5k=("auc_return_5k", "mean"),
    ).reset_index()
    return out.round(3)


def llm_alone(model: str, task: str, metric: str) -> float | None:
    path = ROOT / "results" / f"llm_solely_{model}_sample.csv"
    if not path.exists():
        return None
    row = pd.read_csv(path).query("task == @task")
    return float(row[{"eval_return": "mean_return", "eval_success": "success_rate"}[metric]].iloc[0]) if len(row) else None


def figure(data, name, title, tasks, methods, xmax, alone, out: Path) -> bool:
    present = [m for m in methods if not data.query("method == @m").empty]
    if not present:
        return False
    fig, axes = plt.subplots(2, len(tasks), figsize=(max(3.6 * len(tasks) + 0.6, 9.0), 6.0), squeeze=False,
                             sharex="col", facecolor=SURFACE)
    for col, task in enumerate(tasks):
        for row, (metric, ylabel) in enumerate([("eval_return", "Mean return"), ("eval_success", "Success rate")]):
            ax = axes[row][col]
            ax.set_facecolor(SURFACE)
            for m in present:
                d = data.query("task == @task and method == @m")
                if d.empty:
                    continue
                if xmax:
                    d = d[d["iteration"] <= xmax]
                curves = d.pivot_table(index="iteration", columns="seed", values=metric)
                curves = curves.rolling(10, min_periods=1).mean()
                mean, std = curves.mean(axis=1), curves.std(axis=1).fillna(0)
                label, color, style = METHODS[m]
                ax.plot(mean.index, mean, color=color, linestyle=style, linewidth=1.6,
                        label=f"{label} (n={curves.shape[1]})")
                ax.fill_between(mean.index, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)
            level = llm_alone(alone, task, metric) if alone else None
            if level is not None:
                ax.axhline(level, color=INK_2, linestyle=(0, (4, 3)), linewidth=1.2,
                           label=f"{alone} teacher acting alone")
            if any(m.startswith("llm4teach") for m in present):
                ax.axvline(TEACHER_OFF, color=INK_2, linestyle=":", linewidth=1, alpha=0.7)
            ax.set_ylim(-0.03, 1.03)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}k" if x else "0"))
            ax.grid(color=GRID, linewidth=0.8)
            ax.tick_params(colors=INK_2, labelsize=8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(GRID)
            if row == 0:
                ax.set_title(task, color=INK, fontsize=10)
            else:
                ax.set_xlabel("Training iteration", color=INK_2, fontsize=9)
            if col == 0:
                ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    handles, labels = {}, {}
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab.split(" (n=")[0], h)
            labels.setdefault(lab.split(" (n=")[0], lab)
    fig.legend(list(handles.values()), list(labels.values()), loc="upper center", ncol=min(4, len(handles)),
               frameon=False, fontsize=8.5, labelcolor=INK, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(title, color=INK, fontsize=12, y=0.995)
    fig.text(0.5, 0.005, "Mean over seeds, band = ±1 std, curves smoothed over 100 iterations. "
             "Dotted line: teacher removed (iteration 2000).", ha="center", color=INK_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    fig.savefig(out / f"{name}.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=str(ROOT / "results" / "runs"))
    p.add_argument("--out", default=str(ROOT / "results" / "summary"))
    args = p.parse_args()
    data = load(Path(args.runs))
    if data.empty:
        raise SystemExit(f"no log.csv files under {args.runs}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = final_table(data)
    table.to_csv(out / "final_performance.csv", index=False)
    print(table.to_string(index=False))
    made = [name for name, *rest in FIGURES if figure(data, name, *rest, out)]
    print(f"\nwrote final_performance.csv and {len(made)} figures to {out}: {', '.join(made)}")


if __name__ == "__main__":
    main()
