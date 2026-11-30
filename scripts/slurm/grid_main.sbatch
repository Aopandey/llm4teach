#!/bin/bash
# Main experiment grid (paper Fig. 3 / Table 3): 4 tasks x {baseline, hrl, llm4teach(Qwen3-8B)} x 3 seeds = 36 runs,
# 4 CPUs each (measured: ~30% faster per iteration than 1 CPU; GPUs don't help this CPU-bound loop),
# all in parallel. Iterations follow the paper: 10k for SimpleDoorKey, 20k for the others.
# Submit from the repo root:  mkdir -p logs && sbatch scripts/slurm/grid_main.sbatch
# Each run writes results/runs/<task>/<method>/seed<n>/log.csv as it goes.
#SBATCH --job-name=llm4teach-grid
#SBATCH --account=r.venkatesaramani
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --time=40:00:00  # slowest run (20k failing iterations) measured at ~18 h on Explorer; short allows 48 h
#SBATCH --array=0-35
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load python/3.13.5
source .venv/bin/activate

TASKS=(SimpleDoorKey ColoredDoorKey LavaDoorKey DivergedDoorKey)
METHODS=(baseline hrl llm4teach)
i=$SLURM_ARRAY_TASK_ID
TASK=${TASKS[$((i / 9))]}
METHOD=${METHODS[$((i / 3 % 3))]}
SEED=$((i % 3))
ITERS=$([ "$TASK" = SimpleDoorKey ] && echo 10000 || echo 20000)

echo "run $i: $TASK $METHOD seed $SEED for $ITERS iterations"
python scripts/train.py --task "$TASK" --method "$METHOD" --teacher Qwen3-8B --seed "$SEED" --iters "$ITERS"
