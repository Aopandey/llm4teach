#!/bin/bash
# Extension experiments: one training run per line of scripts/slurm/extension_runs.txt (87 runs, 5000 iterations each):
#   lines  1-36  teacher size (Qwen3-1.7B, 4B) + random no-LLM teacher, 4 DoorKey tasks x 3 seeds
#   lines 37-45  KeyCorridor generalization: baseline / hrl / llm4teach(8B) x 3 seeds
#   lines 46-81  confidence-weighted distillation (our improvement), 3 teacher sizes x 4 tasks x 3 seeds
#   lines 82-87  paper Fig. 4: hard vs logits instructions on DivergedDoorKey (soft = main grid)
# Submit from the repo root:  mkdir -p logs && sbatch scripts/slurm/grid_extensions.sbatch
#SBATCH --job-name=llm4teach-ext
#SBATCH --account=r.venkatesaramani
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --time=24:00:00
#SBATCH --array=0-86
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load python/3.13.5
source .venv/bin/activate

RUNS=${1:-scripts/slurm/extension_runs.txt}  # another run list can be passed: sbatch --array=0-N grid_extensions.sbatch <file>
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$RUNS")
echo "run $SLURM_ARRAY_TASK_ID: $ARGS"
python scripts/train.py $ARGS
