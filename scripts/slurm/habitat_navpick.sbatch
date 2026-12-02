#!/bin/bash
# Habitat Tier 1 (after habitat_install.sbatch passed): Nav&Pick probe, scripted-options check, and the
# Qwen3-8B teacher acting alone (answers pre-computed in results/teacher_cache/Qwen3-8B/NavPick_sample.json).
# Submit from the repo root:  mkdir -p logs && sbatch scripts/slurm/habitat_navpick.sbatch
# Results: results/habitat/navpick_{scripted,teacher}_{summary.json,episodes.csv}
#SBATCH --job-name=habitat-navpick
#SBATCH --account=r.venkatesaramani
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -eo pipefail  # no -u: conda's activation scripts read unset variables
REPO=$SLURM_SUBMIT_DIR
module load miniconda3/25.9.1
eval "$(conda shell.bash hook)"
conda activate /projects/privAI/pandey.av/envs/habitat
cd /projects/privAI/pandey.av/habitat-lab  # habitat-lab configs load data/... relative to here

echo "== probe"
python "$REPO/scripts/habitat_navpick.py" --mode probe
echo "== scripted options (upper bound, no LLM)"
python "$REPO/scripts/habitat_navpick.py" --mode scripted --episodes 50
echo "== Qwen3-8B teacher acting alone"
python "$REPO/scripts/habitat_navpick.py" --mode teacher --episodes 50
