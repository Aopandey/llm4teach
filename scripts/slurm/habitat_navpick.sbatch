#!/bin/bash
# Habitat Tier 1 (after habitat_install.sbatch passed): Nav&Pick navmesh check + scripted smoke test, then
# scripted options and the Qwen3-8B teacher acting alone (answers pre-computed in
# results/teacher_cache/Qwen3-8B/NavPick_sample.json). No RL training here.
# Submit from the repo root:  mkdir -p logs && sbatch scripts/slurm/habitat_navpick.sbatch        (check only)
#                             sbatch scripts/slurm/habitat_navpick.sbatch eval   (check, then the 50-episode eval)
#                             sbatch scripts/slurm/habitat_navpick.sbatch diagnose 35555
#                                 (replay one episode, then the stand-still screen of all 50; no check or eval)
# Results: results/habitat/navpick_check_episodes.csv, navpick_{scripted,teacher}_{summary.json,episodes.csv}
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

if [ "$1" = "diagnose" ]; then
  echo "== diagnose: replay evaluation episode ${2:-35555} (base movement, rotation, forces, contacts)"
  python "$REPO/scripts/habitat_navpick.py" --mode diagnose --episodes 50 --episode-id "${2:-35555}"
  echo "== screen: every evaluation episode with the robot standing still"
  python "$REPO/scripts/habitat_navpick.py" --mode screen --episodes 50
  exit 0
fi

# All three steps use the same 50 fixed episodes. The check exits 1 (set -e stops the job) unless the
# navmesh is there in every evaluation scene and the scripted navigate+pick smoke test succeeds.
echo "== check: navmesh on the evaluation episodes + scripted smoke test on fixed episodes"
python "$REPO/scripts/habitat_navpick.py" --mode check --episodes 50
if [ "$1" != "eval" ]; then
  echo "check only; to run the evaluation: sbatch scripts/slurm/habitat_navpick.sbatch eval"
  exit 0
fi
echo "== scripted options (upper bound, no LLM)"
python "$REPO/scripts/habitat_navpick.py" --mode scripted --episodes 50
echo "== Qwen3-8B teacher acting alone"
python "$REPO/scripts/habitat_navpick.py" --mode teacher --episodes 50
