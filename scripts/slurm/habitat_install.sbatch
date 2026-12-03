#!/bin/bash
# Habitat Tier 1, step 1: install habitat-sim (headless, with physics) + habitat-lab into a conda env on
# /projects, download the rearrangement assets, then run a random-action Pick episode on the GPU and time it.
# Safe to re-run: finished steps are skipped. Nothing outside $BASE is touched.
# Submit from the repo root:  mkdir -p logs && sbatch scripts/slurm/habitat_install.sbatch
#SBATCH --job-name=habitat-install
#SBATCH --account=r.venkatesaramani
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -eo pipefail  # no -u: conda's activation scripts read unset variables
BASE=/projects/privAI/pandey.av
ENV=$BASE/envs/habitat
LAB=$BASE/habitat-lab
export CONDA_PKGS_DIRS=$BASE/conda_pkgs   # keep conda's package cache out of the small home folder
export PIP_NO_CACHE_DIR=1

module load miniconda3/25.9.1
eval "$(conda shell.bash hook)"

echo "== 1/4 conda env with habitat-sim (headless + bullet physics) =="
# --override-channels: only conda-forge + aihabitat, so Anaconda's default channels (which now require
# accepting Anaconda's Terms of Service) are never used.
if [ ! -x "$ENV/bin/python" ]; then
  rm -rf "$ENV"  # leftover of a failed attempt (this folder is created only by this script)
  conda create -y -p "$ENV" --override-channels -c conda-forge python=3.9 cmake=3.14.0
fi
conda activate "$ENV"
python -c "import habitat_sim" 2>/dev/null \
  || conda install -y -p "$ENV" --override-channels -c conda-forge -c aihabitat habitat-sim withbullet headless
python -c "import habitat_sim; print('habitat-sim', habitat_sim.__version__)"

echo "== 2/4 habitat-lab + habitat-baselines =="
if [ ! -d "$LAB" ]; then
  git clone --depth 1 --branch v0.3.3 https://github.com/facebookresearch/habitat-lab.git "$LAB" \
    || git clone --depth 1 --branch stable https://github.com/facebookresearch/habitat-lab.git "$LAB"
fi
pip install -e "$LAB/habitat-lab" -e "$LAB/habitat-baselines"

echo "== 3/4 rearrangement assets (ReplicaCAD scenes, YCB objects, Fetch robot, pick episodes) =="
cd "$LAB"
command -v git-lfs >/dev/null || conda install -y -p "$ENV" --override-channels -c conda-forge git-lfs  # downloader needs `git lfs pull`
if [ ! -f data/.rearrange_assets_ok ]; then
  # --replace: redo any dataset left half-downloaded by a failed attempt (only inside habitat-lab/data)
  python -m habitat_sim.utils.datasets_download --uids rearrange_task_assets --data-path data/ --replace
  touch data/.rearrange_assets_ok
fi
# The first attempt cloned the datasets before git-lfs existed, leaving 130-byte pointer files instead of
# meshes. Fetch the real files in every dataset repo (quick no-op once done), then verify none are left.
# `install --local` writes the LFS filters into that clone's own .git/config (nothing global); without
# them `git lfs pull` prints "Skipping object checkout" and still exits 0.
for repo in data/versioned_data/*/; do
  if [ -d "$repo/.git" ]; then (cd "$repo" && git lfs install --local && git lfs pull); fi
done
# grep exits 1 when a batch has no matches: treat that as clean, but let real scan errors (exit 2) stop the job.
# -size -1024c = under 1024 bytes (-size -1k would match only empty files: find rounds sizes up to whole KiB).
left=$(find -L data/versioned_data -type f -size -1024c \
  -not -path '*/.git/*' \
  -exec sh -c 'grep -lFx "version https://git-lfs.github.com/spec/v1" "$@" || [ "$?" -eq 1 ]' sh {} + \
  | wc -l)
echo "git-lfs placeholder files left: $left"
[ "$left" -eq 0 ] || { echo "ERROR: datasets still contain git-lfs placeholders"; exit 1; }
du -sh data/versioned_data/*

echo "== 4/4 headless GPU smoke test: random actions in RearrangePick =="
nvidia-smi --query-gpu=name,memory.total --format=csv
python - <<'EOF'
import time
import gym
import habitat.gym  # registers the Habitat gym environments

env = gym.make("HabitatRenderPick-v0")
obs = env.reset()
print("observation keys:", sorted(obs.keys()))
print("action space:", env.action_space)
steps, start = 0, time.time()
for _ in range(300):
    obs, reward, done, info = env.step(env.action_space.sample())
    steps += 1
    if done:
        obs = env.reset()
elapsed = time.time() - start
print(f"SMOKE TEST OK: {steps} steps in {elapsed:.1f}s = {steps / elapsed:.0f} steps/sec (single env, rendering on)")
env.close()
EOF
