#!/bin/bash
# Small CPU smoke test on Explorer: run the test suite, then 151 LLM4Teach iterations on SimpleDoorKey
# (cached Qwen3-8B teacher, no GPU). Expected: eval success climbs toward ~0.9 in ~10 min.
# Submit from the repo root:  mkdir -p logs && sbatch scripts/slurm/smoke_minigrid.sbatch
#SBATCH --job-name=llm4teach-smoke
#SBATCH --account=r.venkatesaramani
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load python/3.13.5  # the venv was built with this Python; its libraries must be on the path
source .venv/bin/activate
python -m pytest -q
python scripts/train.py --task SimpleDoorKey --method llm4teach --teacher Qwen3-8B --iters 151 --eval-every 25 --label smoke_llm4teach
