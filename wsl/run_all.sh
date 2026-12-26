#!/bin/bash
# Runs experiments one after another on the single GPU. Safe to stop and re-run:
# finished experiments are skipped, unfinished ones resume.
#   bash wsl/run_all.sh main            -> only the main model
#   bash wsl/run_all.sh all             -> all 51 experiments, seed 42
#   bash wsl/run_all.sh all 42,1,2      -> all experiments, 3 seeds
cd "$(dirname "$0")/.."
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate descentnet
export DN_CACHE="$PWD/cache"; mkdir -p cache runs
WHAT=${1:-main}; SEEDS=${2:-42}
if [ "$WHAT" = "all" ] || [ "$WHAT" = "ablations" ] || [ "$WHAT" = "sota" ] || [ "$WHAT" = "lodo" ]; then
  python scripts/launch.py --gpus 0 --group "$WHAT" --seeds "$SEEDS"
else
  python scripts/launch.py --gpus 0 --only "$WHAT" --seeds "$SEEDS"
fi
python scripts/aggregate.py
