#!/bin/bash
# Full run: one experiment x seed per array task, one GPU each. Restart-safe
# (finished jobs are skipped, partial ones resume from <name>_last.pth).
#   sbatch --array=1-$(wc -l < hpc/jobs.txt)%16 hpc/array.slurm
# (%16 = at most 16 running at once; tune to your GPU quota.)
#SBATCH --job-name=descentnet
#SBATCH --partition=gpu            # <-- your GPU partition name
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00            # 100 epochs; if your limit is shorter, just resubmit - it resumes
#SBATCH --output=logs/%x_%A_%a.out

module purge; module load anaconda3 cuda/12.1
source activate descentnet || conda activate descentnet
cd "$SLURM_SUBMIT_DIR"
export DN_CACHE=${DN_CACHE:-$PWD/cache}
mkdir -p logs

read NAME SEED <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" hpc/jobs.txt)"
echo "task $SLURM_ARRAY_TASK_ID -> $NAME seed $SEED on $(hostname)"
python scripts/run.py --name "$NAME" --seed "$SEED"
