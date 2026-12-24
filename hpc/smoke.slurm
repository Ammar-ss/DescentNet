#!/bin/bash
# Quick end-to-end check on 1 GPU. ALSO extracts the dataset zips once, so run
# this (and let it finish) BEFORE submitting the array job.
#   sbatch hpc/smoke.slurm
#SBATCH --job-name=dn_smoke
#SBATCH --partition=gpu            # <-- your GPU partition name
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

module purge; module load anaconda3 cuda/12.1
source activate descentnet || conda activate descentnet
cd "$SLURM_SUBMIT_DIR"
export DN_CACHE=${DN_CACHE:-$PWD/cache}     # MF-Video frame cache (keep off $HOME quota)
mkdir -p logs "$DN_CACHE"
nvidia-smi

python scripts/run.py --name main --smoke
# optionally smoke-test one of each kind too:
# for n in abl_B1 seg_unet lmk_unet_hm joint_dann lodo_PSFHS; do python scripts/run.py --name $n --smoke; done
