#!/bin/bash
# One-time environment setup. Run on the LOGIN node (compute nodes often have no internet).
#   bash hpc/setup_env.sh
# Adjust the module names to your cluster (`module avail cuda`, `module avail anaconda`).
set -e
module purge
module load anaconda3        # or: miniconda / python/3.10
module load cuda/12.1        # must match the torch build below

conda create -y -n descentnet python=3.10
source activate descentnet || conda activate descentnet

pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
# mamba-ssm downloads a prebuilt wheel matching torch/CUDA/python if one exists;
# otherwise it compiles (needs nvcc from the cuda module + a recent gcc, ~20-40 min).
pip install packaging ninja
pip install "causal-conv1d>=1.4.0" --no-build-isolation
pip install mamba-ssm==2.2.4 --no-build-isolation
pip install -e .

python -c "import torch, mamba_ssm; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'mamba_ssm OK')"
