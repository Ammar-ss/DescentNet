#!/bin/bash
# ONE-TIME setup inside WSL Ubuntu.   Run:  bash wsl/setup_wsl.sh
set -e
cd "$(dirname "$0")/.."

# 1) Miniconda (Linux version, separate from the Windows one)
if [ ! -d "$HOME/miniconda3" ]; then
  wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/mc.sh
  bash /tmp/mc.sh -b -p "$HOME/miniconda3"
  "$HOME/miniconda3/bin/conda" init bash
fi
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda tos accept >/dev/null 2>&1 || true

# 2) Python environment
conda create -y -n descentnet python=3.10 pip || true
conda activate descentnet

# 3) PyTorch with GPU support + project requirements
pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install packaging ninja wheel

# 4) Mamba (Linux-only): install ready-made builds for torch 2.4 / CUDA 12 / Python 3.10
pip install "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.5.0.post8/causal_conv1d-1.5.0.post8+cu12torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
pip install "https://github.com/state-spaces/mamba/releases/download/v2.2.4/mamba_ssm-2.2.4+cu12torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"

pip install "transformers==4.44.2"   # newer versions break mamba-ssm 2.2.4
pip install -e .
python -c "import torch, mamba_ssm; print('GPU:', torch.cuda.get_device_name(0)); print('SETUP OK')"
