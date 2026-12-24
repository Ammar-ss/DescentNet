"""Stand-in for the mamba_ssm package on a computer without CUDA, for the audit scripts.

steps 3, 4 and 5 put audit/cpu_mamba on the import path before they load the models, so that
`from mamba_ssm import Mamba` gives the plain PyTorch layer of src/descentnet/mamba_torch.py. That layer
has the parameters of mamba_ssm.Mamba 2.2.4, so the checkpoints trained on the GPU load into it.
"""
import os
import sys

_SRC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'src'))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from descentnet.mamba_torch import MambaTorch as Mamba  # noqa: E402

__version__ = '2.2.4 (plain PyTorch stand-in)'
__all__ = ['Mamba']
