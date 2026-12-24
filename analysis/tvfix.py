"""torchvision's compiled ops do not match the CPU build of torch here. None of the networks uses them, so skip their registration."""
import torch
torch.library.register_fake = lambda *a, **k: (lambda f: f)
