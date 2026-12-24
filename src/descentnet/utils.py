"""utils.py - checkpointing, seeding, small tensor helpers (single home for utilities)."""
import os, random
import numpy as np
import torch

"""Resumable checkpointing: model + EMA + optimizer + scheduler + epoch + RNG."""
import os, torch, numpy as np, random

def save_ckpt(path, *, model, ema, optimizer=None, scheduler=None, scaler=None,
              epoch=0, best_val=float('inf'), metrics=None, extra=None):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    torch.save({
        'model': model.state_dict(),
        'ema': ema.state_dict() if ema is not None else None,
        'optimizer': optimizer.state_dict() if optimizer is not None else None,
        'scheduler': scheduler.state_dict() if scheduler is not None else None,
        'scaler': scaler.state_dict() if scaler is not None else None,
        'epoch': epoch, 'best_val': best_val, 'metrics': metrics or {},
        'rng': {
            'torch': torch.get_rng_state(),
            'cuda': (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
            'numpy': np.random.get_state(),
            'python': random.getstate(),
        },
        'extra': extra or {},
    }, path)

def load_ckpt(path, *, model=None, ema=None, optimizer=None, scheduler=None,
              scaler=None, map_location='cpu', restore_rng=True, strict=True):
    ck = torch.load(path, map_location=map_location, weights_only=False)
    if model is not None and ck.get('model') is not None:
        model.load_state_dict(ck['model'], strict=strict)
    if ema is not None and ck.get('ema') is not None:
        ema.load_state_dict(ck['ema'], strict=strict)
    if optimizer is not None and ck.get('optimizer'): optimizer.load_state_dict(ck['optimizer'])
    if scheduler is not None and ck.get('scheduler'): scheduler.load_state_dict(ck['scheduler'])
    if scaler is not None and ck.get('scaler'): scaler.load_state_dict(ck['scaler'])
    if restore_rng and ck.get('rng'):
        try:
            torch.set_rng_state(ck['rng']['torch'])
            if torch.cuda.is_available() and ck['rng'].get('cuda') is not None:
                torch.cuda.set_rng_state_all(ck['rng']['cuda'])
            np.random.set_state(ck['rng']['numpy'])
            random.setstate(ck['rng']['python'])
        except Exception:
            pass
    return ck

def find_resumable(save_dir, tag):
    """Return path to the latest checkpoint for `tag`, or None."""
    for name in (f'{tag}_last.pth', f'{tag}_latest.pth', f'{tag}_best.pth'):
        p = os.path.join(save_dir, name)
        if os.path.exists(p):
            return p
    return None


def move_batch(b, device):
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}

def set_global_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def subset(samples, n, seed=42):
    if n is None or len(samples) <= n: return samples
    g = random.Random(seed); idx = list(range(len(samples))); g.shuffle(idx)
    return [samples[i] for i in sorted(idx[:n])]
