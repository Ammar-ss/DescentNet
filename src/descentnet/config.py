"""config.py - SINGLE SOURCE OF TRUTH.

Everything (data paths + training protocol + domain map) is defined in
`configs/config.yaml` and loaded here. Every module reads from this module;
edit the YAML (or set env vars) and the whole pipeline follows.
"""
import os
import torch

# ---- locate + load the one YAML config ----
def _find_yaml():
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in [os.environ.get('DN_CONFIG', ''),
                 'configs/config.yaml',
                 os.path.join(here, '..', '..', 'configs', 'config.yaml')]:
        if cand and os.path.exists(cand):
            return cand
    return None

def _load():
    cfg = dict(
        # training protocol (shared by EVERY model)
        LR=1e-4, WD=1e-4, EPOCHS=100, WARMUP=10, PATIENCE=15,
        BATCH=8, ACCUM=2, EMA_DECAY=0.999, GRAD_CLIP=1.0,
        LMK_LAM_START=0.1, LMK_LAM_END=1.0, LMK_RAMP=20,
        LAM_AUX=0.3, LAM_DOM=0.05,
        SPLIT_SEED=None,   # None: split follows the training seed; int: one fixed split for all seeds
        SPLIT='paper',     # 'paper': the split of the paper's runs; 'benchmark': the de-duplicated benchmark
        BENCHMARK_SPLIT='release/split/benchmark_split.csv',
    )
    paths = dict(PSFHS='/data/PSFHS', JNU='/data/JNU-IFM',
                 IUGC='/data/IUGC', MFVIDEO='/data/MF-Video')
    save_root = './runs'
    yml = _find_yaml()
    if yml:
        try:
            import yaml
            y = yaml.safe_load(open(yml)) or {}
            for k in list(cfg):
                if k.lower() in y: cfg[k] = y[k.lower()]
            for k in list(paths):
                if 'paths' in y and k in y['paths']: paths[k] = y['paths'][k]
            if 'save_root' in y: save_root = y['save_root']
        except Exception as e:
            print(f"[config] could not parse {yml}: {e}")
    # env vars always win
    for k in list(paths):
        paths[k] = os.environ.get(k + '_PATH', paths[k])
    save_root = os.environ.get('SAVE_ROOT', save_root)
    return cfg, paths, save_root

CFG, PATHS, SAVE_ROOT = _load()
CFG['SPLIT'] = str(os.environ.get('DN_SPLIT', CFG['SPLIT'])).lower()
if CFG['SPLIT'] not in ('paper', 'benchmark'):
    raise ValueError(f"split must be 'paper' or 'benchmark', not {CFG['SPLIT']!r}")
_ss = os.environ.get('DN_SPLIT_SEED', '').strip().lower()       # overrides split_seed: a number, or 'none' (the split follows the seed)
if _ss:
    CFG['SPLIT_SEED'] = None if _ss in ('none', 'null') else int(_ss)
# Three earlier states of the pipeline that the paper reports (Finding 3 and the errors in our own pipeline). They are off
# by default. scripts/train_paper.py switches them on for the comparison runs only, and nothing else should use them.
#   DN_LANDMARK_ORDER=shipped   the landmark columns of IUGC 2025 as the files give them, not in one anatomical order
#   DN_STALE_BN=1               the averaged weights keep the BatchNorm statistics of the untrained network
#   DN_PROB_HEATMAPS=1          SimCC-style and TokenPose-style return probabilities, which the loss puts through a second softmax
LANDMARK_ORDER = os.environ.get('DN_LANDMARK_ORDER', 'anatomical').lower()
if LANDMARK_ORDER not in ('anatomical', 'shipped'):
    raise ValueError(f"DN_LANDMARK_ORDER must be 'anatomical' or 'shipped', not {LANDMARK_ORDER!r}")
STALE_BN = os.environ.get('DN_STALE_BN', '') == '1'
PROB_HEATMAPS = os.environ.get('DN_PROB_HEATMAPS', '') == '1'
_REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
BENCHMARK_SPLIT_FILE = (CFG['BENCHMARK_SPLIT'] if os.path.isabs(CFG['BENCHMARK_SPLIT'])
                        else os.path.join(_REPO, CFG['BENCHMARK_SPLIT']))
if CFG['SPLIT'] == 'benchmark' and 'SAVE_ROOT' not in os.environ and os.path.normpath(SAVE_ROOT) == 'runs':
    SAVE_ROOT = './runs_benchmark'   # keeps the benchmark runs apart from the paper's runs
if 'SAVE_ROOT' not in os.environ and os.path.normpath(SAVE_ROOT) == 'runs' and (STALE_BN or LANDMARK_ORDER == 'shipped'):
    SAVE_ROOT = './runs_stale_batchnorm' if STALE_BN else './runs_original_landmark_order'   # never next to the real runs
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DOMAIN_MAP = {'PSFHS': 0, 'JNU-IFM': 0, 'MF-Video': 1, 'IUGC2024': 2}

def apply_smoke(cfg, smoke):
    cfg = dict(cfg)
    if smoke:
        cfg.update(EPOCHS=2, WARMUP=1, PATIENCE=99, LMK_RAMP=1)
    return cfg
