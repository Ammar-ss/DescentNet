"""registry.py - all experiments as named jobs + dispatch to trainers."""
from descentnet import config as C

def build_registry():
    reg = {}

    # 1) DescentNet, the test network of the audit, and the reference of the ablations
    reg['main'] = dict(kind='main')

    # 2) architecture ablations (A*/B*/C*/D*) - driven by engine.ABLATIONS
    #    resolved lazily by name at runtime so this file has no heavy imports.
    for tag in ['A1','A2','A3','A3b','A4','A5','A6','A7','A8','A8b',
                'B1','B2','B3','B4','C1','C2','C3','C4','D1','D2','D3']:
        reg[f'abl_{tag}'] = dict(kind='ablation', tag=tag)
    # A4 trained with a random zoom of 0.8 to 1.25 (tests whether augmentation gives a plain CNN the tolerance to
    # a change of scale that the full design showed)
    reg['abl_A4_scale'] = dict(kind='ablation', tag='A4', aug_scale='0.8,1.25')

    # 3) the 24 re-implemented methods
    for tag in ['unet','attn_unet','transunet','swinunet','nnunet','uctransnet',
                'swinunetr','psfhsnet','hvmunet','mcssm','segformer','vmunet']:
        reg[f'seg_{tag}'] = dict(kind='sota_seg', tag=tag)
    for tag in ['unet_hm','phdnet','hrnet_w32','lunet_lmk','simcc','vitpose','tokenpose']:
        reg[f'lmk_{tag}'] = dict(kind='sota_lmk', tag=tag)
    for tag in ['dtnet','skullengine','dann','hardshare','swinmt']:
        reg[f'joint_{tag}'] = dict(kind='sota_joint', tag=tag)

    # 4) generalization studies
    for ds in ['PSFHS','JNU-IFM','MF-Video','IUGC2024']:
        reg[f'lodo_{ds}'] = dict(kind='lodo', held_out=ds)

    return reg

# convenience groups for the launcher
GROUPS = {
    'ablations':  lambda r: [k for k in r if k.startswith('abl_')],
    'sota':       lambda r: [k for k in r if k.startswith(('seg_','lmk_','joint_'))],
    'lodo':       lambda r: [k for k in r if k.startswith('lodo_')],
    'all':        lambda r: list(r.keys()),
}


# ===================== runners / dispatch =====================
def run_main(ctx, cfg, save_dir, resume=True):
    from descentnet import engine
    from descentnet.models import DescentNet
    model = DescentNet(num_domains=3, use_ras=True, dynamic_ras=True).to(C.DEVICE)
    return engine.train_and_eval(model, ctx, cfg, save_dir, tag='main', resume=resume)

def run_ablation(spec, ctx, cfg, save_dir, resume=True):
    from descentnet import engine
    from descentnet.models import DescentNet
    tag = spec['tag']
    entry = next((e for e in engine.ABLATIONS if e[0] == tag), None)
    if entry is None:
        raise ValueError(f"ablation tag {tag} not in engine.ABLATIONS")
    _, label, model_fn, lkw, tkw, dfilter = entry
    model = (model_fn() if model_fn else
             __import__('descentnet.models', fromlist=['DescentNet'])
             .DescentNet(num_domains=3, use_ras=True, dynamic_ras=True)).to(C.DEVICE)
    return engine.train_and_eval(model, ctx, cfg, save_dir, tag=f'abl_{tag}',
                                 data_filter=dfilter, resume=resume, loss_kw=(lkw or {}), **(tkw or {}))

def run_sota_seg(spec, ctx, cfg, save_dir, resume=True):
    from descentnet import sota
    return sota.train_sota_seg(spec['tag'], ctx, cfg, save_dir, resume=resume)

def run_sota_lmk(spec, ctx, cfg, save_dir, resume=True):
    from descentnet import sota
    return sota.train_sota_lmk(spec['tag'], ctx, cfg, save_dir, resume=resume)

def run_sota_joint(spec, ctx, cfg, save_dir, resume=True):
    from descentnet import sota
    return sota.train_sota_joint(spec['tag'], ctx, cfg, save_dir, resume=resume)

def run_lodo(spec, ctx, cfg, save_dir, resume=True):
    from descentnet import engine
    return engine.run_lodo(spec['held_out'], ctx, cfg, save_dir, resume=resume)

DISPATCH = {
    'main':         lambda spec, *a, **k: run_main(*a, **k),
    'ablation':     run_ablation,
    'sota_seg':     run_sota_seg,
    'sota_lmk':     run_sota_lmk,
    'sota_joint':   run_sota_joint,
    'lodo':         run_lodo,
}

def dispatch(spec, ctx, cfg, save_dir, resume=True):
    return DISPATCH[spec['kind']](spec, ctx, cfg, save_dir, resume=resume)
