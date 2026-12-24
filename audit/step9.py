#!/usr/bin/env python3
"""DescentNet step 9: a proper randomisation check for the landmark Grad-CAM maps, with intervals.

Why: in step 8 the Grad-CAM of DescentNet and A4 correlated with the Grad-CAM of a random-weight copy at 0.22 to 0.58,
on 3 images, with 1 random copy, for the maximum over three landmarks, with ties ranked arbitrarily and with the
black area outside the ultrasound fan included. This step repeats the check so that the number can be trusted:

  - 40 held-out IUGC 2025 images (the 3 of the figures plus 37 drawn at random with a fixed seed)
  - 5 random-weight copies per model (seeds 0 to 4)
  - one map per landmark (PS1, PS2, FH2) and their maximum, at the same layer as before (ld3)
  - Spearman correlation with average ranks for ties, on 64 x 64 block means of the maps,
    over the whole image and inside the ultrasound fan only
  - a reference: the correlation between two random copies, which shows how much two maps share
    from the image alone
  - medians over images with 95% bootstrap intervals (5,000 resamples over images)

Nothing is trained and no GPU is needed. Models: DescentNet and A4 (the two with the ld3 layer).

Needs:  step5.py in the same folder as this file, and step 5's checkpoint list
        ($DESCENTNET_WORK/out/step5/checkpoints.json).
Run:    python audit/step9.py
Output: $DESCENTNET_WORK/out/step9.zip (cam_rho_per_image.csv, cam_rho_summary.csv, cams_examples.npz,
        fig_cam_check.pdf/png, step9.log)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import csv  # noqa: E402
import datetime as dt  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import zipfile  # noqa: E402

VERSION = '2026-12-07'
HOME = os.path.expanduser('~')
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root: src/, configs/, runs/, cache/
WORK = os.environ.get('DESCENTNET_WORK', os.path.join(HOME, 'descentnet_work'))  # data/ and out/
S9 = os.path.join(WORK, 'out', 'step9')
PACK = os.path.join(WORK, 'out', 'step9.zip')

SHOWN = ['4_286', '4_271', '4_351']          # the images of the qualitative figures
N_IMAGES = 40
N_SEEDS = 5
BATCH = 4
N_BOOT = 5000
MODELS = [('main', 'DescentNet'), ('abl_A4', 'A4')]
TARGETS = [(0, 'PS1'), (1, 'PS2'), (3, 'FH2')]
FAN_THRESHOLD = 0.03                        # 64 x 64 block mean of the image above this counts as inside the fan

FULL = 6.875
DN, A4C, INK, MID, GREY = '#C8102E', '#1F5FA8', '#1E1E1E', '#5B6670', '#A3ACB5'


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, s):
        self.stream.write(s)
        self.log.write(s)
        self.log.flush()

    def flush(self):
        self.stream.flush()

    def isatty(self):
        return False


def say(msg=''):
    print(msg, flush=True)


# ------------------------------------------------------------------ numbers (numpy only)
def norm01(a):
    import numpy as np
    a = np.asarray(a, dtype=np.float32)
    lo, hi = float(a.min()), float(a.max())
    return (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)


def down(a, n=64):
    import numpy as np
    a = np.asarray(a, dtype=np.float64)
    k = a.shape[0] // n
    return a[:k * n, :k * n].reshape(n, k, n, k).mean((1, 3))


def avg_rank(x):
    """ranks 1..n, ties get their average rank (as in the textbook Spearman correlation)"""
    import numpy as np
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    cum = np.cumsum(cnt)
    return ((cum - cnt + 1 + cum) / 2.0)[inv.ravel()]


def spearman(a, b):
    import numpy as np
    ra, rb = avg_rank(np.ravel(a)), avg_rank(np.ravel(b))
    ra, rb = ra - ra.mean(), rb - rb.mean()
    d = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return float((ra * rb).sum() / d) if d > 0 else float('nan')


def boot_median_ci(x, n=N_BOOT, seed=0):
    import numpy as np
    x = np.asarray([v for v in x if v == v], dtype=float)
    if len(x) == 0:
        return float('nan'), float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    meds = np.median(x[rng.integers(0, len(x), size=(n, len(x)))], axis=1)
    return float(np.median(x)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


# ------------------------------------------------------------------ model side
def randomised_copy(torch, m, seed):
    """same architecture, re-initialised weights plus noise of each tensor's scale (as scripts/explain.py)"""
    import copy
    r = copy.deepcopy(m)
    torch.manual_seed(seed)
    for mod in r.modules():
        if hasattr(mod, 'reset_parameters') and mod is not r:
            try:
                mod.reset_parameters()
            except Exception:
                pass
    with torch.no_grad():
        for p in r.parameters():
            if p.dim() > 1:
                p.add_(torch.randn_like(p) * p.std().clamp(min=1e-3))
    return r.eval()


def cams_for_batch(torch, net, b, idx, kw, use_label):
    """Grad-CAM at net.ld3 for PS1, PS2 and FH2 of every image in the batch slice: {landmark: (n, 256, 256)}.
    One forward pass, then one small backward pass per landmark that only runs through the layers after ld3
    (the ld3 output is cut from the graph), so memory stays at inference level. Images do not interact
    (instance and layer normalisation), so the gradient of the summed targets is each image's own gradient."""
    import numpy as np
    import torch.nn.functional as F
    store = {}

    def hook(_m, _i, out):
        t = out[0] if isinstance(out, (tuple, list)) else out
        t = t.detach().requires_grad_(True)
        store['a'] = t
        return (t,) + tuple(out[1:]) if isinstance(out, (tuple, list)) else t
    for p in net.parameters():
        p.requires_grad_(False)
    h = net.ld3.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            o = net(b['image'][idx], b['domain'][idx] if use_label else None, b['pixel_size'][idx], **kw)
            a, hm = store['a'], o['heatmaps_tp']
            res = {}
            for j, _ in TARGETS:
                tgt = hm[:, j].flatten(1).max(1).values.sum()
                g, = torch.autograd.grad(tgt, a, retain_graph=True)
                cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(1, keepdim=True))
                cam = F.interpolate(cam, size=(256, 256), mode='bilinear', align_corners=False)[:, 0]
                res[j] = np.stack([norm01(c) for c in cam.detach().cpu().numpy()])
        return res
    finally:
        h.remove()


def all_cams(torch, net, b, kw, use_label):
    """{landmark or 'max': (N, 256, 256)} for all images, in batches"""
    import numpy as np
    n = b['image'].shape[0]
    out = {j: [] for j, _ in TARGETS}
    for s in range(0, n, BATCH):
        r = cams_for_batch(torch, net, b, slice(s, min(s + BATCH, n)), kw, use_label)
        for j in out:
            out[j].append(r[j])
    out = {j: np.concatenate(v).astype(np.float32) for j, v in out.items()}
    out['max'] = np.max(np.stack([out[j] for j, _ in TARGETS]), 0)
    return out


# ------------------------------------------------------------------ figure
def draw_check(summary, per_image, out_base):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ('Liberation Sans', 'Helvetica', 'Arial', 'DejaVu Sans') if f in have), 'DejaVu Sans')
    plt.rcParams.update({'font.family': font, 'font.size': 7, 'pdf.fonttype': 42, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                         'ytick.major.width': 0.6})
    keys = [n for _, n in TARGETS] + ['max of 3']
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.3), sharey=True)
    rng = np.random.default_rng(1)
    for ax, region, title in zip(axes, ('whole image', 'inside fan'), ('a  whole image', 'b  inside the ultrasound fan')):
        for gi, key in enumerate(keys):
            ref = [r for r in summary if r['region'] == region and r['target'] == key and r['comparison'] == 'random vs random']
            for mi, (m, name) in enumerate(MODELS):
                x = gi + (mi - 0.5) * 0.34
                col = DN if m == 'main' else A4C
                vals = [r['rho'] for r in per_image if r['region'] == region and r['target'] == key and r['model'] == m
                        and r['comparison'] == 'trained vs random']
                ax.scatter(x + rng.uniform(-0.07, 0.07, len(vals)), vals, s=5, color=col, alpha=0.35, lw=0)
                s = [r for r in summary if r['region'] == region and r['target'] == key and r['model'] == m
                     and r['comparison'] == 'trained vs random']
                if s:
                    s = s[0]
                    ax.errorbar(x, s['median'], yerr=[[s['median'] - s['ci_low']], [s['ci_high'] - s['median']]],
                                fmt='o', ms=3.5, color=col, mec='white', mew=0.5, elinewidth=1.0, capsize=2, zorder=3)
            for r in ref:
                x0 = gi + (MODELS.index(next(mm for mm in MODELS if mm[0] == r['model'])) - 0.5) * 0.34
                ax.plot([x0 - 0.13, x0 + 0.13], [r['median']] * 2, color=GREY, lw=1.2, ls='--', zorder=2)
        ax.axhline(0, color=MID, lw=0.5)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels(keys)
        ax.set_xlim(-0.6, len(keys) - 0.4)
        ax.set_title(title, loc='left', fontweight='bold')
    axes[0].set_ylabel('Spearman $\\rho$, trained vs random weights')
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker='o', ls='none', color=DN, ms=4, label='DescentNet vs its random copies, median [95% CI]'),
                        Line2D([], [], marker='o', ls='none', color=A4C, ms=4, label='A4 vs its random copies, median [95% CI]'),
                        Line2D([], [], color=GREY, ls='--', lw=1.2, label='two random copies of the same model')],
               frameon=False, fontsize=6.3, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out_base + '.pdf')
    fig.savefig(out_base + '.png', dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    import numpy as np
    os.makedirs(S9, exist_ok=True)
    log = open(os.path.join(S9, 'step9.log'), 'a', encoding='utf-8')
    sys.stdout, sys.stderr = Tee(sys.__stdout__, log), Tee(sys.__stderr__, log)
    say(f'\n===== step9.py {VERSION}, started {dt.datetime.now():%Y-%m-%d %H:%M} =====')
    t_all = time.time()
    status = {}
    per_image, summary = [], []
    try:
        try:
            import step5 as S
        except Exception as e:
            raise SystemExit(f'step5.py must sit next to this file ({HERE}): {e}')
        state = {'status': {}}
        torch = S.bootstrap(state)
        from torch.utils.data import DataLoader
        from descentnet.data import DNDataset
        inv_path = os.path.join(S.S5, 'checkpoints.json')
        inv = json.load(open(inv_path)) if os.path.exists(inv_path) else {}
        models = {}
        for m, _ in MODELS:
            p = inv.get(m, {}).get('path', '')
            if not p or not os.path.exists(p):
                say(f'  {m}: checkpoint MISSING')
                continue
            net, kw, use_label, miss, unexp = S.load_model(state, m, p)
            if miss or unexp or getattr(net, 'ld3', None) is None:
                say(f'  {m}: weights do not match or no ld3 layer; skipped')
                continue
            models[m] = (net, kw, use_label)
            say(f'  {m:8s} ok  {p}')
        if not models:
            raise SystemExit('no usable checkpoint')

        # ---- images: the three shown plus a fixed random draw from the held-out set
        iugc = S.get_iugc(state)
        ids = [S.sample_id(s, i) for i, s in enumerate(iugc)]
        by_id = dict(zip(ids, iugc))
        missing = [i for i in SHOWN if i not in by_id]
        if missing:
            raise SystemExit(f'held-out ids not found: {missing}')
        rest = sorted(i for i in ids if i not in SHOWN)
        rng = np.random.default_rng(0)
        pick = list(rng.choice(rest, size=min(N_IMAGES - len(SHOWN), len(rest)), replace=False))
        chosen = SHOWN + sorted(pick)
        say(f'  {len(chosen)} held-out images, {N_SEEDS} random copies per model')
        b = next(iter(DataLoader(DNDataset([by_id[i] for i in chosen], augment=False), batch_size=len(chosen),
                                 shuffle=False, num_workers=0)))
        fan = [down(b['image'][k, 0].numpy()) > FAN_THRESHOLD for k in range(len(chosen))]
        say(f'  inside-fan share of the 64 x 64 grid: median {np.median([f.mean() for f in fan]):.2f}')

        examples = {'ids': np.array(chosen[:len(SHOWN)]), 'images': b['image'][:len(SHOWN), 0].numpy()}
        keys = [(j, n) for j, n in TARGETS] + [('max', 'max of 3')]
        for m, (net, kw, use_label) in models.items():
            t = time.time()
            trained = all_cams(torch, net, b, kw, use_label)
            say(f'  {m}: trained maps done ({time.time() - t:.0f} s)')
            rand = []
            for seed in range(N_SEEDS):
                rnet = randomised_copy(torch, net, seed)
                rand.append(all_cams(torch, rnet, b, kw, use_label))
                del rnet
                say(f'  {m}: random copy {seed} done ({time.time() - t:.0f} s)')
            for j, name in keys:
                examples[f'{m}_trained_{name}'] = trained[j][:len(SHOWN)].astype(np.float16)
                examples[f'{m}_random0_{name}'] = rand[0][j][:len(SHOWN)].astype(np.float16)
            # per image: mean over seeds of rho(trained, random_s); reference: mean over consecutive seed pairs
            for k, img in enumerate(chosen):
                for j, name in keys:
                    tr = down(trained[j][k])
                    rs = [down(r[j][k]) for r in rand]
                    for region in ('whole image', 'inside fan'):
                        sel = fan[k] if region == 'inside fan' else np.ones_like(fan[k], dtype=bool)
                        if sel.sum() < 50:
                            continue
                        tv = [spearman(tr[sel], r[sel]) for r in rs]
                        rr = [spearman(rs[s][sel], rs[s + 1][sel]) for s in range(len(rs) - 1)]
                        per_image.append(dict(model=m, image=img, target=name, region=region,
                                              comparison='trained vs random', rho=float(np.mean(tv)),
                                              rho_seed_min=float(np.min(tv)), rho_seed_max=float(np.max(tv))))
                        if rr:
                            per_image.append(dict(model=m, image=img, target=name, region=region,
                                                  comparison='random vs random', rho=float(np.mean(rr)),
                                                  rho_seed_min=float(np.min(rr)), rho_seed_max=float(np.max(rr))))
                    # does the trained map peak near the true point? (distance in px on the 256 grid)
                    if j != 'max' and bool(b['lmk_tp_valid'][k][j]):
                        iy, ix = np.unravel_index(int(np.argmax(trained[j][k])), (256, 256))
                        gx, gy = b['lmk_tp'][k][j].tolist()
                        per_image.append(dict(model=m, image=img, target=name, region='peak',
                                              comparison='trained map peak to truth (px)',
                                              rho=float(math.hypot(ix - gx, iy - gy)), rho_seed_min='', rho_seed_max=''))
            say(f'  {m}: all maps done ({time.time() - t:.0f} s)')
        np.savez_compressed(os.path.join(S9, 'cams_examples.npz'), **examples)

        # ---- summary: median over images with 95% bootstrap interval
        groups = {}
        for r in per_image:
            groups.setdefault((r['model'], r['target'], r['region'], r['comparison']), []).append(r['rho'])
        for (m, tgt, region, comp), vals in sorted(groups.items()):
            med, lo, hi = boot_median_ci(vals)
            extra = {}
            if comp == 'trained map peak to truth (px)':
                extra['share_within_10px'] = round(float(np.mean(np.asarray(vals) <= 10)), 4)
            summary.append(dict(model=m, target=tgt, region=region, comparison=comp, n_images=len(vals),
                                median=round(med, 4), ci_low=round(lo, 4), ci_high=round(hi, 4), **extra))
        for s in summary:
            if s['comparison'] != 'trained map peak to truth (px)':
                say(f"  {s['model']:7s} {s['target']:9s} {s['region']:12s} {s['comparison']:18s} "
                    f"rho {s['median']:.3f} [{s['ci_low']:.3f}, {s['ci_high']:.3f}]  n={s['n_images']}")
        status['compute'] = 'done'
        try:
            draw_check(summary, per_image, os.path.join(S9, 'fig_cam_check'))
            status['figure'] = 'done'
            say('fig_cam_check drawn')
        except Exception as e:
            traceback.print_exc()
            status['figure'] = f'FAILED: {e}'
    except BaseException as e:
        traceback.print_exc()
        status['compute'] = status.get('compute') or f'FAILED: {e}'
    for name, rows in (('cam_rho_per_image.csv', per_image), ('cam_rho_summary.csv', summary)):
        if rows:
            fields = list(dict.fromkeys(k for r in rows for k in r))
            with open(os.path.join(S9, name), 'w', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
    say(f'\nstatus: {status}; {(time.time() - t_all) / 60:.1f} min')
    sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
    log.close()
    os.makedirs(os.path.dirname(PACK), exist_ok=True)
    tmp = PACK + '.tmp'
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(S9)):
            z.write(os.path.join(S9, f), os.path.join('step9', f))
    os.replace(tmp, PACK)
    print(f'PACKED: {PACK} ({os.path.getsize(PACK) / 1e6:.1f} MB).')
    print('ALL DONE' if all(v == 'done' for v in status.values()) else 'SOME PARTS FAILED')
    if any(v != 'done' for v in status.values()):
        sys.exit(1)


if __name__ == '__main__':
    main()
