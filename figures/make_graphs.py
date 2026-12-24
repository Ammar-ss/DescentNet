#!/usr/bin/env python3
"""Graphs of the paper and its supplement.

    python3 make_graphs.py PLOT_DATA RETRAINING OUT [name,name,...]

PLOT_DATA   the repository's figures/plot_data folder (per-image results and summaries)
RETRAINING  release/single_run (split_comparison.csv from analysis/single_run.py)
OUT         folder for the PDF files (a PNG of each is written to OUT/png)

Main paper: fig_teaser, fig_overlap, fig_twins, fig_aop_agreement.
Supplement: fig_masks, fig_threshold, fig_code, fig_decoder, fig_zoom, fig_xai.
Needs numpy, pandas, matplotlib and Pillow (panel c of fig_xai also needs XAI_CROPS, see its note). Every number printed at the end is one that the text quotes.
"""
import json
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402
from PIL import Image  # noqa: E402

D, RT, OUT = sys.argv[1:4]
os.makedirs(os.path.join(OUT, 'png'), exist_ok=True)
N = json.load(open(os.path.join(D, 'numbers.json')))
COL, FULL = 3.5, 7.16  # IEEE column and page width (in)

_have = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(f for f in ('Helvetica', 'Arial', 'Liberation Sans', 'DejaVu Sans') if f in _have)
plt.rcParams.update({
    'font.family': FONT, 'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7, 'xtick.labelsize': 6.5,
    'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5,
    'ytick.major.width': 0.5, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4, 'xtick.major.size': 2.4,
    'ytick.major.size': 2.4, 'xtick.minor.size': 1.3, 'ytick.minor.size': 1.3, 'xtick.direction': 'in',
    'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'axes.labelpad': 2.5, 'xtick.major.pad': 2.5,
    'ytick.major.pad': 2.5, 'legend.frameon': False, 'legend.handlelength': 1.5, 'legend.handletextpad': 0.5,
    'legend.borderaxespad': 0.3, 'lines.linewidth': 0.9, 'lines.markersize': 3.4, 'pdf.fonttype': 42,
    'mathtext.default': 'regular', 'axes.unicode_minus': True})

K, MID, LIGHT = '#000000', '#8A8A8A', '#B9B9B9'
# the colours of the ultrasound figures, one per model through the whole paper
RED, BLUE, AMBER, GREEN = '#C8102E', '#2A78D6', '#EDA100', '#0F7A55'
FOUR = [('main', 'DescentNet', RED, 'o'), ('abl_A4', 'A4', BLUE, 's'), ('joint_dtnet', 'DTNet-style', AMBER, '^'),
        ('lmk_phdnet', 'PHD-Net-style', GREEN, 'D')]
NAME = {'main': 'DescentNet', 'abl_A4': 'A4', 'seg_unet': 'U-Net', 'seg_attn_unet': 'Attention U-Net',
        'seg_nnunet': 'nnU-Net-style', 'seg_transunet': 'TransUNet-style', 'seg_swinunet': 'Swin-Unet-style',
        'seg_swinunetr': 'Swin UNETR-style', 'seg_segformer': 'SegFormer-B0', 'seg_uctransnet': 'UCTransNet-style',
        'seg_vmunet': 'VM-UNet-style', 'seg_hvmunet': 'H-vmunet-style', 'seg_mcssm': 'MC-SSM-style',
        'seg_psfhsnet': 'SegFormer-B2 + boundary', 'joint_dann': 'DANN', 'joint_dtnet': 'DTNet-style',
        'joint_skullengine': 'SkullEngine-style', 'joint_hardshare': 'Hard sharing', 'joint_swinmt': 'Swin multi-task',
        'lmk_hrnet_w32': 'HRNet-style', 'lmk_simcc': 'SimCC-style', 'lmk_tokenpose': 'TokenPose-style', 'lmk_vitpose': 'ViTPose-style',
        'lmk_phdnet': 'PHD-Net-style', 'lmk_lunet_lmk': 'Separable U-Net + prior', 'lmk_unet_hm': 'U-Net heatmap'}
LOG = []


def csv(name, **kw):
    return pd.read_csv(os.path.join(D, name), **kw)


def say(*a):
    LOG.append(' '.join(str(x) for x in a))


def tag(ax, s, dx=0, dy=3.5):
    """Panel title above the left end of the frame, e.g. '(a) Twin in training'."""
    ax.annotate(s, (0, 1), xycoords='axes fraction', xytext=(dx, dy), textcoords='offset points', ha='left',
                va='baseline', fontsize=7)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.pdf'))
    fig.savefig(os.path.join(OUT, 'png', name + '.png'), dpi=220)
    plt.close(fig)
    print('wrote', name)


def seg_table():
    """Per-image Dice of the 39 single-seed segmentation models with the similarity to the closest training image."""
    t = csv('twins_exact.csv')
    t = t[t.set == 'in-split test'].copy()
    t['id'] = t.id.astype(str)
    p = csv('eval_per_image.csv')
    p = p[~p.model.str.contains('@')].copy()
    p['id'] = p.id.astype(str)
    r = t.set_index(['dataset', 'id']).best_corr
    p['r'] = r.reindex(pd.MultiIndex.from_arrays([p.dataset, p.id])).to_numpy()
    return p[(p.has_seg == 1) & p.dice.notna()]


# ---------------------------------------------------------------------------------------------- Fig. 2
def two_ends(ax, labels, y0=-9.5, step=7.6):
    """Two-line labels under x = 0 and x = 1 with their first lines on one baseline."""
    ax.set_xticks([0, 1])
    ax.set_xticklabels([])
    ax.tick_params(axis='x', length=0)
    for x, lab in zip((0, 1), labels):
        for k, line in enumerate(lab.split('\n')):
            ax.annotate(line, (x, 0), xycoords=('data', 'axes fraction'), xytext=(0, y0 - k * step),
                        textcoords='offset points', ha='center', va='baseline', fontsize=6.5)


def fig_teaser():
    """Five problems, the same picture each time: every line is one network, scored the usual way and corrected."""
    W = [1.0, 1.72, 1.0, 1.0, 1.0]
    fig = plt.figure(figsize=(FULL, 2.03))
    left, right, gap = 0.052, 0.997, 0.057
    unit = (right - left - gap * 4) / sum(W)
    axes, x = [], left
    for w in W:
        axes.append(fig.add_axes([x, 0.281, w * unit, 0.532]))
        x += w * unit + gap

    def lines(ax, a, b, color=LIGHT, lw=0.5):
        for m in a.index:
            if m != 'main':
                ax.plot([0, 1], [a[m], b[m]], color=color, lw=lw, zorder=2)
        if 'main' in a.index:
            ax.plot([0, 1], [a['main'], b['main']], color=RED, lw=1.2, marker='o', ms=3, zorder=5, clip_on=False)

    def frame(ax, ends, ylim, step, minor, ylab, title, change, lead, xmax=1.2):
        ax.set_xlim(-0.2, xmax)
        two_ends(ax, ends)
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(MultipleLocator(step))
        ax.yaxis.set_minor_locator(MultipleLocator(minor))
        ax.set_ylabel(ylab)
        tag(ax, title)
        for k, (word, v) in enumerate((('change', change), ('gap', lead))):
            ax.annotate(word, (0.5, 0), xycoords=('data', 'axes fraction'), xytext=(-2, -28.5 - 8 * k),
                        textcoords='offset points', ha='right', va='baseline', fontsize=6.5)
            ax.annotate(v, (0.5, 0), xycoords=('data', 'axes fraction'), xytext=(2, -28.5 - 8 * k),
                        textcoords='offset points', ha='left', va='baseline', fontsize=6.5, fontweight='bold')

    lead_dice, lead_px = N['dn_dice_lead'], N['dn_lmk_lead_px']

    # (a) twins
    s = seg_table()
    g = s.assign(tw=s.r >= 0.99).groupby(['model', 'tw']).dice.mean().unstack()
    d = g[True] - g[False]
    lines(axes[0], g[True], g[False])
    frame(axes[0], ['duplicate\nin training', 'no\nduplicate'], (0.87, 0.99), 0.03, 0.01, 'Dice', '(a) Shared images',
          f'{d.median():.3f}', f'{lead_dice:.4f}')
    say('Fig1a', len(g), 'models, gain on twins', f'{d.median():.4f} ({d.min():.4f} to {d.max():.4f})')

    # (b) training split, the run with seed 42 of each network
    ax = axes[1]
    sc = pd.read_csv(os.path.join(RT, 'split_comparison.csv'))
    sc = sc[(sc.test == 'landmarks_heldout') & (sc.metric == 'landmark_error_px')].set_index('network')
    ch = []
    for m, name, c, mk, dy in [('lmk_hrnet_w32', 'HRNet-style', MID, 'v', 0), ('lmk_phdnet', 'PHD-Net-style', GREEN, 'D', 0.05),
                               ('abl_A4', 'A4', BLUE, 's', 0.1), ('main', 'DescentNet', RED, 'o', -0.28)]:
        y = [sc.earlier[name], sc.new[name]]
        ax.plot([0, 1], y, color=c, marker=mk, ms=3, lw=1.0, zorder=5 if m == 'main' else 4, clip_on=False)
        ax.text(1.09, y[1] + dy, name, fontsize=6.2, va='center', ha='left')
        ch.append(y[1] - y[0])
        say('Fig1b', name, f'{y[0]:.2f} -> {y[1]:.2f}')
    frame(ax, ['earlier\nsplit', 'de-duplicated\nsplit'], (5.5, 11), 1, 0.5, 'Held-out error (px)',
          '(b) Training split', f'{min(ch):.1f} to {max(ch):.1f}', f'{lead_px:.2f}', 1.95)

    # (c) landmark order
    ax, o = axes[2], csv('old_vs_harmonised_labels.csv')
    o = o[o.run.str.startswith('seed42/')]          # one run per network
    dn = o.run.str.endswith('seed42/main')
    for flag, c in ((True, LIGHT), (False, K)):
        for _, q in o[(o.label_input == flag) & ~dn].iterrows():
            ax.plot([0, 1], [q.old_px, q.new_px], color=c, lw=0.5, zorder=2 + (not flag))
    q = o[dn].iloc[0]
    ax.plot([0, 1], [q.old_px, q.new_px], color=RED, lw=1.2, marker='o', ms=3, zorder=5)
    ax.text(1.12, 30.5, 'release\nnot given', fontsize=6.2, ha='right', va='center', linespacing=1.05)
    ax.text(0.04, 11.0, 'given', fontsize=6.2, ha='left', va='center', color='#5A5A5A')
    f, w = o[~o.label_input], o[o.label_input]
    frame(ax, ['as\nshipped', 'one\norder'], (0, 40), 10, 5, 'Landmark error (px)', '(c) Landmark order',
          f'{(f.old_px - f.new_px).median():.1f}', f'{lead_px:.2f}')
    say('Fig1c', len(f), 'runs not given the release', f'{f.old_px.median():.1f} -> {f.new_px.median():.1f}', '|',
        len(w), 'given', f'{w.old_px.median():.1f} -> {w.new_px.median():.1f}')

    # (d) Hausdorff code
    h = csv('hd95_old_vs_fixed.csv').set_index('model')
    lines(axes[3], h.hd95_px_old, h.hd95_px)
    c18 = [m for m in h.index if m == 'main' or m.startswith(('seg_', 'joint_'))]
    two = h.loc[c18].hd95_px.nsmallest(2)
    dh = h.hd95_px - h.hd95_px_old
    frame(axes[3], ['all mask\npixels', 'outline\npixels'], (0, 24), 5, 2.5, 'HD95 (px)', '(d) Hausdorff code',
          f'{dh.median():.1f}', f'{two.iloc[1] - two.iloc[0]:.2f}')
    say('Fig1d', len(h), 'models, change', f'{dh.median():.2f} ({dh.min():.2f} to {dh.max():.2f}); best two of', len(c18),
        two.round(3).to_dict())

    # (e) averaged weights
    b = csv('bn_same_weights_summary.csv', index_col=0).dropna(subset=['dice_ema'])
    db = b.dice_raw - b.dice_ema
    lines(axes[4], b.dice_ema, b.dice_raw, color=MID, lw=0.6)
    frame(axes[4], ['averaged\ncopy', 'raw\ncopy'], (0, 1), 0.2, 0.1, 'Dice', '(e) Stale BatchNorm', f'{db.median():.2f}',
          f'{lead_dice:.4f}')
    say('Fig1e', len(b), 'checkpoints, averaged', round(b.dice_ema.min(), 3), round(b.dice_ema.max(), 3), 'raw',
        round(b.dice_raw.min(), 3), round(b.dice_raw.max(), 3), 'median change', round(db.median(), 3))

    # spanners, as in a table head
    for i, j, text in ((0, 2, 'Problems in the datasets'), (3, 3, 'Evaluation choice'), (4, 4, 'Our own error')):
        x0, x1 = axes[i].get_position().x0, axes[j].get_position().x1
        fig.add_artist(Line2D([x0, x1], [0.915, 0.915], color=K, lw=0.5))
        fig.text((x0 + x1) / 2, 0.94, text, ha='center', va='baseline', fontsize=7.5)
    save(fig, 'fig_teaser')


# ---------------------------------------------------------------------------------------------- Fig. 3
SUBSETS = [('JNU-IFM', '', 6224), ('PSFHS', '', 1358), ('MF-Video', 'train', 2569), ('MF-Video', 'val.', 40),
           ('MF-Video', 'test', 300), ('IUGC 2025', 'lab.', 300), ('IUGC 2025', 'unlab.', 33466),
           ('IUGC 2025', 'val.', 100), ('IUGC 2025', 'test', 501)]


def fig_overlap():
    M = csv('release_overlap_pct_twins.csv', index_col=0).to_numpy(float)
    fig = plt.figure(figsize=(FULL, 2.2))
    ax = fig.add_axes([0.176, 0.012, 0.43, 0.775])
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list('b', ['#FFFFFF', '#C9D8EC', '#7FA3D1', '#2F5C9C', '#173A6B'])
    for i in range(9):
        for j in range(9):
            v = M[i, j]
            t = '0' if v == 0 else ('<1' if v < 0.5 else f'{int(v + 0.5)}')
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc=cmap(v / 100), ec=K, lw=0.4, clip_on=False, zorder=1))
            ax.text(j, i, t, ha='center', va='center_baseline', fontsize=6.3, zorder=3, style='italic' if i == j else 'normal',
                    color='#9A9A9A' if v == 0 else ('white' if v > 60 else K))
    ax.tick_params(length=0, which='both')
    ax.set_xticks([])
    ax.set_yticks([])
    for e in (-0.5, 1.5, 4.5, 8.5):  # heavier rules around and between the datasets
        ax.plot([-0.5, 8.5], [e, e], color=K, lw=1.0, clip_on=False, zorder=2, solid_capstyle='projecting')
        ax.plot([e, e], [-0.5, 8.5], color=K, lw=1.0, clip_on=False, zorder=2, solid_capstyle='projecting')
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i, (rel, sub, n) in enumerate(SUBSETS):
        ax.text(-0.72, i, f'{rel} {sub} ({n:,})'.replace('  ', ' '), ha='right', va='center_baseline', fontsize=6.5)
        ax.text(i, -0.72, sub or rel, ha='center',
                va='baseline', fontsize=6.3 if sub else 5.6)
    for i, j, t in ((2, 4, 'MF-Video'), (5, 8, 'IUGC 2025')):
        ax.plot([i - 0.38, j + 0.38], [-1.42, -1.42], color=K, lw=0.5, clip_on=False)
        ax.text((i + j) / 2, -1.6, t, ha='center', va='baseline', fontsize=6.5)
    ax.set_xlim(-0.5, 8.5)
    ax.set_ylim(8.5, -0.5)
    fig.text(0.004, 0.945, '(a) Images of the row with a duplicate in the column (%)', fontsize=7, va='baseline')

    # (b) the in-split test images
    t = csv('twins_exact.csv')
    t = t[t.set == 'in-split test']
    ax = fig.add_axes([0.737, 0.16, 0.253, 0.53])
    fig.text(0.642, 0.945, '(b) Closest training image of each test image', fontsize=7, va='baseline')
    cats = [('duplicate, other dataset', '#173A6B', 'white'), ('duplicate, same dataset', '#7FA3D1', K),
            ('near-copy', '#DCE6F3', K), ('neither', 'white', K)]
    for y, (ds, lab) in enumerate((('JNU-IFM', 'JNU-IFM'), ('PSFHS', 'PSFHS'), ('MF-Video', 'MF-Video'),
                                   ('IUGC2024', 'IUGC 2025'))):
        g = t[t.dataset == ds]
        tw, near, same = g.best_corr >= 0.99, g.best_corr >= 0.95, g.train_dataset == ds
        parts = np.array([(tw & ~same).sum(), (tw & same).sum(), (near & ~tw).sum(), (~near).sum()]) / len(g) * 100
        x = 0
        for (_, c, ink), v in zip(cats, parts):
            ax.barh(y, v, left=x, height=0.66, color=c, edgecolor=K, lw=0.4)
            if v >= 7:
                ax.text(x + v / 2, y, f'{v:.0f}', ha='center', va='center_baseline', fontsize=6.3, color=ink)
            x += v
        ax.text(-2.5, y, f'{lab} ({len(g)})', ha='right', va='center_baseline', fontsize=6.5)
        say('Fig2b', lab, len(g), parts.round(1).tolist())
    ax.set_ylim(3.6, -0.6)
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    ax.tick_params(top=False, right=False, left=False, direction='out')
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
    ax.spines['bottom'].set_position(('outward', 2))
    ax.set_xlabel('In-split test images (%)')
    fig.legend(handles=[Patch(fc=c, ec=K, lw=0.4, label=n) for n, c, _ in cats], loc='upper left',
               bbox_to_anchor=(0.639, 0.925), ncol=2, fontsize=6.3, columnspacing=1.2, handlelength=1.1, handleheight=0.8,
               labelspacing=0.25)
    save(fig, 'fig_overlap')


# ---------------------------------------------------------------------------------------------- F1
def fig_twins():
    s = seg_table()
    j = s[(s.dataset == 'JNU-IFM') & ~s.model.isin(N['models_below_floor'])]
    edges = [-1, 0.90, 0.95, 0.99, 1.01]
    j = j.assign(b=pd.cut(j.r, edges, labels=False, right=False))
    tab = j.groupby(['model', 'b']).dice.mean().unstack()
    n = j[j.model == 'main'].b.value_counts().sort_index()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(COL, 1.9), gridspec_kw=dict(width_ratios=[1.3, 1]))
    fig.subplots_adjust(left=0.112, right=0.99, top=0.91, bottom=0.235, wspace=0.36)
    for m in tab.index.drop('main'):
        ax.plot(range(4), tab.loc[m], color=LIGHT, lw=0.5, zorder=2)
    ax.plot(range(4), tab.loc['main'], color=RED, marker='o', ms=3.2, lw=1.2, zorder=5)
    ax.set_xlim(-0.3, 3.3)
    ax.set_ylim(0.895, 0.995)
    ax.set_xticks(range(4))
    ax.set_xticklabels([])
    ax.tick_params(axis='x', length=0)
    for x, (lab, k) in enumerate(zip(('< 0.90', '0.90\N{EN DASH}0.95', '0.95\N{EN DASH}0.99', '\N{GREATER-THAN OR EQUAL TO} 0.99'), n)):
        for q, line in enumerate((lab, f'({k})')):
            ax.annotate(line, (x, 0), xycoords=('data', 'axes fraction'), xytext=(0, -9 - 7.6 * q),
                        textcoords='offset points', ha='center', va='baseline', fontsize=5.9)
    ax.annotate('Similarity to closest training image', (0.5, 0), xycoords='axes fraction', xytext=(0, -27.5),
                textcoords='offset points', ha='center', va='baseline', fontsize=7)
    ax.yaxis.set_major_locator(MultipleLocator(0.02))
    ax.yaxis.set_minor_locator(MultipleLocator(0.01))
    ax.set_ylabel('Dice, JNU-IFM')
    tag(ax, f'(a) {len(tab)} segmentation models')
    say('Fig7a', len(tab), 'models, images per bin', n.tolist(), 'DescentNet', tab.loc['main'].round(3).tolist())

    g = csv('insplit_vs_heldout_px.csv', index_col=0).drop(index=['abl_D1'], errors='ignore')
    bx.plot([0, 15], [0, 15], color=K, lw=0.5)
    abl = g.index.str.startswith('abl_')
    base = ~abl & (g.index != 'main')
    bx.scatter(g.mean_in[abl], g.mean_held[abl], s=8, facecolor='white', edgecolor='#5A5A5A', lw=0.6, zorder=3, label='ablation')
    bx.scatter(g.mean_in[base], g.mean_held[base], s=8, color='#5A5A5A', lw=0, zorder=4, label='baseline')
    bx.scatter(g.mean_in['main'], g.mean_held['main'], s=15, color=RED, lw=0, zorder=5, label='DescentNet')
    bx.set_xlim(2, 9)
    bx.set_ylim(2, 14.5)
    bx.xaxis.set_major_locator(MultipleLocator(2))
    bx.yaxis.set_major_locator(MultipleLocator(4))
    bx.yaxis.set_minor_locator(MultipleLocator(2))
    bx.annotate('In-split error (px)', (0.5, 0), xycoords='axes fraction', xytext=(0, -19.5), textcoords='offset points',
                ha='center', va='baseline', fontsize=7)
    bx.set_ylabel('Held-out error (px)', labelpad=1.5)
    bx.text(7.35, 6.35, 'equal', fontsize=6.2, ha='center', va='center')
    bx.legend(loc='upper left', fontsize=6.2, handletextpad=0.1, labelspacing=0.25, borderpad=0.1, handlelength=1.2)
    tag(bx, f'(b) {len(g)} landmark models')
    say('Fig7b', len(g), 'models, all above the line', bool((g.mean_held > g.mean_in).all()), 'median rise',
        round((g.mean_held - g.mean_in).median(), 2))
    save(fig, 'fig_twins')


# ---------------------------------------------------------------------------------------------- F8
def _aop(p1, p2, f):
    a, b = p1 - p2, f - p2
    c = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def boot(x, n=5000, seed=0):
    x = np.asarray(x, float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def fig_aop_agreement():
    a = csv('aop_per_image.csv')
    a = a[a.set.str.startswith('IUGC')]
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(FULL, 1.98), gridspec_kw=dict(width_ratios=[1.3, 1.12, 1]))
    fig.subplots_adjust(left=0.055, right=0.995, top=0.905, bottom=0.18, wspace=0.27)

    # (a) Bland-Altman of DescentNet
    g = a[a.model == 'main']
    t, p = g.aop_true_deg.to_numpy(), g.aop_pred_deg.to_numpy()
    d, m = p - t, (p + t) / 2
    bias, sd = d.mean(), d.std(ddof=1)
    lim = (bias - 1.96 * sd, bias + 1.96 * sd)
    ax.axhspan(-8.76, 6.58, color='#E9E9E9', lw=0, zorder=0)
    ax.axhline(0, color=K, lw=0.4, zorder=1)
    out = d < -40
    ax.scatter(m[~out], d[~out], s=5, facecolor='none', edgecolor='#4A4A4A', lw=0.4, zorder=2)
    ax.scatter(m[out], np.full(out.sum(), -38.5), s=9, marker='v', color='#4A4A4A', lw=0, zorder=2)
    for v, ls in ((bias, '-'), (lim[0], (0, (4, 2.5))), (lim[1], (0, (4, 2.5)))):
        ax.axhline(v, color=RED, lw=0.8, ls=ls, zorder=3)
        ax.text(167, v + 0.8, f'{v:+.1f}\N{DEGREE SIGN}'.replace('-', '\N{MINUS SIGN}'), fontsize=6.2, ha='right',
                va='bottom' if v != bias else 'top', color=RED) if v != bias else ax.text(
            167, v - 1.0, f'\N{MINUS SIGN}{-v:.1f}\N{DEGREE SIGN}', fontsize=6.2, ha='right', va='top', color=RED)
    sl, ic = np.polyfit(m, d, 1)
    xx = np.array([m.min(), m.max()])
    ax.plot(xx, ic + sl * xx, color=K, lw=1.0, zorder=4)
    ax.set_xlim(65, 169)
    ax.set_ylim(-41, 25)
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.yaxis.set_minor_locator(MultipleLocator(10))
    ax.set_xlabel('Mean of DescentNet and reference AoP (\N{DEGREE SIGN})')
    ax.set_ylabel('Difference (\N{DEGREE SIGN})', labelpad=0)
    tag(ax, '(a) DescentNet against the reference')
    say('Fig11a bias', round(bias, 2), 'limits', np.round(lim, 2).tolist(), 'slope', round(sl, 3), 'below axis', int(out.sum()),
        'all images', len(d))

    # (b) signed error along the reference AoP, ten groups of about 50 images
    t0 = a[a.model == 'main'].set_index('id').aop_true_deg
    q = np.quantile(t0, np.linspace(0, 1, 11))
    grp = pd.Series(np.clip(np.searchsorted(q, t0, side='right') - 1, 0, 9), index=t0.index)
    xm = t0.groupby(grp).mean()
    for k, (mod, name, c, mk) in enumerate(FOUR):
        e = a[a.model == mod].set_index('id')
        e = (e.aop_pred_deg - e.aop_true_deg).reindex(t0.index)
        y = e.groupby(grp).mean()
        bx.plot(xm, y, color=c, marker=mk, ms=3, lw=0.9, label=name, zorder=5 - k)
        third = pd.qcut(t0, 3, labels=False)
        say('Fig11b', name, 'thirds', e.groupby(third).mean().round(2).tolist(), 'last group', round(y.iloc[-1], 1))
    say('Fig11b group sizes', grp.value_counts().sort_index().tolist(), 'mean AoP', xm.round(0).tolist())
    bx.axhline(0, color=K, lw=0.4, zorder=1)
    bx.axvline(120, color=K, lw=0.5, ls=(0, (4, 2.5)), zorder=1)
    bx.text(121, 4.6, '120\N{DEGREE SIGN}', fontsize=6.2, ha='left', va='center')
    bx.set_xlim(76, 138)
    bx.set_ylim(-14, 6)
    bx.xaxis.set_major_locator(MultipleLocator(10))
    bx.yaxis.set_major_locator(MultipleLocator(4))
    bx.yaxis.set_minor_locator(MultipleLocator(2))
    bx.set_xlabel('Reference AoP (\N{DEGREE SIGN})')
    bx.set_ylabel('Mean signed error (\N{DEGREE SIGN})', labelpad=0)
    bx.legend(loc='lower left', fontsize=6.3, labelspacing=0.3)
    tag(bx, '(b) Error along the angle')

    # (c) AoP error when only the named point comes from the model
    sets = [('all three\npoints', ('PS1', 'PS2', 'FH2')), ('upper end\nPS1', ('PS1',)), ('lower end\nPS2', ('PS2',)),
            ('head\nFH2', ('FH2',))]
    for k, (mod, name, c, mk) in enumerate(FOUR):
        g = a[a.model == mod]
        T = {z: g[[f'{z}_true_x', f'{z}_true_y']].to_numpy(float) for z in ('PS1', 'PS2', 'FH2')}
        P = {z: g[[f'{z}_pred_x', f'{z}_pred_y']].to_numpy(float) for z in ('PS1', 'PS2', 'FH2')}
        v = []
        for i, (_, use) in enumerate(sets):
            z = {u: (P[u] if u in use else T[u]) for u in T}
            e = np.abs(_aop(z['PS1'], z['PS2'], z['FH2']) - g.aop_true_deg.to_numpy())
            lo, hi = boot(e)
            x = i + (k - 1.5) * 0.17
            cx.plot([x, x], [lo, hi], color=c, lw=0.8, zorder=2)
            cx.plot(x, e.mean(), color=c, marker=mk, ms=3.2, zorder=3)
            v.append(round(e.mean(), 2))
        say('Fig11c', name, v)
    cx.axvline(0.5, color='#9A9A9A', lw=0.4)
    cx.set_xlim(-0.5, 3.5)
    cx.set_ylim(0, 6.5)
    cx.set_xticks(range(4))
    cx.set_xticklabels([z for z, _ in sets], linespacing=1.05, fontsize=6.2)
    cx.tick_params(axis='x', length=0)
    cx.yaxis.set_major_locator(MultipleLocator(2))
    cx.yaxis.set_minor_locator(MultipleLocator(1))
    cx.set_ylabel('AoP error (\N{DEGREE SIGN})')
    tag(cx, '(c) Points taken from the model')
    save(fig, 'fig_aop_agreement')


# ---------------------------------------------------------------------------------------------- supplement
def fig_masks():
    s = seg_table()
    m = s.groupby('model').dice.mean().sort_values(ascending=False)
    floor = N['floor_all_exact']
    c = csv('coverage_per_image.csv')
    w = c.pivot_table(index='id', columns='model', values='ps_covered').dropna()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(COL, 1.9), gridspec_kw=dict(width_ratios=[1.12, 1]))
    fig.subplots_adjust(left=0.13, right=0.985, top=0.91, bottom=0.185, wspace=0.42)
    x = np.arange(1, len(m) + 1)
    other = ~m.index.isin(['main', 'abl_A4'])
    ax.axhline(floor, color=K, lw=0.7, ls=(0, (4, 2.5)))
    ax.plot(x[other], m[other], 'o', ms=2.6, mfc='white', mec='#5A5A5A', mew=0.6)
    for k, c_, mk, lab, off in (('main', RED, 'o', 'DescentNet', (8, 0.9675)), ('abl_A4', BLUE, 's', 'A4', (18.5, 0.9660))):
        i = list(m.index).index(k)
        ax.plot(x[i], m[k], mk, ms=3.4, color=c_, zorder=5)
        ax.text(*off, lab, fontsize=6.2, ha='center', va='center')
    ax.text(1, floor - 0.0014, 'head only', fontsize=6.2, va='top', ha='left')
    ax.set_xlim(-0.5, 40.5)
    ax.set_ylim(0.900, 0.972)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.yaxis.set_major_locator(MultipleLocator(0.02))
    ax.yaxis.set_minor_locator(MultipleLocator(0.01))
    ax.set_xlabel('Models, best to worst')
    ax.set_ylabel('Merged Dice')
    tag(ax, f'(a) {len(m)} models')
    fm, am = w['main'] < 0.5, w['abl_A4'] < 0.5
    bx.axhline(0.5, color=K, lw=0.4, ls=(0, (4, 2.5)))
    bx.axvline(0.5, color=K, lw=0.4, ls=(0, (4, 2.5)))
    for sel, col, mk in ((~fm & ~am, '#A8A8A8', 'o'), (fm & ~am, RED, 'o'), (am & ~fm, BLUE, 's'), (fm & am, K, 'D')):
        bx.scatter(w['abl_A4'][sel], w['main'][sel], s=4.5, marker=mk, facecolor='none', edgecolor=col, lw=0.5, clip_on=False,
                   zorder=3)
    for (tx, ty), k in (((0.75, 0.32), (fm & ~am).sum()), ((0.25, 0.75), (am & ~fm).sum()), ((0.25, 0.25), (fm & am).sum()),
                        ((0.64, 0.92), (~fm & ~am).sum())):
        bx.text(tx, ty, str(k), fontsize=7, ha='center', va='center')
    bx.set_xlim(-0.03, 1.03)
    bx.set_ylim(-0.03, 1.03)
    bx.set_xticks([0, 0.5, 1])
    bx.set_yticks([0, 0.5, 1])
    bx.set_xticklabels(['0', '0.5', '1'])
    bx.set_yticklabels(['0', '0.5', '1'])
    bx.set_xlabel('Covered by A4')
    bx.set_ylabel('Covered by DescentNet', labelpad=1)
    tag(bx, f'(b) Symphysis, {len(w)} images')
    say('masks', len(m), 'models; below floor', int((m < floor).sum()), 'best minus floor', round(m.max() - floor, 4),
        'missed DescentNet', int(fm.sum()), 'A4', int(am.sum()), 'both', int((fm & am).sum()))
    save(fig, 'fig_masks')


def fig_threshold():
    c = csv('C_mask_thresholds_per_image.csv')
    c = c[c.ps_pixels > 0]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(COL, 1.75), gridspec_kw=dict(width_ratios=[1.15, 1]))
    fig.subplots_adjust(left=0.105, right=0.985, top=0.9, bottom=0.2, wspace=0.36)
    for m, name, col, mk, at in (('main', 'DescentNet', RED, 'o', (0.12, 43)), ('abl_A4', 'A4', BLUE, 's', (0.80, 8.0)),
                                 ('joint_dtnet', 'DTNet-style', AMBER, '^', (0.50, 19.5))):
        q = c[c.model == m].assign(miss=lambda d: d.ps_coverage < 0.5).groupby('threshold').miss.sum()
        ax.plot(q.index, q.values, color=col, marker=mk, ms=3)
        ax.text(*at, name, fontsize=6.3, va='center')
        say('threshold', name, q.to_dict())
    ax.axvline(0.5, color=K, lw=0.4, ls=(0, (4, 2.5)), zorder=1)
    ax.set_xlim(0.03, 0.97)
    ax.set_ylim(0, 50)
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.set_xlabel('Mask threshold')
    ax.set_ylabel('Symphyses missed')
    tag(ax, '(a) 619 images')
    v = c[(c.model == 'main') & (c.threshold == 0.5) & (c.ps_coverage < 0.5)].p_max_on_ps.to_numpy()
    bx.hist(v, bins=np.linspace(0, 1, 11), color='#E3A3AC', edgecolor=K, lw=0.5)
    bx.axvline(np.median(v), color=RED, lw=1.0)
    bx.text(np.median(v) + 0.03, 17.6, f'median {np.median(v):.2f}', fontsize=6.3, va='center')
    bx.set_xlim(0, 1)
    bx.set_ylim(0, 20)
    bx.set_xticks([0, 0.25, 0.5, 0.75, 1])
    bx.set_xticklabels(['0', '0.25', '0.5', '0.75', '1'])
    bx.yaxis.set_major_locator(MultipleLocator(5))
    bx.set_xlabel('Highest probability')
    bx.set_ylabel('Images')
    tag(bx, f'(b) DescentNet\'s {len(v)} misses')
    save(fig, 'fig_threshold')


def fig_code():
    h = csv('hd95_old_vs_fixed.csv').set_index('model')
    b = csv('bn_same_weights_summary.csv', index_col=0).dropna(subset=['dice_ema']).sort_values('dice_ema', ascending=False)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(COL, 1.95), gridspec_kw=dict(width_ratios=[1, 0.92]))
    fig.subplots_adjust(left=0.105, right=0.985, top=0.91, bottom=0.18, wspace=0.95)
    ax.plot([0, 40], [0, 40], color=K, lw=0.5)
    pick = {'main': (RED, 'o'), 'abl_A4': (BLUE, 's'), 'seg_swinunetr': (K, 'D')}  # named in the caption
    o = h.drop(index=list(pick))
    ax.plot(o.rank_old, o.rank_new, 'o', ms=2.6, mfc='white', mec='#5A5A5A', mew=0.6)
    for m, (c, mk) in pick.items():
        ax.plot(h.rank_old[m], h.rank_new[m], mk, color=c, ms=3.6, zorder=5)
    ax.set_xlim(-0.5, 41)
    ax.set_ylim(-0.5, 41)
    ax.set_xticks([1, 10, 20, 30, 39])
    ax.set_yticks([1, 10, 20, 30, 39])
    ax.set_xlabel('Rank, all pixels')
    ax.set_ylabel('Rank, outline', labelpad=1)
    tag(ax, '(a) HD95 rank, 39 models')
    for i, m in enumerate(b.index):
        bx.plot([b.dice_ema[m], b.dice_raw[m]], [i, i], color='#9A9A9A', lw=0.7, zorder=1)
    bx.plot(b.dice_ema, range(len(b)), 'o', ms=3.2, mfc='white', mec=K, mew=0.7, label='averaged', clip_on=False, zorder=3)
    bx.plot(b.dice_raw, range(len(b)), 'o', ms=3.2, color=K, label='raw', zorder=3)
    bx.set_yticks(range(len(b)))
    bx.set_yticklabels([NAME[m].replace(' + boundary', ' + b.') for m in b.index], fontsize=6)
    bx.tick_params(axis='y', length=0)
    bx.set_ylim(len(b) - 0.4, -0.6)
    bx.set_xlim(0, 1)
    bx.set_xticks([0, 0.5, 1])
    bx.set_xticklabels(['0', '0.5', '1'])
    bx.set_xlabel('Dice')
    tag(bx, '(b)')
    bx.legend(loc='lower right', bbox_to_anchor=(1.02, 0.985), ncol=2, fontsize=6.3, columnspacing=0.8, handletextpad=0.1,
              handlelength=1.1, borderaxespad=0)
    say('code: DescentNet', h.rank_old['main'], h.rank_new['main'], 'A4', h.rank_old['abl_A4'], h.rank_new['abl_A4'], 'Swin UNETR-style',
        h.rank_old['seg_swinunetr'], h.rank_new['seg_swinunetr'], 'Spearman',
        round(h.rank_old.corr(h.rank_new, method='pearson'), 2))
    save(fig, 'fig_code')


DEC = ['soft-argmax (trained)', 'argmax', 'local soft-argmax 8 px', 'local soft-argmax 16 px', 'local soft-argmax 24 px']


def fig_decoder():
    a, h = csv('A_decoders_per_image.csv'), csv('A_heatmap_stats.csv')
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(COL, 1.95), gridspec_kw=dict(width_ratios=[1.12, 1]))
    fig.subplots_adjust(left=0.095, right=0.985, top=0.905, bottom=0.225, wspace=0.33)
    for m, name, c, mk in FOUR:
        y = [a[(a.model == m) & (a.decoder == d)].aop_err.abs().mean() for d in DEC]
        ax.plot([0], y[:1], color=c, marker=mk, ms=3.2, ls='')
        ax.plot(range(1, 5), y[1:], color=c, marker=mk, ms=3.2)
        ax.plot([0, 1], y[:2], color=c, lw=0.6, ls=(0, (2, 1.5)))
        say('decoder', name, np.round(y, 2).tolist())
        e = a[(a.model == m) & (a.decoder == DEC[0])].set_index('id').aop_err.abs()
        sp = h[(h.model == m) & (h.landmark == 'FH2')].set_index('id').spread_px.loc[e.index]
        big = (e.loc[sp.sort_values(ascending=False, kind='stable').index] > 20).to_numpy()
        frac = np.arange(len(big) + 1) / len(big) * 100
        bx.plot(frac, np.concatenate([[0], np.cumsum(big)]) / big.sum() * 100, color=c, lw=1.0, drawstyle='steps-post')
    for x, y, t in ((2.5, 13.4, 'PHD-Net-style'), (2.5, 9.6, 'DTNet-style'), (2.5, 6.35, 'DescentNet'), (2.5, 3.6, 'A4')):
        ax.text(x, y, t, fontsize=6.3, ha='center', va='center')
    ax.set_xlim(-0.35, 4.35)
    ax.set_ylim(0, 15)
    ax.yaxis.set_major_locator(MultipleLocator(4))
    ax.yaxis.set_minor_locator(MultipleLocator(2))
    ax.set_xticks(range(5))
    ax.set_xticklabels(['whole\nmap', 'peak', '8 px', '16 px', '24 px'], linespacing=1.05)
    ax.tick_params(axis='x', length=0)
    ax.set_ylabel('AoP error (\N{DEGREE SIGN})')
    tag(ax, '(a) How the heatmap is read')
    bx.plot([0, 30], [0, 30], color=K, lw=0.5, ls=(0, (4, 2.5)))
    bx.text(20, 15.5, 'random', fontsize=6.3, ha='left', va='center')
    bx.set_xlim(0, 30)
    bx.set_ylim(0, 103)
    bx.xaxis.set_major_locator(MultipleLocator(10))
    bx.xaxis.set_minor_locator(MultipleLocator(5))
    bx.yaxis.set_major_locator(MultipleLocator(25))
    bx.set_xlabel('Images set aside (%)')
    bx.set_ylabel('Large errors caught (%)', labelpad=1)
    tag(bx, '(b) Widest heatmaps first')
    save(fig, 'fig_decoder')


def fig_zoom():
    """Rise in AoP error and fall in Dice at six zoom levels. Thick lines are the run with seed 42, thin lines the other two runs."""
    d = csv('zoom_range_runs.csv')
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(COL, 1.95), gridspec_kw=dict(width_ratios=[1, 1]))
    fig.subplots_adjust(left=0.095, right=0.985, top=0.905, bottom=0.19, wspace=0.38)
    for a, col in ((ax, 'daop'), (bx, 'dice_change')):
        a.axvspan(0.8, 1.25, color='#EDEDED', lw=0, zorder=0)
        a.axhline(0, color=K, lw=0.4, zorder=1)
        for n, c, mk, mfc in (('A4', BLUE, 's', BLUE), ('DescentNet', RED, 'o', RED), ('A4 + scale aug.', BLUE, 's', 'white')):
            p = d[d.network == n].pivot(index='zoom', columns='seed', values=col)
            p.loc[1.0] = 0.0   # no zoom, no change
            p = p.sort_index()
            for s in p.columns.drop(42):
                a.plot(p.index, p[s], color=c, lw=0.4, alpha=0.45, zorder=2)
            m = p[42]
            a.plot(m.index, m, color=c, lw=1.1, ls='-' if mfc != 'white' else (0, (3, 1.4)), zorder=3)
            m = m.drop(1.0)
            a.plot(m.index, m, color=c, ls='', marker=mk, ms=3.2, mfc=mfc, mew=0.8, zorder=4)
            say('zoom', col, n, m.round(3).tolist())
        a.set_xlim(0.55, 1.55)
        a.set_xticks([0.6, 0.8, 1.0, 1.25, 1.5])
        a.set_xticklabels(['0.6', '0.8', '1', '1.25', '1.5'])
        a.set_xticks([0.7, 1.35], minor=True)
        a.set_xlabel('Zoom')
    ax.set_ylim(-2, 37)
    ax.yaxis.set_major_locator(MultipleLocator(10))
    bx.set_ylim(-0.32, 0.03)
    bx.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.set_ylabel('Rise in AoP error (\N{DEGREE SIGN})')
    bx.set_ylabel('Change in Dice', labelpad=1)
    ax.text(0.70, 31.2, 'A4', fontsize=6.3, ha='left', va='center')
    ax.annotate('DescentNet', (0.645, 15.8), xytext=(0.86, 23), fontsize=6.3, ha='left', va='center', arrowprops=dict(arrowstyle='-', lw=0.4, shrinkA=1, shrinkB=1))
    bx.text(1.02, -0.225, 'A4 + scale aug.', fontsize=6.3, ha='left', va='center')
    bx.plot([0.90, 0.99], [-0.225, -0.225], color=BLUE, lw=1.1, ls=(0, (3, 1.4)))
    bx.text(1.02, -0.265, 'trained range', fontsize=6.3, ha='left', va='center')
    bx.add_patch(plt.Rectangle((0.90, -0.276), 0.09, 0.022, color='#DCDCDC', lw=0))
    tag(ax, '(a) Angle')
    tag(bx, '(b) Masks')
    save(fig, 'fig_zoom')


def fig_xai():
    """Panels (a) and (b) from the per-image values. Panel (c) shows four square crops of images of the releases, which are not
    in the repository: prediction and Grad-CAM of IUGC 2025 2024_3_101 and of JNU-IFM 20190904T101559_69, cut from the sheets
    that scripts/explain.py writes. Put them as four PNG files, in this order by name, into a folder and give that folder in the
    environment variable XAI_CROPS. Without it, (c) stays empty."""
    sa, fa = csv('xai_sanity.csv'), csv('xai_faithfulness.csv')
    crops = os.environ.get('XAI_CROPS')
    fig = plt.figure(figsize=(FULL, 1.42))
    ax, bx = fig.add_axes([0.048, 0.21, 0.160, 0.664]), fig.add_axes([0.252, 0.21, 0.200, 0.664])
    rng = np.random.default_rng(1)

    def strip(ax, x, v, med):
        ax.scatter(x + rng.uniform(-0.17, 0.17, len(v)), v, s=5, facecolor='none', edgecolor='#6A6A6A', lw=0.5, zorder=2)
        ax.plot([x - 0.3, x + 0.3], [med] * 2, color=K, lw=1.2, zorder=3)

    for i, c in enumerate(('rho_mask_cam_trained_vs_random', 'rho_fh2_cam_trained_vs_random', 'rho_mask_ig_trained_vs_random')):
        strip(ax, i, sa[c], sa[c].median())
        say('xai', c, 'mean', round(sa[c].mean(), 2), 'median', round(sa[c].median(), 2), 'n', len(sa))
    ax.axhline(0, color=K, lw=0.4, zorder=1)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-0.3, 1.02)
    ax.set_xticks(range(3))
    ax.set_xticklabels(['Grad-CAM\nmask', 'Grad-CAM\nhead', 'IG\nmask'], fontsize=5.4, linespacing=1.05)
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.yaxis.set_minor_locator(MultipleLocator(0.25))
    ax.set_ylabel('Trained vs random', labelpad=1)
    tag(ax, '(a) Rank correlation')
    for i, c in enumerate(('ig_aop', 'occlusion_aop', 'gradcam_aop', 'shap_aop', 'random_aop')):
        strip(bx, i, fa[c].clip(lower=0.03), fa[c].median())
        say('xai deletion', c, 'median', round(fa[c].median(), 1), 'mean', round(fa[c].mean(), 1))
    bx.set_yscale('log')
    bx.set_ylim(0.02, 200)
    bx.set_yticks([0.1, 1, 10, 100])
    bx.set_yticklabels(['0.1', '1', '10', '100'])
    bx.set_xlim(-0.5, 4.5)
    bx.set_xticks(range(5))
    bx.set_xticklabels(['IG', 'occlu-\nsion', 'Grad-\nCAM', 'SHAP', 'random'], fontsize=5.8, linespacing=1.05)
    bx.set_ylabel('AoP change (\N{DEGREE SIGN})', labelpad=0)
    tag(bx, '(b) Top 10% of pixels deleted')
    for a_ in (ax, bx):
        a_.tick_params(axis='x', length=0)
    names = sorted(f for f in os.listdir(crops) if f.endswith('.png')) if crops else []
    heads = ['prediction', 'Grad-CAM', 'prediction', 'Grad-CAM']
    x, w = 0.4645, 0.1318
    for k, f in enumerate(names):
        q = fig.add_axes([x + k * (w + 0.0028), 0.21, w, 0.664])
        q.imshow(np.asarray(Image.open(os.path.join(crops, f)).convert('RGB')), interpolation='none')  # uint8, pixels unchanged
        q.axis('off')
        q.text(0.5, -0.035, heads[k], transform=q.transAxes, ha='center', va='top', fontsize=6.3)
        if k in (0, 2):
            q.text(0, 1.045, ('(c) IUGC 2025', 'JNU-IFM, burned-in text')[k // 2], transform=q.transAxes, fontsize=7,
                   va='baseline')
    save(fig, 'fig_xai')


ALL = {f.__name__: f for f in (fig_teaser, fig_overlap, fig_twins, fig_aop_agreement, fig_masks, fig_threshold,
                               fig_code, fig_decoder, fig_zoom, fig_xai)}

if __name__ == '__main__':
    for n in (sys.argv[4].split(',') if len(sys.argv) > 4 else ALL):
        ALL[n]()
    print('\n'.join(LOG))
