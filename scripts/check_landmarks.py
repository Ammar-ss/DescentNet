#!/usr/bin/env python
"""Draw the ground-truth landmarks exactly as the training pipeline sees them, on
images from IUGC2024 and MF-Video, to check that they sit on the right anatomy.

    python scripts/check_landmarks.py            # -> runs/eval/landmark_check.png

Filled dots   = landmarks as loaded (what the models are trained on)
Hollow rings  = the same points with x and y swapped (what they would be if a loader
                read the coordinate order the wrong way round)
Green outline = segmentation mask (if the image has one)
PS1 red, PS2 orange, FH1 blue, FH2 cyan.
"""
import os, random, argparse
import numpy as np


def main(argv=None, samples=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=6, help='images per dataset')
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from descentnet import config as C
    from descentnet.data import DNDataset, load_all_datasets
    if samples is None:
        samples = load_all_datasets(C.PATHS)
    out = a.out or os.path.join(C.SAVE_ROOT, 'eval', 'landmark_check.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)

    names = ['PS1', 'PS2', 'FH1', 'FH2']; cols = ['red', 'orange', 'deepskyblue', 'cyan']
    rng = random.Random(0)
    groups = []
    for ds in ('IUGC2024', 'MF-Video'):
        pool = [s for s in samples if s.get('dataset') == ds and s['task'].get('has_landmarks')]
        groups.append((ds, rng.sample(pool, min(a.n, len(pool)))))
    ncol = max(len(g) for _, g in groups)
    fig, axes = plt.subplots(2, ncol, figsize=(3.2 * ncol, 7.6), squeeze=False)
    for r, (ds, picks) in enumerate(groups):
        fd = DNDataset(picks, augment=False)
        for c in range(ncol):
            ax = axes[r][c]; ax.axis('off')
            if c >= len(picks): continue
            it = fd[c]
            img = it['image'][0].numpy(); msk = it['mask'][0].numpy()
            ax.imshow(img, cmap='gray', vmin=0, vmax=1)
            if it['has_seg'] > 0 and msk.any():
                ax.contour(msk, levels=[0.5], colors='lime', linewidths=0.8)
            lm = it['lmk_tp'].numpy(); v = it['lmk_tp_valid'].numpy() > 0
            for k in range(4):
                if not v[k]: continue
                x, y = lm[k]
                ax.plot(x, y, 'o', color=cols[k], ms=6, mec='black', mew=0.6)
                ax.plot(y, x, 'o', mfc='none', mec=cols[k], ms=9, mew=1.4)
            ax.set_title(f'{ds}\n{os.path.basename(str(picks[c].get("image_path", "")))[:28]}', fontsize=7)
    handles = [plt.Line2D([], [], marker='o', ls='', color=cols[k], mec='black', label=names[k]) for k in range(4)]
    handles.append(plt.Line2D([], [], marker='o', ls='', mfc='none', mec='gray', ms=9, label='x/y swapped'))
    fig.legend(handles=handles, loc='lower center', ncol=5, fontsize=9, frameon=False)
    fig.suptitle('Ground-truth landmarks as loaded for training (filled) vs x/y swapped (rings)', fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(out, dpi=130); print(f'saved {out}')


if __name__ == '__main__':
    main()
