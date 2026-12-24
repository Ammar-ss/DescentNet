#!/usr/bin/env python
"""Look for test images that also appear (identically or almost) in the training set.

For every test image, find the most similar training image of the same dataset, using the
correlation of 64x64 thumbnails. Correlation >= 0.99 means essentially the same picture
(a duplicate, or neighbouring video frames).

    python scripts/check_leakage.py          # -> runs/eval/leakage.csv + a summary on screen
"""
import os, sys, csv
import numpy as np


def thumbs(ds, idx):
    import cv2
    out = []
    for i in idx:
        im = ds[i]['image'][0].numpy().astype(np.float32)
        t = cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA).ravel()
        t = t - t.mean(); n = np.linalg.norm(t)
        out.append(t / n if n > 0 else t)
    return np.stack(out) if out else np.zeros((0, 64 * 64), np.float32)


def main(setup_fn=None, out=None):
    from descentnet import config as C
    from descentnet.data import DNDataset, setup
    split_seed = C.CFG.get('SPLIT_SEED'); split_seed = 42 if split_seed is None else int(split_seed)
    sp = (setup_fn or setup)(seed=split_seed, smoke=False)
    tr, te = sp['tr'], sp['te']
    out = out or os.path.join(C.SAVE_ROOT, 'eval', 'leakage.csv'); os.makedirs(os.path.dirname(out), exist_ok=True)
    rows = []
    print(f'\n{"dataset":10s} {"test":>5s} {"near-duplicate in train (corr>=0.99)":>38s} {"median best corr":>17s}')
    for ds_name in sorted({s['dataset'] for s in te}):
        ti = [i for i, s in enumerate(te) if s['dataset'] == ds_name]
        ri = [i for i, s in enumerate(tr) if s['dataset'] == ds_name]
        if not ti or not ri: continue
        T = thumbs(DNDataset(te, augment=False), ti); R = thumbs(DNDataset(tr, augment=False), ri)
        best = []
        for k in range(0, len(T), 256):
            sim = T[k:k + 256] @ R.T
            j = sim.argmax(1); best += list(zip(sim[np.arange(len(j)), j], j))
        n_dup = 0
        for (c, j), i in zip(best, ti):
            n_dup += c >= 0.99
            rows.append({'dataset': ds_name, 'test_id': te[i].get('id'), 'closest_train_id': tr[ri[j]].get('id'),
                         'correlation': round(float(c), 4), 'has_landmarks': te[i]['task'].get('has_landmarks'),
                         'has_seg': te[i]['task'].get('has_segmentation')})
        cs = [float(c) for c, _ in best]
        print(f'{ds_name:10s} {len(ti):5d} {n_dup:22d} ({100 * n_dup / len(ti):4.0f}%)       {np.median(cs):17.3f}')
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'\nsaved {out}')


if __name__ == '__main__':
    main()
