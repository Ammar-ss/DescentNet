"""outline_failures.py - when does the head point read from the mask outline go wrong?

    python3 analysis/outline_failures.py release/outline_reading OUT.csv

For each held-out image and network: do the head and the symphysis touch in the predicted mask, how large is the second
largest piece next to the head, and how do the two readings compare (heatmap, tangent on the far side, tangent nearer to
the heatmap point). Behind the last paragraph on Table S24 in the paper's supplement.
"""
import os, sys
import cv2, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'audit'))
import tangent_from_mask as T

D, OUT = sys.argv[1:3]; R = pd.read_csv(os.path.join(D, 'per_image.csv')); I = pd.read_csv(os.path.join(D, 'images.csv')); rows = []
yy, xx = np.mgrid[:256, :256]; G = np.stack([xx, yy], -1).astype(float)
for m in ('main', 'abl_A4', 'joint_dtnet'):
    M = np.unpackbits(np.load(os.path.join(D, m + '.npz'))['mask'], axis=1).reshape(-1, 256, 256).astype(bool)
    H = R[(R.model == m) & (R['set'] == 'held-out')]; H = H.set_index(H.id.astype(str))
    for i, s in enumerate(I.itertuples()):
        if s.set != 'held-out': continue
        r = H.loc[str(s.id)]; p1, p2 = np.array([r.PS1_x, r.PS1_y]), np.array([r.PS2_x, r.PS2_y]); band = max(5., .2 * np.linalg.norm(p1 - p2)); d = T.seg_dist(G, p1, p2)
        _, whole = cv2.connectedComponents(M[i].astype(np.uint8), connectivity=4); n, lab, st, _ = cv2.connectedComponentsWithStats((M[i] & (d > band)).astype(np.uint8), connectivity=4)
        a = np.sort(st[1:, 4])[::-1]; head = lab == 1 + int(np.argmax(st[1:, 4])); near = M[i] & (d <= band / 2)
        rows.append(dict(model=m, id=s.id, aop_true=r.aop_true, heatmap_error=r.heatmap_aop_err, outline_error=r['far-side_aop_err'], other_tangent_error=r.near_aop_err, no_tangent=int(r.no_tangent),
                         touching=int(bool((set(np.unique(whole[head])) & set(np.unique(whole[near]))) - {0})), second_piece=round(float(a[1] / a[0]) if len(a) > 1 else 0., 4)))
O = pd.DataFrame(rows); O.to_csv(OUT, index=False)
for m, g in O.groupby('model', sort=False):
    w = g.outline_error.abs() - g.heatmap_error.abs(); t = g.touching == 1
    print(m, '| no tangent', g.no_tangent.sum(), '| touching', t.sum(), 'mean outline error there %.1f' % g.outline_error[t].abs().mean(), '| second piece of 5%% or more: %d' % (g.second_piece >= .05).sum(),
          '| outline worse by >10:', (w > 10).sum(), 'better by >10:', (w < -10).sum(), '| rules differ:', ((g.outline_error - g.other_tangent_error).abs() > 1e-6).sum())
