#!/usr/bin/env python
"""Find each dataset's landmark convention from its own ground-truth AoP.

For every image that has landmarks and a ground-truth Angle of Progression (the labelled images of
MF-Video and IUGC 2025), the AoP is recomputed from the loaded landmarks with the project's formula
(vertex at PS2, angle between PS2->PS1 and PS2->head point), for both PS orders and both head slots.
The loader already reads every file in the one order of release/LANDMARK_CONVENTION.md, so the
combination PS1,PS2 with FH2 must reproduce the angles of both releases.

    python scripts/check_aop.py
"""
import math
import os

import numpy as np


def aop(ps1, ps2, fh):
    v1 = np.array(ps1, float) - np.array(ps2, float)
    v2 = np.array(fh, float) - np.array(ps2, float)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6: return None
    return math.degrees(math.acos(float(np.clip(v1 @ v2 / (n1 * n2), -1, 1))))


def main(samples=None):
    from descentnet import config as C
    from descentnet.data import iugc_release_aop, load_all_datasets
    if samples is None:
        samples = load_all_datasets(C.PATHS, benchmark=True)          # with the labels of the IUGC 2025 test images
    given = {}
    for s in samples:                         # IUGC 2025 keeps the angles of its validation and test images in a file of their own
        if s.get('dataset') == 'IUGC2024' and not s.get('biometry') and s.get('image_path'):
            folder, name = os.path.split(str(s['image_path']))
            if folder not in given:
                given[folder] = iugc_release_aop(folder)
            aop_given = given[folder].get(os.path.splitext(name)[0])
            if aop_given is not None:
                s['biometry'] = {'AoP': aop_given}
    combos = [('PS1,PS2', False), ('PS2,PS1 (swapped)', True)]
    print('\nMedian |recomputed AoP - ground-truth AoP| in degrees (n = images used)\n')
    for ds in ('IUGC2024', 'MF-Video'):
        pool = [s for s in samples if s.get('dataset') == ds and (s.get('biometry') or {}).get('AoP') is not None]
        print(f'{ds}: {len(pool)} images with a ground-truth AoP')
        for head in ('FH1', 'FH2'):
            for label, swap in combos:
                err = []
                for s in pool:
                    lm = s.get('landmarks') or {}
                    p1, p2, h = lm.get('PS1'), lm.get('PS2'), lm.get(head)
                    if p1 is None or p2 is None or h is None: continue
                    if swap: p1, p2 = p2, p1
                    a = aop(p1, p2, h)
                    try: gt = float(s['biometry']['AoP'])
                    except (TypeError, ValueError): continue
                    if a is not None and gt == gt: err.append(abs(a - gt))
                if err:
                    print(f'   order {label:18s} head={head}:  median error {np.median(err):6.2f} deg   (n={len(err)})')
        print()


if __name__ == '__main__':
    main()
