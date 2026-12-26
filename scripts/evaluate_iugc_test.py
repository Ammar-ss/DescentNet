#!/usr/bin/env python
"""Evaluate every finished model on the official IUGC 2025 *Testing* set (501 images). No model used the labels of these
images in training. 388 of the images themselves entered the training part of the earlier split as unlabelled images, an
error that the paper measures in Section VI-D. No re-training needed.

    python scripts/evaluate_iugc_test.py        # -> runs/eval_iugc_test/ (report.md + CSVs)

Your normal results in runs/eval/ are left untouched.
"""
import os, sys, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def iugc_testing_samples():
    from descentnet import config as C
    from descentnet import data as D
    orig = D.IUGC2024Dataset._load_dir

    def load_dir_with_labels(self, img_dir, ann, tag):
        if tag == 'Testing' and not ann:                 # the loader passes no labels for Testing
            csv_path = self._find_csv(img_dir)
            ann = self._parse_csv(csv_path) if csv_path else {}
        return orig(self, img_dir, ann, tag)

    D.IUGC2024Dataset._load_dir = load_dir_with_labels
    try:
        samples = D.IUGC2024Dataset(C.PATHS['IUGC']).load()
    finally:
        D.IUGC2024Dataset._load_dir = orig
    norm = lambda s: '/' + str(s.get('image_path', '')).replace('\\', '/').lower() + '/'
    te = [s for s in samples if '/testing/' in norm(s)]
    te = [s for s in te if s['task'].get('has_landmarks')]
    for s in te:
        s['domain'] = C.DOMAIN_MAP.get('IUGC2024', s.get('domain', 0))
    print(f'\nIUGC Testing images with landmarks: {len(te)}')
    if not te:
        raise SystemExit('No labelled Testing images found: check the IUGC path in configs/config.yaml.')
    return te


def main():
    from descentnet import config as C
    import evaluate
    te = iugc_testing_samples()
    root = C.SAVE_ROOT
    ev, keep, out = os.path.join(root, 'eval'), os.path.join(root, '_eval_main_backup'), os.path.join(root, 'eval_iugc_test')
    if os.path.exists(keep): raise SystemExit(f'{keep} exists from an interrupted run: rename it back to {ev} first.')
    if os.path.exists(ev): os.rename(ev, keep)
    try:
        evaluate.main([], setup_fn=lambda seed=42, smoke=False, **kw: dict(all_samples=te, tr=[], va=[], te=te, seed=seed, smoke=False))
        if os.path.exists(out): shutil.rmtree(out)
        if os.path.exists(ev): os.rename(ev, out)
    finally:
        if os.path.exists(ev): shutil.rmtree(ev)
        if os.path.exists(keep): os.rename(keep, ev)
    print(f'\nIUGC Testing results: {out}/report.md   (your normal results are still in {ev}/)')


if __name__ == '__main__':
    main()
