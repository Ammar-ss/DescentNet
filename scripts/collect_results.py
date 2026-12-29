#!/usr/bin/env python3
"""Bring your own training and audit outputs into the layout of release/, so that the analysis runs on them.

    python3 scripts/collect_results.py --work ../descentnet_work --out rebuilt

  --work   the work folder of the audit (DESCENTNET_WORK), which holds out/step2 to out/step10 and the later checks
  --out    the folder to fill; it gets release/, scripts/compare_protocols.py and, if there is one, figures/plot_data/cost.csv

Training outputs are read from this repository (runs/, runs_original_landmark_order/, runs_second_softmax/,
runs_other_splits/, runs_stale_batchnorm/, retraining/ and zoom_range/, as scripts/train_paper.py writes them).
Whatever is missing is listed at the end. The analysis of the parts that are there still runs.

Two files are not results and are copied from release/ as they are: the video-to-patient table of the JNU-IFM corrigendum
and the note on the landmark order.
"""
import argparse
import glob
import os
import re
import shutil
import sys
import zipfile

import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
SUBSETS = ['JNU-IFM', 'PSFHS', 'MFV-train', 'MFV-val', 'MFV-test', 'IUGC25-train-labelled', 'IUGC25-train-unlabelled', 'IUGC25-val',
           'IUGC25-test']
# file of an audit step -> file of release/
AUDIT = {
    'step2/overlap9/OVERLAP_REPORT.md': 'overlap/OVERLAP_REPORT.md', 'step2/overlap9/within_matches.csv': 'overlap/within_matches.csv',
    'step2/overlap9/time_matches.csv': 'overlap/time_matches.csv',
    'step3/aop_per_image.csv': 'audit_out/step3/aop_per_image.csv', 'step3/mask_values.csv': 'audit_out/step3/mask_values.csv',
    'step3/bn_same_weights_per_image.csv': 'audit_out/step3/bn_same_weights_per_image.csv',
    'step4/twins_exact.csv': 'overlap/twins_exact.csv', 'step4/blind_per_image.csv': 'audit_out/step4/blind_per_image.csv',
    'step4/coverage_per_image.csv': 'audit_out/step4/coverage_per_image.csv',
    'step4/seeds_aop_per_image.csv': 'audit_out/step4/seeds_aop_per_image.csv',
    'step5/aop_summary.csv': 'audit_out/step5/aop_summary.csv', 'step5/iugc_test_sizes.csv': 'audit_out/step5/iugc_test_sizes.csv',
    'step5/probes_per_image.csv': 'audit_out/step5/probes_per_image.csv',
    'step6/benchmark_split.csv': 'split/benchmark_split.csv', 'step6/BENCHMARK_SPLIT.md': 'split/BENCHMARK_SPLIT.md',
    'step6/unlabelled_pool_near_copies_of_test.csv': 'split/unlabelled_pool_near_copies_of_test.csv',
    'step9/cam_rho_per_image.csv': 'audit_out/step9/cam_rho_per_image.csv', 'step9/cam_rho_summary.csv': 'audit_out/step9/cam_rho_summary.csv',
    'step10/A_decoders_per_image.csv': 'audit_out/step10/A_decoders_per_image.csv',
    'step10/A_heatmap_stats.csv': 'audit_out/step10/A_heatmap_stats.csv',
    'step10/B_robustness_per_image.csv': 'audit_out/step10/B_robustness_per_image.csv',
    'step10/C_mask_thresholds_per_image.csv': 'audit_out/step10/C_mask_thresholds_per_image.csv',
    'step10/D_gallery_values.csv': 'audit_out/step10/D_gallery_values.csv', 'step10/E_cpu_timing.csv': 'audit_out/step10/E_cpu_timing.csv',
    'leak_check/test_neighbours.csv': 'split/test_closest_train.csv', 'leak_check/known_pairs.csv': 'audit_out/leak_check/known_pairs.csv',
    'leak_check/thresholds.csv': 'audit_out/leak_check/thresholds.csv', 'leak_check/LEAK_CHECK.md': 'audit_out/leak_check/LEAK_CHECK.md',
    'left_out_release/overlap.csv': 'left_out_release/overlap.csv',
    'shape/image_shape.csv': 'shape/image_shape.csv', 'shape/labels_shape.csv': 'shape/labels_shape.csv',
    'shape/squeeze_points.csv.gz': 'shape/squeeze_points.csv.gz', 'shape/squeeze_runs.csv': 'shape/squeeze_runs.csv',
    'shape/first_runs_points.csv.gz': 'shape/first_runs_points.csv.gz', 'challenge/test_images.csv': 'challenge/test_images.csv',
    'challenge/test_images_with_duplicate.csv': 'challenge/test_images_with_duplicate.csv', 'challenge/splits.csv': 'challenge/splits.csv'}
FOLDERS = {'step5/aop': 'audit_out/step5/aop', 'altered_copies': 'altered_copies', 'second_measure': 'second_measure',
           'outline_reading': 'outline_reading'}
FIXED = ('split/jnu_ifm_patients.csv', 'LANDMARK_CONVENTION.md')
RUN_FOLDERS = {'runs_original_landmark_order': 'runs_original_landmark_order', 'runs_other_splits': 'runs_other_splits'}
EXPLAIN = ('sanity', 'faithfulness', 'pointing', 'domain_label', 'cdfr', 'dras')


class Collector:
    def __init__(self, work, out):
        self.work, self.rel, self.out, self.missing, self.n = os.path.join(work, 'out'), os.path.join(out, 'release'), out, [], 0

    def path(self, name):
        p = os.path.join(self.rel, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        self.n += 1
        return p

    def copy(self, src, name):
        if os.path.isfile(src):
            dst = self.path(name)
            if src.endswith(('.csv', '.md', '.log')):                # paths as in release/: data/... and cache/..., without your folders
                with open(src, encoding='utf-8', newline='') as fh:
                    text = fh.read()
                for d in (ROOT, os.path.dirname(self.work)):
                    text = text.replace(d + os.sep, '')
                with open(dst, 'w', encoding='utf-8', newline='') as fh:
                    fh.write(text)
            else:
                shutil.copyfile(src, dst)
            return True
        self.missing.append(name)
        return False

    def audit(self):
        for src, name in AUDIT.items():
            self.copy(os.path.join(self.work, src), name)
        for src, name in FOLDERS.items():
            files = [f for f in glob.glob(os.path.join(self.work, src, '*')) if os.path.isfile(f) and f.endswith(('.csv', '.npz', '.md'))]
            for f in files:
                self.copy(f, f'{name}/{os.path.basename(f)}')
            if not files:
                self.missing.append(name + '/')
        for f in glob.glob(os.path.join(self.work, 'step[0-9]*', '*.md')):
            if os.path.basename(f) != 'BENCHMARK_SPLIT.md':
                self.copy(f, f'audit_out/{os.path.basename(os.path.dirname(f))}/{os.path.basename(f)}')
        m = os.path.join(self.work, 'step2', 'overlap9', 'image_matches.csv')
        if os.path.isfile(m):
            pd.read_csv(m, dtype=str).to_csv(self.path('overlap/image_matches.csv.gz'), index=False, compression={'method': 'gzip', 'mtime': 0})
        else:
            self.missing.append('overlap/image_matches.csv.gz')
        s = os.path.join(self.work, 'step2', 'overlap9', 'duplicate_share_percent.csv')
        if os.path.isfile(s):
            d = pd.read_csv(s, index_col=0)
            lost = [x for x in SUBSETS if x not in d.index]
            if lost:
                self.missing.append(f'overlap of {", ".join(lost)} (audit/step2.py)')
            d.reindex(index=SUBSETS, columns=SUBSETS).to_csv(self.path('overlap/duplicate_share_percent.csv'), index_label='')
        else:
            self.missing.append('overlap/duplicate_share_percent.csv')
        s = os.path.join(self.work, 'step3', 'samples_split.csv')
        if os.path.isfile(s):                                # the earlier split, as the loader built it
            d = pd.read_csv(s, dtype=str, keep_default_na=False)
            d = d[d.split.isin(['train', 'val', 'test'])]
            for c in ('image', 'mask'):
                for x in (ROOT, os.path.dirname(self.work)):
                    d[c] = d[c].str.replace(x + os.sep, '', regex=False)
            d[['split', 'id', 'dataset', 'group', 'image', 'mask', 'has_seg', 'has_lmk', 'pixel_size_used']].to_csv(self.path('split/paper_split.csv'), index=False)
        else:
            self.missing.append('split/paper_split.csv')

    def runs(self):
        base = os.path.join(ROOT, 'runs')
        for d in ('eval', 'eval_iugc_test', 'aggregate'):
            for f in sorted(glob.glob(os.path.join(base, d, '*'))):
                if os.path.isfile(f) and f.endswith(('.csv', '.md', '.json')):
                    self.copy(f, f'runs/{d}/{os.path.basename(f)}')
        p = os.path.join(self.rel, 'runs', 'eval', 'per_image.csv')
        if os.path.isfile(p):
            d = pd.read_csv(p)
            if 'hd95_all_px' in d:                           # release/runs/eval keeps the HD95 from all mask pixels (Finding 4)
                d['hd95_px'], d['hd95_mm'] = d.hd95_all_px, d.hd95_all_px * d.pixel_size
                d.drop(columns='hd95_all_px').to_csv(p, index=False)
        else:
            self.missing.append('runs/eval/per_image.csv (scripts/evaluate.py)')
        if not os.path.isfile(os.path.join(self.rel, 'runs', 'eval_iugc_test', 'per_image.csv')):
            self.missing.append('runs/eval_iugc_test/per_image.csv (scripts/evaluate_iugc_test.py)')
        self.metrics('runs', 'runs')
        for f in sorted(glob.glob(os.path.join(base, 'logs', '*.log'))):
            self.copy(f, f'runs/logs/{os.path.basename(f)}')
        for src, dst in RUN_FOLDERS.items():
            self.metrics(src, dst)
        self.metrics('runs_stale_batchnorm/seed42', 'runs_stale_batchnorm', '*')
        self.metrics('runs_second_softmax/seed42', 'runs_original_landmark_order/broken_baselines', '*')
        for k in EXPLAIN:
            self.copy(os.path.join(base, 'xai', 'main', k + '.csv'), f'explain/{k}.csv')
        shaped = lambda f: re.search(r'[\\/]benchmark(crop|pad)__', f) is not None
        cut = lambda f: re.search(r'[\\/](paperwithoutmfvideo__|paper__abl_D3__)', f) is not None      # the runs without MF-Video
        for src, dst, keep in (('retraining', 'retraining/results_own.zip', lambda f: not shaped(f) and not cut(f)),
                               ('retraining', 'shape/true_shape/results_own.zip', shaped), ('retraining', 'without_mfvideo/results_own.zip', cut),
                               ('zoom_range', 'zoom_range/results/results_own.zip', lambda f: True)):
            files = [f for s in ('eval', 'logs') for f in sorted(glob.glob(os.path.join(ROOT, src, s, '**', '*'), recursive=True))
                     if os.path.isfile(f) and not f.endswith('.npz') and keep(f)]
            if not files:
                self.missing.append(dst)
                continue
            with zipfile.ZipFile(self.path(dst), 'w', zipfile.ZIP_DEFLATED) as z:
                for f in files:
                    z.write(f, os.path.relpath(f, os.path.join(ROOT, src)))

    def metrics(self, src, dst, pattern='seed*/*'):
        files = sorted(glob.glob(os.path.join(ROOT, src, pattern, 'metrics.json')))
        for f in files:
            self.copy(f, f'{dst}/{os.path.relpath(f, os.path.join(ROOT, src))}')
        if not files:
            self.missing.append(dst + '/')

    def fixed(self):
        for name in FIXED:
            self.copy(os.path.join(ROOT, 'release', name), name)
        os.makedirs(os.path.join(self.out, 'scripts'), exist_ok=True)
        shutil.copyfile(os.path.join(ROOT, 'scripts', 'compare_protocols.py'), os.path.join(self.out, 'scripts', 'compare_protocols.py'))
        cost = os.path.join(self.work, 'cost.csv')
        plot = os.path.join(self.out, 'figures', 'plot_data')
        os.makedirs(plot, exist_ok=True)
        if os.path.isfile(cost):
            shutil.copyfile(cost, os.path.join(plot, 'cost.csv'))
        else:
            self.missing.append('figures/plot_data/cost.csv (analysis/cost.py)')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', default=os.environ.get('DESCENTNET_WORK', os.path.expanduser('~/descentnet_work')))
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    c = Collector(os.path.abspath(a.work), os.path.abspath(a.out))
    c.audit()
    c.runs()
    c.fixed()
    print(f'{c.n} files written to {c.rel}')
    if c.missing:
        print(f'{len(c.missing)} not found:\n  ' + '\n  '.join(c.missing))
    return c.missing


if __name__ == '__main__':
    sys.exit(1 if main() else 0)
