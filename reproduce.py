#!/usr/bin/env python3
"""Reproduce the paper with one command.

    python3 reproduce.py                          every table and graph from the stored results: no images, no GPU, about 5 minutes
    python3 reproduce.py --all --gpus 0,1         everything from the raw data: download, train, evaluate, audit, tables, figures
    python3 reproduce.py --all --released-weights the same without training, for the four networks whose weights are released
    python3 reproduce.py --stages audit,collect,analyse,tables,figures      some stages only
    python3 reproduce.py --all --dry-run          print every command in order and stop

Stages, in this order:

  data       download the four releases, unpack them, cut the MF-Video frames, check every image against both splits
  train      the 182 training runs of configs/paper_runs.csv (scripts/train_paper.py). Needs an NVIDIA GPU and mamba-ssm
  evaluate   score all networks on the in-split test images and on the 501 held-out images
  audit      the checks of the images and of the trained networks, audit/step2.py to step10.py and the later ones (CPU, about a day)
  collect    gather the results of these stages in the layout of release/
  analyse    the statistics behind the tables, from the per-image results
  tables     every numeric table of the paper and the supplement, compared with the print
  figures    the graphs, and the figures with ultrasound images if the audit was run

Without --all only the last three run, on the results in release/. Each stage skips what is already done, so the same command
goes on after a stop. Everything lands in rebuilt/ (or --out):

  rebuilt/tables/COMPARISON.md    how many numbers round to the printed value, table by table
  rebuilt/tables/table_5.csv ...  the tables
  rebuilt/figures/                the figures
  rebuilt/release/                the results behind them, in the layout of release/

With the stored results every number must agree with the paper. Networks that you train yourself give slightly different scores,
since GPU training is not deterministic; rebuilt/tables/differences.csv shows by how much.
"""
import argparse
import filecmp
import glob
import importlib.util
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
STAGES = ('data', 'train', 'evaluate', 'audit', 'collect', 'analyse', 'tables', 'figures')
# files of release/ that the analysis writes; all others are inputs
DERIVED = ('single_run/', 'without_mfvideo/every_run.csv', 'review_checks/', 'patients_and_cutoff/', 'paper_tables/', 'second_measure/effect.csv',
           'second_measure/effect_per_model.csv', 'altered_copies/common_masks.csv', 'outline_reading/failures.csv',
           'zoom_range/zoom_', 'zoom_range/ZOOM_RANGE.md', 'zoom_range/reference.csv', 'tables_out/seg_clean_subsets.csv',
           'split/test_near_threshold.csv', 'split/test_same_patient.csv', 'split/test_set_aside.csv', 'shape/true_shape/shape_')
PY = sys.executable


class Runner:
    def __init__(self, a):
        self.a, self.failed = a, []
        self.out = os.path.abspath(a.out)
        self.data = os.path.abspath(os.path.expanduser(a.data))
        self.work = os.path.abspath(os.path.expanduser(a.work))
        self.rel, self.plot = os.path.join(self.out, 'release'), os.path.join(self.out, 'figures', 'plot_data')
        self.env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, 'src'), PYTHONUNBUFFERED='1', DESCENTNET_WORK=self.work,
                        DN_CACHE=os.path.join(ROOT, 'cache'), PSFHS_PATH=os.path.join(self.data, 'PSFHS_10969427'),
                        JNU_PATH=os.path.join(self.data, 'JNU_IFM_dataset'), MFVIDEO_PATH=os.path.join(self.data, 'MF_Video'),
                        IUGC_PATH=os.path.join(self.data, 'IUGC_Ultrasound_Dataset'))

    def run(self, *cmd, must=True, quiet=False, env=None):
        """one command from the repository folder; `must`: stop if it fails"""
        cmd = [str(c) for c in cmd]
        shown = ' '.join(f'"{c}"' if ' ' in c else c for c in ['python3' if c == PY else c for c in cmd])
        print(f'\n$ {shown}', flush=True)
        if self.a.dry_run:
            return True
        t = time.time()
        p = subprocess.run(cmd, cwd=ROOT, env=dict(self.env, **(env or {})), stdout=subprocess.PIPE if quiet else None,
                           stderr=subprocess.STDOUT if quiet else None, text=True)
        if p.returncode == 0:
            print(f'  done in {time.time() - t:.0f} s', flush=True)
            return True
        if quiet and p.stdout:
            print(p.stdout[-3000:])
        self.failed.append(shown)
        print(f'  FAILED (exit code {p.returncode})', flush=True)
        if must:
            raise SystemExit(f'stopped: {shown}')
        return False

    # ------------------------------------------------------------------------------------------------ from the raw data
    def data_stage(self):
        self.run(PY, 'scripts/get_data.py', '--out', self.data, *(['--iugc', self.a.iugc] if self.a.iugc else []))
        self.run(PY, 'kaggle/check_data.py', '--protocols', 'benchmark,paper')

    def train_stage(self):
        if self.a.released_weights:
            print('\ntrain: left out, the released weights are used')
            self.run(PY, 'scripts/weights.py', 'get')
            self.run(PY, 'scripts/weights.py', 'check')
            return
        self.run(PY, 'scripts/train_paper.py', '--gpus', self.a.gpus)

    def evaluate_stage(self):
        if self.a.released_weights:                               # the stored scores of all networks go with these weights
            for d in ('eval', 'eval_iugc_test'):
                dst = os.path.join(ROOT, 'runs', d)
                print(f'\ncopy release/runs/{d} to runs/{d}')
                if not self.a.dry_run and not os.path.isdir(dst):
                    shutil.copytree(os.path.join(ROOT, 'release', 'runs', d), dst)
            return
        self.run(PY, 'scripts/aggregate.py', '--save-root', 'runs')
        done = lambda d: os.path.isfile(os.path.join(ROOT, 'runs', d, 'per_image.csv'))
        for d, script in (('eval', 'scripts/evaluate.py'), ('eval_iugc_test', 'scripts/evaluate_iugc_test.py')):
            if done(d) and not self.a.dry_run:
                print(f'\nruns/{d}/ is there, {script} left out (delete the folder to score again)')
            else:
                self.run(PY, script)

    def link_data(self):
        """the audit reads <work>/data"""
        link = os.path.join(self.work, 'data')
        if self.a.dry_run or os.path.realpath(link) == os.path.realpath(self.data):
            return
        if not os.path.isdir(self.data):
            raise SystemExit(f'no folder {self.data}: run the stage data first, or name the folder of the four releases with --data')
        os.makedirs(self.work, exist_ok=True)
        if os.path.islink(link):
            os.remove(link)
        elif os.path.exists(link):
            raise SystemExit(f'{link} is not the folder given with --data ({self.data}): use --data {link} or another --work')
        try:
            os.symlink(self.data, link, target_is_directory=True)
        except OSError as e:                                      # Windows without the right to make links
            raise SystemExit(f'cannot link {link} to {self.data} ({e}). Move the data there and give --data {link}')

    def audit_stage(self):
        self.link_data()
        own, o = not self.a.released_weights, os.path.join(self.work, 'out')
        thumbs, split = os.path.join(o, 'step6', 'thumbs.npz'), 'release/split'
        self.run(PY, 'audit/step2.py')
        here = lambda *d: own or bool(glob.glob(os.path.join(ROOT, *d, '*_best.pth')))      # weights.py get --groups brings them
        self.run(PY, 'audit/step3.py', *([] if here('runs_stale_batchnorm', 'seed42', '*') else ['--skip', 'bn']))
        self.run(PY, 'audit/step4.py', *([] if here('runs_other_splits', 'seed*', 'main') else ['--skip', 'seeds']))
        self.run(PY, 'audit/step5.py', must=own)
        for k in (6, 7, 8, 9, 10):
            self.run(PY, f'audit/step{k}.py', must=k == 6)
        self.run(PY, 'audit/leak_check.py', '--data', self.data, '--cache', 'cache', '--thumbs', thumbs, '--out', os.path.join(o, 'leak_check'), must=False)
        if not self.a.dry_run:
            os.makedirs(os.path.join(o, 'left_out_release'), exist_ok=True)
        self.run(PY, 'audit/left_out_release.py', thumbs, f'{split}/paper_split.csv', os.path.join(o, 'left_out_release', 'overlap.csv'), must=False)
        self.run(PY, 'audit/altered_copies.py', thumbs, split, os.path.join(o, 'altered_copies'), self.data, must=False)
        self.run(PY, 'audit/second_measure.py', '--thumbs', thumbs, '--out', os.path.join(o, 'second_measure'), must=False)
        self.run(PY, 'audit/challenge_set.py', thumbs, split, os.path.join(o, 'challenge'), must=False)
        if not self.a.dry_run:
            os.makedirs(os.path.join(o, 'shape'), exist_ok=True)
        self.run(PY, 'audit/image_shape.py', '--out', os.path.join(o, 'shape', 'image_shape.csv'), must=False)
        self.run(PY, 'audit/label_angles.py', '--out', os.path.join(o, 'shape', 'labels_shape.csv'), '--splits', split, must=False)
        self.run(PY, 'audit/squeeze_test.py', '--runs', '.', '--out', os.path.join(o, 'shape'), must=False)
        reading = os.path.join(o, 'outline_reading')
        test = os.path.join(self.data, 'IUGC_Ultrasound_Dataset', 'Dataset', 'Testing')
        if self.run(PY, 'audit/tangent_from_mask.py', 'infer', '--split', os.path.join(o, 'step3', 'samples_split.csv'), '--data', self.work,
                    '--iugc-test', test, '--ckpt', 'runs/seed42', '--out', reading, must=False):
            self.run(PY, 'audit/tangent_from_mask.py', 'score', '--out', reading, must=False)
        self.run(PY, 'scripts/explain.py', '--n', '10', must=False)
        self.run(PY, 'analysis/cost.py', '.', 'audit/cpu_mamba', os.path.join(self.work, 'cost.csv'), must=False)

    def collect_stage(self):
        if self.a.released_weights:                               # what was not run again comes from release/
            self.stored_inputs()
        self.run(PY, 'scripts/collect_results.py', '--work', self.work, '--out', self.out, must=False)
        if not self.a.dry_run and not self.a.released_weights and not self.a.fill:
            print('\nParts that are missing above are missing in the tables too. --fill takes them from release/ instead.')
        if self.a.fill:
            self.stored_inputs(only_missing=True)
        self.run(PY, 'scripts/hd95_tables.py', '--runs', 'runs', '--out', os.path.join(self.rel, 'tables_out'), must=False) \
            if not self.a.released_weights else None

    # -------------------------------------------------------------------------------------------------- from the results
    def stored_inputs(self, only_missing=False):
        """copy the inputs of the analysis from release/, without anything that the analysis writes itself"""
        print(f'\ncopy the stored results to {os.path.relpath(self.rel)}')
        if self.a.dry_run:
            return
        src = os.path.join(ROOT, 'release')
        for d, _, files in os.walk(src):
            for f in files:
                name = os.path.relpath(os.path.join(d, f), src).replace(os.sep, '/')
                dst = os.path.join(self.rel, name)
                if name.startswith(DERIVED) or (only_missing and os.path.exists(dst)):
                    continue
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copyfile(os.path.join(d, f), dst)
        for name in ('scripts/compare_protocols.py', 'figures/plot_data/cost.csv'):
            dst = os.path.join(self.out, name)
            if not (only_missing and os.path.exists(dst)):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copyfile(os.path.join(ROOT, name), dst)

    def analyse_stage(self):
        r, zips, o, extra = self.rel, os.path.join(self.rel, 'retraining'), self.out, os.path.join(self.out, 'extra')
        one = lambda *c: self.run(PY, '-I', '-W', 'ignore', *c, must=False, quiet=True)
        if not self.a.dry_run:
            for d in (extra, os.path.join(r, 'review_checks')):
                os.makedirs(d, exist_ok=True)
        one('scripts/zoom_range.py', '--results', f'{r}/zoom_range/results', '--reference', zips, '--release', r, '--out', f'{r}/zoom_range')
        self.run(PY, 'scripts/zoom_change.py', '--results', f'{r}/zoom_range/results', '--release', r, '--out', f'{r}/zoom_range', must=False, quiet=True)
        one('analysis/split_lists.py', f'{r}/split', f'{r}/split')
        one('analysis/clean_subset.py', f'{r}/runs/eval/per_image.csv', f'{r}/overlap/twins_exact.csv', f'{extra}/clean_subset')
        if os.path.isfile(f'{extra}/clean_subset/seg_clean_subsets.csv'):
            shutil.copyfile(f'{extra}/clean_subset/seg_clean_subsets.csv', f'{r}/tables_out/seg_clean_subsets.csv')
        one('analysis/final_test_part.py', '--release', r, '--out', f'{r}/single_run')
        one('figures/make_plot_data.py', o, self.plot)
        one('analysis/single_run.py', o, zips, f'{r}/single_run')
        one('analysis/three_run_means.py', o, zips, f'{r}/single_run')
        one('analysis/without_mfvideo.py', '--release', r, '--out', f'{r}/without_mfvideo/every_run.csv')
        shaped = glob.glob(f'{r}/shape/true_shape/*.zip')
        if shaped or self.a.dry_run:
            self.run(PY, '-W', 'ignore', 'scripts/shape_table.py', '--eval', *(shaped or [f'{r}/shape/true_shape/*.zip']), '--release', r, '--out', f'{r}/shape/true_shape', must=False, quiet=True)
        one('analysis/review_checks.py', o, zips, f'{r}/review_checks')
        one('analysis/evidence_checks.py', o, zips, f'{r}/review_checks')
        one('analysis/patients_and_cutoff.py', o, zips, f'{r}/patients_and_cutoff')
        one('analysis/second_measure_effect.py', o, f'{r}/second_measure', f'{r}/second_measure')
        one('analysis/agreement_deduplicated.py', zips, f'{r}/outline_reading/per_image.csv', f'{r}/review_checks/agreement_deduplicated.csv')
        one('analysis/gpu_time.py', zips, f'{r}/review_checks/gpu_time.csv')
        one('analysis/altered_copies_common.py', o, zips, f'{r}/altered_copies/common_masks.csv')
        one('analysis/outline_failures.py', f'{r}/outline_reading', f'{r}/outline_reading/failures.csv')
        one('analysis/extra_analyses.py', self.plot, f'{extra}/extra_analyses')
        one('analysis/step10_stats.py', f'{r}/audit_out/step10', extra)
        one('analysis/per_dataset.py', r, f'{r}/tables_out/hd95_by_dataset.csv', f'{extra}/per_dataset')
        one('scripts/compare_protocols.py', '--results', zips, '--release', r, '--strict', f'{r}/split/test_closest_train.csv',
            '--out', f'{extra}/protocol_comparison')

    def tables_stage(self):
        self.run(PY, '-I', '-W', 'ignore', 'analysis/paper_tables.py', self.out, os.path.join(self.rel, 'retraining'),
                 os.path.join(self.out, 'tables'), must=False)

    def figures_stage(self):
        f, o = os.path.join(self.out, 'figures', 'out'), os.path.join(self.work, 'out')
        self.run(PY, 'figures/make_graphs.py', self.plot, os.path.join(self.rel, 'single_run'), f, must=False, quiet=True)
        if not (self.a.all or self.a.dry_run or os.path.isdir(os.path.join(o, 'step7'))):
            print('\nThe figures with ultrasound images need the images and the stage audit. See figures/README.md.')
            return
        s7, s8 = os.path.join(o, 'step7'), os.path.join(o, 'step8')
        self.run(PY, 'figures/make_aop_figure.py', os.path.join(s7, 'fig_qual_landmarks.pdf'), f, must=False)
        tw = os.path.join(o, 'twin_panels')
        if not self.a.dry_run:
            os.makedirs(tw, exist_ok=True)
        if self.run('pdfimages', '-png', os.path.join(s7, 'fig_qual_twins.pdf'), os.path.join(tw, 'tw'), must=False) if shutil.which('pdfimages') or self.a.dry_run else False:
            self.run(PY, '-I', 'figures/redraw_twins.py', tw, os.path.join(f, 'fig_qual_twins'), must=False)
        self.run(PY, 'figures/make_outline_figure.py', os.path.join(self.rel, 'outline_reading'),
                 os.path.join(self.data, 'IUGC_Ultrasound_Dataset', 'Dataset', 'Testing'), f, must=False)
        self.run(PY, '-I', 'figures/make_supp_panels.py', os.path.join(o, 'step10'), os.path.join(o, 'step2', 'overlap9', 'examples.png'), f, must=False)
        if not self.a.dry_run:
            for p in sum((glob.glob(os.path.join(d, 'fig_*.pdf')) for d in (s7, s8)), []):
                if os.path.basename(p) != 'fig_qual_twins.pdf' or not os.path.exists(os.path.join(f, 'fig_qual_twins.pdf')):
                    shutil.copy2(p, f)

    # ------------------------------------------------------------------------------------------------------------ report
    def same_as_stored(self):
        """compare what the analysis wrote with release/ (only when it ran on the stored results)"""
        sys.path.insert(0, os.path.join(ROOT, 'tests'))
        from test_release_rebuild import same
        good, bad = 0, []
        for base, stored in ((self.rel, 'release'), (self.plot, 'figures/plot_data')):
            for p in glob.glob(os.path.join(base, '**', '*.csv'), recursive=True):
                name = os.path.relpath(p, base).replace(os.sep, '/')
                q = os.path.join(ROOT, stored, name)
                if stored == 'release' and not name.startswith(DERIVED):
                    continue
                if not os.path.isfile(q):
                    continue
                try:
                    if not filecmp.cmp(p, q, shallow=False):
                        same(p, q)
                    good += 1
                except AssertionError as e:
                    bad.append(str(e))
        print(f'\n{good} files of the analysis are the same as in the repository, {len(bad)} differ' + ''.join(f'\n  {b}' for b in bad))
        return not bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--all', action='store_true', help='all stages, from the raw data')
    ap.add_argument('--stages', help='comma-separated stages')
    ap.add_argument('--gpus', default='0', help='GPU numbers for training, comma-separated')
    ap.add_argument('--released-weights', action='store_true', help='use the weights of the Releases page instead of training')
    ap.add_argument('--data', default=os.path.join(ROOT, '..', 'data'), help='folder of the four releases')
    ap.add_argument('--work', default=os.environ.get('DESCENTNET_WORK') or os.path.join(ROOT, '..', 'descentnet_work'), help='work folder of the audit')
    ap.add_argument('--iugc', help='the IUGC 2025 zip, if you downloaded it by hand')
    ap.add_argument('--fill', action='store_true', help='take results that are missing after collect from release/')
    ap.add_argument('--out', default=os.path.join(ROOT, 'rebuilt'))
    ap.add_argument('--dry-run', action='store_true', help='print the commands and stop')
    a = ap.parse_args(argv)
    stages = a.stages.split(',') if a.stages else list(STAGES) if a.all else ['analyse', 'tables', 'figures']
    bad = [s for s in stages if s not in STAGES]
    if bad:
        ap.error(f'unknown stage {", ".join(bad)}; the stages are {", ".join(STAGES)}')
    need = {'numpy', 'pandas', 'scipy', 'matplotlib', 'PIL'} | ({'torch', 'cv2', 'skimage', 'sklearn', 'SimpleITK', 'yaml'} if set(stages) & set(STAGES[:4]) else set())
    lost = sorted(m for m in need if importlib.util.find_spec(m) is None)
    if lost and not a.dry_run:
        raise SystemExit(f'Python packages missing: {", ".join(lost)}. Run: pip install -r requirements.txt (and pip install torch)')
    r, t = Runner(a), time.time()
    stored = not a.all and 'collect' not in stages and not os.path.isdir(os.path.join(r.rel, 'runs'))
    marker = os.path.join(r.out, 'FROM_STORED_RESULTS')
    for s in STAGES:
        if s not in stages:
            continue
        print(f'\n{"=" * 20} {s} {"=" * 20}', flush=True)
        if s == 'collect' and not a.dry_run and os.path.exists(marker):
            os.remove(marker)
        if s == 'analyse' and (stored or os.path.exists(marker)):
            r.stored_inputs()
            if not a.dry_run:
                open(marker, 'w').write('This folder was computed from the results in release/, not from new runs.\n')
        getattr(r, s + '_stage')()
    good = True
    if not a.dry_run and 'analyse' in stages and os.path.exists(marker):
        good = r.same_as_stored()
    print(f'\n{(time.time() - t) / 60:.1f} minutes' + (f'; {len(r.failed)} commands failed:\n  ' + '\n  '.join(r.failed) if r.failed else '; every command finished'))
    if not a.dry_run and 'tables' in stages:
        print(f'tables: {os.path.relpath(os.path.join(r.out, "tables", "COMPARISON.md"))}')
    return 1 if r.failed or not good else 0


if __name__ == '__main__':
    sys.exit(main())
