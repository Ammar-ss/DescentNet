#!/usr/bin/env python
"""Write the Kaggle notebooks of the controlled retraining and their guide docs/KAGGLE.md from one plan.

    python kaggle/make_notebooks.py

The plan holds 41 training runs: nine networks on the de-duplicated split (protocol benchmark) with seeds 42, 1 and 2,
and seven of them on the earlier split of the paper (protocol paper) with seeds 1 and 2. Seed 42 of the earlier split
comes from the main runs of the paper, trained by the same code with the same settings (after the BatchNorm fix), and
DescentNet has seeds 1 and 2 there as well. The hours only set the order and the grouping of the runs. The runner stops
each session in time whatever they are.

Notebook F1 holds the same-size control: U-Net and PHD-Net-style on the earlier split cut to as many training images per
release as the de-duplicated split has (protocol paper-small), seeds 1 and 2.

The zoom notebooks ZA, ZB, ZC and ZE train nothing. Each scores finished runs of DescentNet, A4 and A4 with scale
augmentation on the de-duplicated split at zooms of 0.6, 0.7, 0.8, 1.25, 1.35 and 1.5 (protocol zoom). This is the
out-of-range zoom test, since the scale augmentation draws zooms between 0.8 and 1.25.

Notebooks R1 and R2 train A4 and PHD-Net-style on the de-duplicated split with the width of every frame restored, R1 on the
central square of the frame and R2 on the whole frame on a black ground (protocols benchmark-crop and benchmark-pad).

Notebooks M1 and M2 train without MF-Video on the earlier split: M1 A4 and the nnU-Net-style network (protocol
paper-without-mfvideo) with three seeds, M2 the ablation D3 of DescentNet (protocol paper) with seeds 1 and 2.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..'))

NAMES = {'main': 'DescentNet', 'abl_A4': 'A4', 'abl_A4_scale': 'A4 + scale augmentation', 'seg_unet': 'U-Net',
         'seg_nnunet': 'nnU-Net-style', 'seg_transunet': 'TransUNet-style', 'seg_vmunet': 'VM-UNet-style',
         'lmk_phdnet': 'PHD-Net-style', 'lmk_hrnet_w32': 'HRNet-style', 'joint_dtnet': 'DTNet-style',
         'abl_D3': 'DescentNet without MF-Video (D3)'}
HOURS = {   # GPU hours per run on two T4s in float32, without scoring (about 0.2 h a run)
    # de-duplicated split: early stopping ended the first runs at epochs 44 to 81 (measured for DescentNet, A4,
    # A4 + scale, U-Net, PHD-Net and HRNet; estimated from their cost for nnU-Net, TransUNet and VM-UNet)
    ('benchmark', 'main'): 8.5, ('benchmark', 'abl_A4'): 3.5, ('benchmark', 'abl_A4_scale'): 5.0,
    ('benchmark', 'seg_unet'): 5.3, ('benchmark', 'seg_nnunet'): 2.7, ('benchmark', 'seg_transunet'): 5.7,
    ('benchmark', 'seg_vmunet'): 4.0, ('benchmark', 'lmk_phdnet'): 1.1, ('benchmark', 'lmk_hrnet_w32'): 1.3,
    # earlier split: its validation images have twins in training, so its runs went on to about 100 epochs
    ('paper', 'abl_A4'): 7.5, ('paper', 'seg_unet'): 13.6, ('paper', 'seg_nnunet'): 6.2,
    ('paper', 'seg_transunet'): 12.8, ('paper', 'seg_vmunet'): 8.8, ('paper', 'lmk_phdnet'): 1.25,
    ('paper', 'lmk_hrnet_w32'): 1.65,
    # same-size control: the earlier split with as many training images per release as the de-duplicated split
    ('paper-small', 'seg_unet'): 7.5, ('paper-small', 'lmk_phdnet'): 1.2,
    # frames in their true shape: 8.2 (R1) and 9.8 hours (R2) for six runs on two GPUs
    ('benchmark-crop', 'abl_A4'): 3.9, ('benchmark-crop', 'lmk_phdnet'): 1.3, ('benchmark-pad', 'abl_A4'): 4.6, ('benchmark-pad', 'lmk_phdnet'): 1.5,
    # without MF-Video
    ('paper-without-mfvideo', 'abl_A4'): 3.7, ('paper-without-mfvideo', 'seg_nnunet'): 1.6, ('paper', 'abl_D3'): 13.5,
}
BENCHMARK_RUNS = ['main', 'abl_A4', 'abl_A4_scale', 'seg_unet', 'seg_nnunet', 'seg_transunet', 'seg_vmunet',
                  'lmk_phdnet', 'lmk_hrnet_w32']
PAPER_RUNS = ['abl_A4', 'seg_unet', 'seg_nnunet', 'seg_transunet', 'seg_vmunet', 'lmk_phdnet', 'lmk_hrnet_w32']

B, P, S, SM, Z, BC, BP = 'benchmark', 'paper', 'paper-score', 'paper-small', 'zoom', 'benchmark-crop', 'benchmark-pad'
PM = 'paper-without-mfvideo'
# The long runs of the earlier split (U-Net, TransUNet) go first in the notebooks that need two sessions, so that they
# span both sessions. Every other notebook fits one session.
PLAN = {
    'A1': [[B, 'main', 42], [B, 'seg_unet', 1], [P, 'abl_A4', 1], [B, 'abl_A4', 2], [B, 'abl_A4', 42],
           [B, 'lmk_hrnet_w32', 1]],
    'A2': [[B, 'abl_A4_scale', 42], [B, 'lmk_phdnet', 42], [B, 'lmk_hrnet_w32', 42], [B, 'abl_A4', 1],
           [P, 'lmk_phdnet', 1], [P, 'lmk_hrnet_w32', 1]],
    'B1': [[P, 'seg_unet', 1], [B, 'seg_unet', 42], [B, 'abl_A4_scale', 1], [B, 'lmk_phdnet', 2],
           [B, 'lmk_hrnet_w32', 2]],
    'B2': [[P, 'seg_vmunet', 1], [B, 'main', 2]],
    'C1': [[P, 'seg_unet', 2], [B, 'seg_transunet', 2], [B, 'abl_A4_scale', 2], [P, 'lmk_phdnet', 2],
           [P, 'lmk_hrnet_w32', 2]],
    'C2': [[P, 'seg_vmunet', 2], [P, 'abl_A4', 2], [B, 'lmk_phdnet', 1]],
    'D1': [[P, 'seg_transunet', 1], [B, 'seg_unet', 2], [B, 'seg_vmunet', 1], [B, 'seg_nnunet', 2]],
    'D2': [[P, 'seg_nnunet', 1], [B, 'seg_transunet', 42], [B, 'seg_nnunet', 42]],
    'E1': [[P, 'seg_transunet', 2], [B, 'main', 1], [B, 'seg_vmunet', 2], [B, 'seg_vmunet', 42]],
    'E2': [[P, 'seg_nnunet', 2], [B, 'seg_transunet', 1], [B, 'seg_nnunet', 1],
           # the paper's own runs, scored the same way when their weights are attached (descentnet-weights); the
           # first four are in the released weights, the others only if they were packed with --all
           [S, 'main', 42], [S, 'abl_A4', 42], [S, 'lmk_phdnet', 42], [S, 'joint_dtnet', 42],
           [S, 'main', 1], [S, 'main', 2], [S, 'seg_unet', 42], [S, 'seg_nnunet', 42], [S, 'seg_transunet', 42],
           [S, 'seg_vmunet', 42], [S, 'lmk_hrnet_w32', 42]],
}
SESSIONS = {nb: (2 if nb in ('A1', 'B1', 'C1', 'D1', 'E1') else 1) for nb in PLAN}
# the same-size control: the two U-Net runs start together on the two GPUs, then the two PHD-Net runs
CONTROL = {'F1': [[SM, 'seg_unet', 1], [SM, 'seg_unet', 2], [SM, 'lmk_phdnet', 1], [SM, 'lmk_phdnet', 2]]}
SESSIONS['F1'] = 1
# training on frames in their true shape (Finding 3)
SHAPE = {'R1': [[BC, n, s] for n in ('abl_A4', 'lmk_phdnet') for s in (42, 1, 2)], 'R2': [[BP, n, s] for n in ('abl_A4', 'lmk_phdnet') for s in (42, 1, 2)]}
SESSIONS.update(R1=1, R2=1)
# training without the release that holds the duplicates (Finding 1)
WITHOUT = {'M1': [[PM, n, s] for n in ('abl_A4', 'seg_nnunet') for s in (42, 1, 2)], 'M2': [[P, 'abl_D3', 1], [P, 'abl_D3', 2]]}
SESSIONS.update(M1=1, M2=2)
# the out-of-range zoom test: each notebook scores runs that the notebooks in ZOOM_FROM trained, with the output of those
# notebooks attached (no training, about 0.2 to 0.8 h a run)
ZOOM = {'ZA': [[Z, 'main', 42], [Z, 'abl_A4', 42], [Z, 'abl_A4', 1], [Z, 'abl_A4', 2], [Z, 'abl_A4_scale', 42]],
        'ZB': [[Z, 'main', 2], [Z, 'abl_A4_scale', 1]],
        'ZC': [[Z, 'abl_A4_scale', 2]],
        'ZE': [[Z, 'main', 1]]}
ZOOM_FROM = {'ZA': ['A1', 'A2'], 'ZB': ['B1', 'B2'], 'ZC': ['C1'], 'ZE': ['E1']}
for _nb in ZOOM:
    SESSIONS[_nb] = 1


def expected_jobs():
    return sorted([(B, n, s) for n in BENCHMARK_RUNS for s in (42, 1, 2)] + [(P, n, s) for n in PAPER_RUNS for s in (1, 2)])


def check_plan():
    trained = sorted(tuple(j) for jobs in PLAN.values() for j in jobs if j[0] != S)
    if trained != expected_jobs():
        missing = set(expected_jobs()) - set(trained)
        extra = [j for j in trained if trained.count(j) > 1 or j not in expected_jobs()]
        raise SystemExit(f'plan does not cover the {len(expected_jobs())} runs once each: missing {sorted(missing)}, '
                         f'extra {extra}')
    return len(trained)


def hours(jobs):
    """rough GPU hours of a notebook: training plus about 0.2 h of scoring per run (0.15 h per paper run scored only)"""
    return sum(HOURS[(j[0], j[1])] + 0.2 for j in jobs if j[0] != S) + 0.15 * sum(j[0] == S for j in jobs)


CELL = '''# DescentNet controlled retraining: notebook {nb}
# Settings before "Save Version > Save & Run All (Commit)": Accelerator GPU T4 x2, Internet on.
# Inputs: descentnet-code and descentnet-data (the four releases){weights}, and on a re-run the output of the last
# session of this notebook.
import glob, json, os, subprocess, sys, zipfile

NOTEBOOK = '{nb}'
JOBS = [
{jobs}
]

hits = [p for d in range(1, 7) for p in glob.glob('/kaggle/input/' + '*/' * d + 'kaggle/run_jobs.py')]
if not hits:                                   # the code dataset was kept as a zip: unpack it
    zips = [p for d in range(1, 4) for p in glob.glob('/kaggle/input/' + '*/' * d + 'DescentNet*.zip')]
    if not zips:
        raise SystemExit('run_jobs.py not found: add the descentnet-code dataset as an input')
    zipfile.ZipFile(zips[0]).extractall('/tmp/code')
    hits = glob.glob('/tmp/code/**/kaggle/run_jobs.py', recursive=True)
runner = sorted(hits, key=len)[0]
print('runner:', runner, flush=True)
# the runner's output goes through this cell, so the Kaggle log shows each line once
p = subprocess.Popen([sys.executable, runner, '--notebook', NOTEBOOK, '--jobs', json.dumps(JOBS)],
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end='', flush=True)
p.wait()
'''


def check_zoom_plan():
    """each zoom job comes from a notebook of the plan that trained that run"""
    for nb, jobs in ZOOM.items():
        for _, name, seed in jobs:
            src = [n for n in ZOOM_FROM[nb] if [B, name, seed] in PLAN[n]]
            if len(src) != 1:
                raise SystemExit(f'zoom job {name} s{seed} of {nb}: trained in {src}, not in exactly one of {ZOOM_FROM[nb]}')
    want = sorted((n, s) for n in ('main', 'abl_A4', 'abl_A4_scale') for s in (42, 1, 2))
    have = sorted((j[1], j[2]) for jobs in ZOOM.values() for j in jobs)
    if have != want:
        raise SystemExit(f'the zoom notebooks do not cover the nine benchmark runs once each: {have}')
    return len(have)


def zoom_notebook(nb):
    jobs, src = ZOOM[nb], ZOOM_FROM[nb]
    lines = '\n'.join(f'    {json.dumps(j)},   # {NAMES[j[1]]}, benchmark run of notebook '
                      f'{[n for n in src if [B, j[1], j[2]] in PLAN[n]][0]}' for j in jobs)
    outs = ' and '.join(src)
    md = (f'# DescentNet out-of-range zoom test, notebook {nb}\n\nIt trains nothing: it '
          f'scores the finished benchmark runs of notebook{"s" if len(src) > 1 else ""} {outs} at zooms of 0.6 to 1.5. '
          'One session of about one to three hours.\n\n'
          '1. Settings: Accelerator **GPU T4 x2**, Internet **on**.\n'
          '2. Add Input: your datasets **descentnet-code** and **descentnet-data**, and the output of the last session of '
          f'notebook{"s" if len(src) > 1 else ""} **{outs}** (Add Input, Your Work, Notebooks).\n'
          '3. Save Version, Save & Run All (Commit). Then read STATUS.md in the output and download '
          f'results_{nb}.zip.\n')
    code = CELL.format(nb=nb, weights=f', the output of notebook{"s" if len(src) > 1 else ""} {outs}',
                       jobs=lines)
    code = code.replace('# DescentNet controlled retraining:', '# DescentNet out-of-range zoom test:')
    return md, code


WEIGHTS_MD = '''# DescentNet weights, notebook W

It takes the trained weights out of the outputs of the training notebooks (A1 to F1, R1, R2, M1 and M2) of this Kaggle account, checks that
each one belongs to a run of the paper, and uploads one file per run to the release of the GitHub repository. It
trains nothing. Run it once in every account that holds training notebooks.

1. Settings: Accelerator **None**, Internet **on**.
2. Add Input, Your Work, Notebooks: add **every training notebook** of this account (A1 to F1, R1, R2, M1 and M2, not the zoom notebooks).
3. Add-ons, Secrets: add a secret named **GITHUB_TOKEN** and tick it for this notebook. The token needs read and write
   access to the contents of the repository and nothing else. Without a token the files stay in the output for download.
4. Save Version, Save & Run All (Commit). The last lines of the log say which runs were uploaded.
'''

WEIGHTS_CELL = '''# DescentNet weights, notebook W: pack the weights of the attached training notebooks and upload them
import base64, os, subprocess, sys

REPO = 'Ammar-ss/DescentNet'
try:
    from kaggle_secrets import UserSecretsClient
    TOKEN = UserSecretsClient().get_secret('GITHUB_TOKEN').strip()
except Exception as e:
    TOKEN = ''
    print('no secret GITHUB_TOKEN, so nothing is uploaded and the files stay in the output:', type(e).__name__)


def run(cmd, env=None, must=True):
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end='', flush=True)
    if p.wait() and must:
        raise SystemExit('stopped: ' + ' '.join(cmd))
    return p.returncode


env = dict(os.environ)
if TOKEN:                                      # the repository may still be private; the token stays out of the log
    login = base64.b64encode(f'x-access-token:{TOKEN}'.encode()).decode()
    env.update(GIT_CONFIG_COUNT='1', GIT_CONFIG_KEY_0='http.https://github.com/.extraHeader',
               GIT_CONFIG_VALUE_0='Authorization: Basic ' + login)
if not os.path.isdir('/tmp/DescentNet'):
    run(['git', 'clone', '--quiet', '--depth', '1', f'https://github.com/{REPO}.git', '/tmp/DescentNet'], env)
run([sys.executable, '-m', 'pip', 'install', '-q', 'SimpleITK', 'thop', 'pyyaml', 'scikit-image', 'einops'], must=False)
script, out = '/tmp/DescentNet/scripts/weights.py', '/kaggle/working/weights'
packed = run([sys.executable, script, 'pack', '--from', '/kaggle/input', '--out', out], must=False)
if TOKEN and os.path.isdir(out) and os.listdir(out):
    run([sys.executable, script, 'upload', out, '--repo', REPO], dict(os.environ, GITHUB_TOKEN=TOKEN))
print('Some runs were not packed, see the lines above.' if packed else 'Every run that was found is packed.')
'''


def weights_notebook():
    return {
        'cells': [
            {'cell_type': 'markdown', 'metadata': {}, 'source': WEIGHTS_MD.splitlines(keepends=True)},
            {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': WEIGHTS_CELL.splitlines(keepends=True)},
        ],
        'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                     'language_info': {'name': 'python'},
                     'kaggle': {'accelerator': 'none', 'isGpuEnabled': False, 'isInternetEnabled': True}},
        'nbformat': 4, 'nbformat_minor': 5,
    }


def notebook(nb):
    if nb in ZOOM:
        md, code = zoom_notebook(nb)
        return {
            'cells': [
                {'cell_type': 'markdown', 'metadata': {}, 'source': md.splitlines(keepends=True)},
                {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
                 'source': code.splitlines(keepends=True)},
            ],
            'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                         'language_info': {'name': 'python'},
                         'kaggle': {'accelerator': 'nvidiaTeslaT4', 'isGpuEnabled': True, 'isInternetEnabled': True}},
            'nbformat': 4, 'nbformat_minor': 5,
        }
    jobs = {**PLAN, **CONTROL, **SHAPE, **WITHOUT}[nb]
    weights = ', descentnet-weights (optional)' if any(j[0] == S for j in jobs) else ''
    lines = '\n'.join(f'    {json.dumps(j)},   # {NAMES[j[1]]}'
                      + (" (no training: scores the paper's run)" if j[0] == S else '')
                      + (' (same-size control)' if j[0] == SM else '')
                      + ({BC: ' (cropped frames in the true shape)', BP: ' (padded frames in the true shape)', PM: ' (without MF-Video)'}.get(j[0], '')) for j in jobs)
    md = (f'# DescentNet retraining, notebook {nb}\n\n'
          f'{"Long runs: expect two sessions." if SESSIONS[nb] == 2 else "Short runs: expect one session."}\n\n'
          '1. Settings: Accelerator **GPU T4 x2**, Internet **on**.\n'
          '2. Add Input: your datasets **descentnet-code** and **descentnet-data**'
          + (', and **descentnet-weights** if you made it' if weights else '') +
          '. Add no other copy of the releases.\n'
          '3. On a re-run, also add the output of the last session of this notebook (Your Work, Notebooks).\n'
          '4. Save Version, Save & Run All (Commit). Then read STATUS.md in the output.\n')
    code = CELL.format(nb=nb, weights=weights, jobs=lines)
    return {
        'cells': [
            {'cell_type': 'markdown', 'metadata': {}, 'source': md.splitlines(keepends=True)},
            {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
             'source': code.splitlines(keepends=True)},
        ],
        'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                     'language_info': {'name': 'python'},
                     'kaggle': {'accelerator': 'nvidiaTeslaT4', 'isGpuEnabled': True, 'isInternetEnabled': True}},
        'nbformat': 4, 'nbformat_minor': 5,
    }


def guide():
    split = {P: 'earlier split', B: 'de-duplicated split', S: 'main run of the paper, scored only', SM: 'earlier split, same size',
             BC: 'cropped frames in the true shape', BP: 'padded frames in the true shape', PM: 'earlier split without MF-Video'}
    rows, zoom_rows = [], []
    for nb, jobs in list(PLAN.items()) + list(CONTROL.items()) + list(SHAPE.items()) + list(WITHOUT.items()):
        names = '<br>'.join(f'{NAMES[j[1]]}, {split[j[0]]}, seed {j[2]}' for j in jobs)
        inputs = 'code, data' + (', weights (optional)' if any(j[0] == S for j in jobs) else '')
        rows.append(f'| `{nb}.ipynb` | {names} | {inputs} | {SESSIONS[nb]} | {hours(jobs):.0f} |')
    for nb, jobs in ZOOM.items():
        names = '<br>'.join(f'{NAMES[j[1]]}, seed {j[2]}' for j in jobs)
        zoom_rows.append(f'| `{nb}.ipynb` | {names} | code, data, the output of {" and ".join(ZOOM_FROM[nb])} |')
    n_control = sum(len(j) for j in CONTROL.values())
    return f'''# Retraining on Kaggle

The notebooks in `kaggle/notebooks/` hold the controlled retraining behind Findings 1 and 3 of the paper. They train
{check_plan()} runs, nine networks on the de-duplicated split (seeds 42, 1 and 2) and seven of them on the earlier split (seeds 1
and 2), and {n_control} more runs for the same-size control. Seed 42 of the earlier split comes from the main runs of the paper,
trained by the same code and settings, and DescentNet has seeds 1 and 2 there as well. Every run is then scored on the
same test images by `scripts/protocol_eval.py`. The results are in `release/retraining/`, so nothing has to be trained
again to rebuild the tables.

In the code the de-duplicated split is called `benchmark` and the earlier split `paper`.

## Inputs

Make these datasets on Kaggle and keep them private. Any dataset names work.

- **descentnet-code** holds this repository as one zip whose name starts with `DescentNet`.
- **descentnet-data** holds one zip of the four release folders, `IUGC_Ultrasound_Dataset`, `JNU_IFM_dataset`, `MF_Video`
  and `PSFHS_10969427`. If PSFHS or MF-Video is missing from it, each session downloads that release from Zenodo and
  checks its md5.
- **descentnet-weights** is optional and used by E2 only. It holds the checkpoints of the main runs, as
  `descentnet_weights.zip` from the Releases page or from `python scripts/pack_weights.py --from /path/to/runs --all`. E2 then scores these runs in
  the same way as the new ones, which checks the stored numbers. It skips the runs whose weights are not attached.

Add no other copy of a release. With two copies attached, the runner takes whichever it finds first.

## Running a notebook

1. Create a notebook with File, Import Notebook, and pick the `.ipynb` from `kaggle/notebooks/`.
2. In Settings, set Accelerator to **GPU T4 x2** and turn Internet **on**.
3. With Add Input, add the datasets of the table.
4. Choose Save Version, **Save & Run All (Commit)**.
5. When it ends, open the output and read `STATUS.md`. If it says that jobs are left, open the notebook again, add the output
   of that session as an input (Add Input, Your Work, Notebooks) and run it again. Remove the output of an older session
   if one is still attached.
6. When `STATUS.md` says that all jobs are done, download `results_<notebook>.zip`.

The runner stops every job 11.2 hours after the session started, so Kaggle always saves the output, and the next session
continues each stopped run from its last finished epoch.

## The notebooks

| Notebook | Runs, in order | Inputs | Sessions | GPU hours (rough) |
|---|---|---|---|---|
{chr(10).join(rows)}

The hours are rough times on T4 GPUs in float32, with two GPUs per notebook. `release/review_checks/gpu_time.csv` lists the
measured minutes per epoch.

F1 is the same-size control. The de-duplicated split trains on fewer images than the earlier one (6,735 against 7,768), so
F1 trains U-Net and PHD-Net-style on the earlier split cut at random to at most the number of training images that the
de-duplicated split has from each release (PSFHS 958, MF-Video 2,270, IUGC labelled 345, JNU-IFM 3,162, no unlabelled IUGC
test images), with the validation and test images of the earlier split.

Put the `results_*.zip` files in one folder and build the tables on any computer. `compare_protocols.py` puts F1 in the
section "Same-size control".

```
python scripts/compare_protocols.py --results release/retraining --out protocol_comparison
```

## Training in the true shape

R1 and R2 train A4 and PHD-Net-style on the de-duplicated split with the width of every squeezed frame restored (Finding 3).
R1 keeps the central square of the frame at full height, so the anatomy has the scale of the official test images of IUGC
2025. R2 draws the whole frame on 203 of the 256 rows, on a black ground, and reduces the test images in the same way. The
runner sets `DN_SHAPE=crop` or `pad`, checks the shape of every image and the angles before it trains, and scores the runs with
`scripts/shape_eval.py`, which maps the points and masks back to the grid of all other runs. The paper's runs used the same
code, which their notebooks applied as a patch to an earlier commit of this repository. The results are in
`release/shape/true_shape/`.

```
python scripts/shape_table.py --eval release/shape/true_shape/*.zip --out shape_tables
```

## Training without MF-Video

M1 and M2 repeat Finding 1 without the release that holds the duplicates of 364 JNU-IFM test images. M1 trains A4 and the
nnU-Net-style network on the earlier split without the 2,869 training images of MF-Video, for which the runner sets
`DN_LEAVE_OUT=mfv`. M2 trains the ablation D3, DescentNet without MF-Video, with seeds 1 and 2, since seed 42 is a main run of
the paper. The validation and test images stay those of the earlier split. The paper's runs used the same code, which their
notebooks applied as a patch to an earlier commit of this repository. The results are in `release/without_mfvideo/`.

```
python analysis/without_mfvideo.py --results results_M1.zip results_M2.zip --out every_run.csv
```

## Out-of-range zoom test

A4 with scale augmentation was trained with zooms between 0.8 and 1.25, and the zoom test of `protocol_eval.py` uses 0.8
and 1.25, inside that range. The zoom notebooks score nine finished runs on the de-duplicated split again at 0.6, 0.7, 0.8,
1.25, 1.35 and 1.5. They train nothing, so each needs the output of the notebooks that trained its runs.

| Notebook | Runs | Inputs |
|---|---|---|
{chr(10).join(zoom_rows)}

The results are in `release/zoom_range/results/`.

```
python scripts/zoom_range.py --results release/zoom_range/results --reference release/retraining --out zoom_range
```

`--reference` is optional. With the zips of the training runs it checks that the unzoomed scores of each run are the same as
when it was first scored, which shows that the right checkpoint was taken.

## The weights of these runs

Each training notebook keeps the best weights of its runs in its output. `W.ipynb` takes them from the outputs that are
attached to it, checks each one against the stored `metrics.json` of the run, and uploads one file per run to the release v1.0
of the repository (`scripts/weights.py pack` and `upload`). `python3 scripts/weights.py get --groups splits,true_shape` brings
the released ones back into `retraining/`, where `scripts/train_paper.py --groups splits,true_shape` finds them and scores them
without training.

## If a session fails

- If `STATUS.md` says that data is missing, it names the release and what to add.
- If the data check failed, `logs/check_data.log` names the images that it could not find.
- If a job failed, `logs/<job>.log` holds its error.
- If Mamba could not be installed, DescentNet and VM-UNet-style wait and the other runs go on. Run the notebook again.
'''


def main():
    n = check_plan()
    check_zoom_plan()
    out = os.path.join(HERE, 'notebooks')
    os.makedirs(out, exist_ok=True)
    for nb in list(PLAN) + list(CONTROL) + list(SHAPE) + list(WITHOUT) + list(ZOOM):
        json.dump(notebook(nb), open(os.path.join(out, f'{nb}.ipynb'), 'w'), indent=1)
    json.dump(weights_notebook(), open(os.path.join(out, 'W.ipynb'), 'w'), indent=1)
    os.makedirs(os.path.join(ROOT, 'docs'), exist_ok=True)
    open(os.path.join(ROOT, 'docs', 'KAGGLE.md'), 'w').write(guide())
    print(f'{len(PLAN)} notebooks for {n} runs, {len(CONTROL)} control notebook, {len(SHAPE)} for the true shape, {len(WITHOUT)} without MF-Video, {len(ZOOM)} zoom notebooks and W written '
          f'to {out}; guide in docs/KAGGLE.md')


if __name__ == '__main__':
    main()
