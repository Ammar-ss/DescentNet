#!/usr/bin/env python
"""Run a list of training jobs on the GPUs of one Kaggle session, stop by itself before Kaggle's 12-hour limit, and
continue in the next session.

The notebooks in kaggle/notebooks/ call it, one notebook per row of docs/KAGGLE.md:

    python kaggle/run_jobs.py --notebook A1 --jobs '[["benchmark", "main", 42], ["benchmark", "abl_A4", 42]]'

A job is [protocol, run name, seed]. Protocol "benchmark" trains on the de-duplicated split, "paper" on the
earlier split, that of the main runs of the paper, "paper-small" on the paper's split cut to as many training images per release
as the benchmark split has (the same-size control, DN_TRAIN_MATCH=benchmark), "paper-without-mfvideo" on the paper's split
without the MF-Video images in training and validation (DN_LEAVE_OUT, Finding 1), and "paper-score" trains nothing: it
scores a finished run of the paper found among the inputs (the released weights). "zoom" trains nothing either: it
takes a finished benchmark run from the attached output of the notebook that trained it (runs_benchmark/seed<s>/<name>
with DONE) and scores it at the zoom levels of ZOOM_LEVELS, inside and outside the 0.8 to 1.25 range of the scale
augmentation (the out-of-range zoom test). "benchmark-crop" and "benchmark-pad" train on the de-duplicated split with every
frame in its true shape (DN_SHAPE=crop or pad, Finding 3) and are scored with scripts/shape_eval.py. Each GPU takes the next unfinished
job from the list, so the order of the list is the order of priority. After a run has trained, the same GPU scores it with scripts/protocol_eval.py.

What it does, in order:
  1. copies the repository to /tmp/DescentNet and installs PyTorch 2.5.1 with mamba-ssm 2.2.4 from prebuilt wheels
     (the newest PyTorch with such wheels for Python 3.13, which Kaggle now runs); if mamba-ssm cannot be installed,
     the jobs that need it (DescentNet, VM-UNet) wait for the next session and the others run
  2. finds the four releases among the inputs (descentnet-data), downloads PSFHS or MF-Video from Zenodo only if no
     copy is attached (md5 checked), and checks that every image of the split files loads
  3. copies in the runs and scores of the earlier sessions of this notebook, when their output is attached as an input
  4. runs the jobs: a finished job is skipped, a stopped one continues from its last finished epoch
  5. stops every job --hours (default 11.2) after the start, so that Kaggle still saves the output
  6. writes STATUS.md, status.json and results_<notebook>.zip (scores and logs, no weights) to /kaggle/working

If STATUS.md says that jobs are left, run the same notebook again with the output of its last session as an input.
"""
import argparse
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import hashlib
import random
import time
import urllib.request
import zipfile

T0 = time.time()
POLL = float(os.environ.get('DN_POLL_S', 20))       # seconds between checks of a running job
LOCK = threading.Lock()
STATE = {}          # job id -> dict(id, state, note, gpu)
ORDER = []          # job ids in priority order
NEEDS_MAMBA = {'main', 'abl_D3', 'seg_vmunet', 'seg_hvmunet', 'seg_mcssm'}
ZOOM_LEVELS = '0.6,0.7,0.8,1.25,1.35,1.5'     # protocol zoom: inside and outside the training range 0.8 to 1.25
CANON = {'PSFHS': 'PSFHS_10969427', 'JNU': 'JNU_IFM_dataset', 'IUGC': 'IUGC_Ultrasound_Dataset', 'MFVIDEO': 'MF_Video'}
# the two releases fetched from Zenodo when no copy is attached: record, file, md5 shown on the record page
ZENODO = {'PSFHS': ('10969427', 'PSFHS.zip', '86fe4e0556179c7b7d23e78ff0126e0e'),
          'MFVIDEO': ('17655183', 'DatasetV3.zip', '548cd5d52e3459521522a526d0d25b1b')}
HOW_TO_ADD = {'JNU': 'add descentnet-data, the zip of your four release folders (JNU_IFM_dataset inside)',
              'IUGC': 'add descentnet-data, the zip of your four release folders (IUGC_Ultrasound_Dataset inside)',
              'PSFHS': 'not attached and the Zenodo download failed; add descentnet-data or re-run',
              'MFVIDEO': 'not attached and the Zenodo download failed; add descentnet-data or re-run'}


def log(msg):
    with LOCK:
        print(f'[{(time.time() - T0) / 3600:5.2f} h] {msg}', flush=True)


WITHOUT = 'paper-without-mfvideo'                                 # the earlier split without MF-Video in training and validation
SHAPES = {'benchmark-crop': 'crop', 'benchmark-pad': 'pad'}      # protocols that train on frames in their true shape


def job_id(job):
    """benchmark__main__s42, paper__abl_A4__s1, papersmall__seg_unet__s1 for the same-size control,
    benchmarkcrop__abl_A4__s1 for a run on frames in their true shape,
    paperscore__main__s1 for a run of the paper only scored here, or zoom__abl_A4__s1 for the out-of-range zoom test"""
    proto, name, seed = job
    return f'{proto.replace("-", "")}__{name}__s{seed}'


def _walk(root, depth):
    root = os.path.abspath(root)
    base = root.count(os.sep)
    for d, subdirs, files in os.walk(root, followlinks=True):
        if d.count(os.sep) - base >= depth:
            subdirs[:] = []
        yield d, subdirs, files


def sh(cmd, timeout=None):
    """run a shell command; return (exit code, its last lines of output)"""
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (p.stdout or '') + (p.stderr or '')
        return p.returncode, '\n'.join(out.strip().splitlines()[-15:])
    except subprocess.TimeoutExpired:
        return 124, f'timed out after {timeout} s'


# ------------------------------------------------------------------------------------------------ environment
TORCH = '2.5.1'             # the newest PyTorch with prebuilt mamba-ssm 2.2.4 wheels for Python 3.9 to 3.13
TORCH_INDEX = 'https://download.pytorch.org/whl/cu121'
CC_URL = ('https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.5.0.post8/'
          'causal_conv1d-1.5.0.post8+cu12torch{tv}cxx11abi{abi}-{tag}-{tag}-linux_x86_64.whl')
MAMBA_URL = ('https://github.com/state-spaces/mamba/releases/download/v2.2.4/'
             'mamba_ssm-2.2.4+cu12torch{tv}cxx11abi{abi}-{tag}-{tag}-linux_x86_64.whl')
TRANSFORMERS = 'transformers>=4.46,<4.54'   # these still export the names mamba-ssm 2.2.4 imports


def check_backend(py):
    code = ("import torch, mamba_ssm; from mamba_ssm import Mamba; "
            "m = Mamba(d_model=16).cuda(); y = m(torch.randn(2, 64, 16, device='cuda')); "
            "print('OK torch', torch.__version__, 'mamba-ssm', mamba_ssm.__version__)")
    rc, out = sh(f'{py} -c "{code}"', timeout=900)
    return rc == 0 and 'OK torch' in out, out


def torch_info(py):
    """(torch version, CUDA version, C++11 ABI flag, Python tag) of the installed PyTorch, or None"""
    code = ("import sys, torch; print('INFO', torch.__version__.split('+')[0], torch.version.cuda, "
            "int(torch._C._GLIBCXX_USE_CXX11_ABI), 'cp%d%d' % sys.version_info[:2])")
    rc, out = sh(f'{py} -c "{code}"', timeout=600)
    line = [x for x in out.splitlines() if x.startswith('INFO ')]
    if rc != 0 or not line:
        return None
    _, v, cuda, abi, tag = line[-1].split()
    return v, cuda, abi == '1', tag


def install_mamba_wheels(py, info):
    tv = '.'.join(info[0].split('.')[:2])
    kw = dict(tv=tv, abi='TRUE' if info[2] else 'FALSE', tag=info[3])
    for url in (CC_URL.format(**kw), MAMBA_URL.format(**kw)):
        rc, out = sh(f'{py} -m pip install -q --no-deps "{url}"', timeout=1800)
        if rc != 0:
            log(f'install failed: {url}\n{out}')
            return False
    return True


def backend_ok(py):
    """check mamba-ssm; if it fails on an import from transformers, install a transformers that has those names"""
    ok, out = check_backend(py)
    if not ok and ('transformers' in out or 'GreedySearch' in out or 'SampleDecoder' in out):
        log(f'mamba-ssm needs an older transformers: installing {TRANSFORMERS}')
        sh(f'{py} -m pip install -q "{TRANSFORMERS}"', timeout=1800)
        ok, out = check_backend(py)
    if not ok:
        log('mamba-ssm check failed:\n' + out)
    return ok, out


def setup_env(py):
    """install PyTorch 2.5.1 and mamba-ssm 2.2.4 from prebuilt wheels; return (mamba-ssm works, one line on what
    is installed)"""
    rc, out = sh(f'{py} -m pip install -q SimpleITK thop pyyaml scikit-image einops', timeout=1200)
    if rc != 0:
        log(f'installing the small packages failed:\n{out}')
    info = torch_info(py)
    log(f'found torch {info}')
    if info and info[0] == TORCH:
        ok, out = check_backend(py)
        if ok:
            return True, out.splitlines()[-1]
    if not info or info[0] != TORCH:
        log(f'installing torch {TORCH} (about 5 minutes)')
        rc, out = sh(f'{py} -m pip install -q torch=={TORCH} --index-url {TORCH_INDEX}', timeout=2400)
        if rc != 0:
            log(f'torch {TORCH} could not be installed, keeping the one there:\n{out}')
        else:
            # torchvision and torchaudio built for the old torch would fail on import; nothing here uses them
            sh(f'{py} -m pip uninstall -y -q torchvision torchaudio', timeout=600)
        info = torch_info(py)
        log(f'now torch {info}')
    if info and install_mamba_wheels(py, info):
        ok, out = backend_ok(py)
        if ok:
            return True, out.splitlines()[-1]
    log('no prebuilt mamba-ssm wheel worked; compiling it (up to 40 minutes)')
    sh(f'{py} -m pip install -q packaging ninja', timeout=600)
    sh(f'{py} -m pip install -q causal-conv1d mamba-ssm --no-build-isolation', timeout=2400)
    ok, out = backend_ok(py)
    if ok:
        return True, 'compiled: ' + out.splitlines()[-1]
    return False, 'mamba-ssm could not be installed: ' + out.replace('\n', ' ')[-300:]


def copy_repo(tmp):
    src = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    dst = os.path.join(tmp, 'DescentNet')
    def ignore(d, names):                         # earlier outputs at the top level, compiled files, weights
        top = os.path.abspath(d) == os.path.abspath(src)
        return [n for n in names if (top and (n.startswith('runs') or n == 'cache')) or n == '__pycache__'
                or n.endswith('.pth')]
    if not os.path.isdir(dst):
        shutil.copytree(src, dst, ignore=ignore)
    return dst


# ------------------------------------------------------------------------------------------------ data
def find_releases(input_root, depth=7):
    """{'PSFHS': path, ...}: folders recognised by their contents, and zip files recognised by their names"""
    found, zips = {}, {}
    for d, subdirs, files in _walk(input_root, depth):
        low = {x.lower() for x in subdirs}
        names = set(subdirs) | set(files)
        if 'PSFHS' not in found and {'image_mha', 'label_mha'} <= names:
            found['PSFHS'] = d
        if 'JNU' not in found and {'image', 'enhance_mask', 'frame_label.csv'} <= names:
            found['JNU'] = d
        if 'IUGC' not in found and 'testing' in low and ({'training', 'train'} & low):
            found['IUGC'] = d
        if 'MFVIDEO' not in found and 'testing' not in low:
            for x in subdirs:
                if 'train' not in x.lower():
                    continue
                inner = os.path.join(d, x, 'train') if os.path.isdir(os.path.join(d, x, 'train')) else os.path.join(d, x)
                try:
                    kids = {y.lower() for y in os.listdir(inner)}
                except OSError:
                    continue
                if 'videos' in kids or 'seg' in kids:
                    found['MFVIDEO'] = d
                    break
        for f in files:
            fl = f.lower()
            if not fl.endswith('.zip'):
                continue
            p = os.path.join(d, f)
            if 'psfhs' in fl:
                zips.setdefault('PSFHS', p)
            elif 'jnu' in fl:
                zips.setdefault('JNU', p)
            elif 'iugc' in fl:
                zips.setdefault('IUGC', p)
            elif ('mf' in fl and 'video' in fl) or fl.startswith('datasetv3'):
                zips.setdefault('MFVIDEO', p)
    return found, zips


def link_data(input_root, tmp):
    """mirror each release as a folder of symbolic links under /tmp (nested zips can then be unpacked next to them) and
    return the environment variables that point the code at them"""
    found, zips = find_releases(input_root)
    data = os.path.join(tmp, 'data')
    os.makedirs(data, exist_ok=True)
    env, where = {}, {}
    for k, var in (('PSFHS', 'PSFHS_PATH'), ('JNU', 'JNU_PATH'), ('IUGC', 'IUGC_PATH'), ('MFVIDEO', 'MFVIDEO_PATH')):
        dst = os.path.join(data, CANON[k])
        if k in found:
            if not os.path.isdir(dst):
                subprocess.run(['cp', '-rs', os.path.abspath(found[k]), dst], check=True)
            env[var], where[k] = dst, found[k]
        elif k in zips:
            z = dst + '.zip'
            if not os.path.exists(z):
                os.symlink(os.path.abspath(zips[k]), z)
            env[var], where[k] = z, zips[k]
    return env, where


def md5_of(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def download(urls, dest, md5, tries=6, wait=30.0, timeout=120):
    """fetch a file to dest from the first url that works, continue a cut-off transfer, check its md5; return True
    if dest holds the right file"""
    if os.path.exists(dest) and md5_of(dest) == md5:
        return True
    part = dest + '.part'
    for attempt in range(tries):
        url = urls[attempt % len(urls)]
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={'User-Agent': 'DescentNet-retraining/1.0',
                                                   **({'Range': f'bytes={have}-'} if have else {})})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                mode = 'ab' if have and r.status == 206 else 'wb'
                with open(part, mode) as f:
                    shutil.copyfileobj(r, f, 1 << 22)
            got = md5_of(part)
            if got == md5:
                os.replace(part, dest)
                return True
            log(f'{os.path.basename(dest)}: md5 {got} instead of {md5}; downloading again')
            os.remove(part)
        except Exception as e:                          # network errors, HTTP 429 or 5xx: wait and try again
            log(f'{os.path.basename(dest)}: try {attempt + 1} of {tries} failed ({e!r:.200})')
        time.sleep(wait * (attempt + 1) + random.uniform(0, wait))
    return False


def fetch_from_zenodo(key, tmp):
    """download one release from Zenodo into /tmp/data under the name the code expects; return its path or None"""
    record, name, md5 = ZENODO[key]
    dest = os.path.join(tmp, 'data', CANON[key] + '.zip')
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    urls = [f'https://zenodo.org/records/{record}/files/{name}?download=1',
            f'https://zenodo.org/api/records/{record}/files/{name}/content']
    log(f'downloading {name} from Zenodo record {record}')
    t = time.time()
    ok = download(urls, dest, md5)
    log(f'{name}: ' + (f'done in {time.time() - t:.0f} s, md5 checked' if ok else 'download FAILED'))
    return dest if ok else None


# ------------------------------------------------------------------------------------------------ earlier sessions
def bring_back_previous(input_root, work, notebook):
    """copy the runs and scores of earlier sessions of this notebook (their output attached as an input) into the
    working folder, and the MF-Video frame cache (dn_cache) from any attached session output, which saves about an
    hour of frame extraction; return the number of the last session of this notebook found (0 if none)"""
    last, cache_from = 0, None
    for d, subdirs, files in _walk(input_root, 5):
        if 'status.json' not in files:
            continue
        try:
            st = json.load(open(os.path.join(d, 'status.json')))
        except (OSError, ValueError):
            continue
        if cache_from is None and os.path.isdir(os.path.join(d, 'dn_cache')):
            shutil.copytree(os.path.join(d, 'dn_cache'), os.path.join(work, 'dn_cache'), dirs_exist_ok=True)
            cache_from = d
            log(f'brought back the MF-Video frame cache from {d}')
        if st.get('notebook') != notebook:
            log(f'runs not taken from {d}: it is the output of notebook {st.get("notebook")}, not {notebook}')
            continue
        for sub in ('runs_benchmark', 'runs_paper', 'runs_papersmall', 'runs_paperscore', 'runs_paperwithoutmfvideo', 'runs_zoom',
                    'runs_benchmarkcrop', 'runs_benchmarkpad', 'eval', 'logs'):
            if os.path.isdir(os.path.join(d, sub)):
                shutil.copytree(os.path.join(d, sub), os.path.join(work, sub), dirs_exist_ok=True)
        last = max(last, int(st.get('session', 1)))
        log(f'brought back the output of session {st.get("session", 1)} from {d}')
    return last


def find_checkpoint_input(input_root, tmp, name, seed):
    """a finished run seed<seed>/<name> with a *_best.pth among the inputs (the released weights), unzipping
    descentnet_weights.zip to /tmp if Kaggle kept it as a zip"""
    roots = [input_root]
    for d, _, files in _walk(input_root, 6):
        for f in files:
            if f.lower().startswith('descentnet_weights') and f.lower().endswith('.zip'):
                out = os.path.join(tmp, 'weights_input', os.path.splitext(f)[0])
                if not os.path.isdir(out):
                    with zipfile.ZipFile(os.path.join(d, f)) as z:
                        z.extractall(out)
                roots.append(out)
    for r in roots:
        for d, _, files in _walk(r, 8):
            if os.path.basename(d) == name and os.path.basename(os.path.dirname(d)) == f'seed{seed}' \
                    and any(f.endswith('_best.pth') for f in files):
                return d
    return None


def find_benchmark_run(input_root, name, seed):
    """a finished benchmark run runs_benchmark/seed<seed>/<name> (with DONE and a *_best.pth) in the attached output of
    the notebook that trained it; with several finished copies, the one finished last. A run of the paper's split
    (runs_paper/...) or one still unfinished in an earlier session is never taken."""
    best = None
    for d, _, files in _walk(input_root, 9):
        if (os.path.basename(d) == name and os.path.basename(os.path.dirname(d)) == f'seed{seed}'
                and os.path.basename(os.path.dirname(os.path.dirname(d))) == 'runs_benchmark'
                and 'DONE' in files and any(f.endswith('_best.pth') for f in files)):
            t = os.path.getmtime(os.path.join(d, 'DONE'))
            if best is None or t > best[0]:
                best = (t, d)
    return best[1] if best else None


# ------------------------------------------------------------------------------------------------ status
def progress(logfile):
    """last 'Ep N/M' printed in a training log, or None"""
    try:
        with open(logfile, errors='ignore') as f:
            f.seek(max(os.path.getsize(logfile) - 20000, 0))
            txt = f.read()
    except OSError:
        return None
    hits = re.findall(r'Ep\s+(\d+)/(\d+)', txt)
    return f'{int(hits[-1][0])}/{hits[-1][1]}' if hits else None


def write_status(ctx, final=False):
    work, nb = ctx['work'], ctx['notebook']
    with LOCK:
        rows = [dict(STATE[j]) for j in ORDER]
    done = sum(r['state'] == 'done' for r in rows)
    failed = [r for r in rows if r['state'] == 'failed']
    left = [r for r in rows if r['state'] not in ('done', 'failed', 'skipped')]
    info = dict(notebook=nb, session=ctx['session'], hours_used=round((time.time() - T0) / 3600, 2),
                stop_at_hours=round((ctx['deadline'] - T0) / 3600, 2), backend=ctx['backend'], data=ctx['where'],
                jobs=rows, all_done=not left and not failed, final=final)
    json.dump(info, open(os.path.join(work, 'status.json'), 'w'), indent=2)
    L = [f'# Notebook {nb}, session {ctx["session"]}', '',
         f'Hours used in this session: {info["hours_used"]} (jobs stop at {info["stop_at_hours"]})', '',
         f'Mamba: {ctx["backend"]}', '']
    L += [f'- {k}: `{v}`' for k, v in ctx['where'].items()]
    L += ['', '| Job | GPU | State | Note |', '|---|---|---|---|']
    L += [f'| {r["id"]} | {r.get("gpu", "")} | {r["state"]} | {r.get("note", "")} |' for r in rows]
    L.append('')
    if final:
        if not left and not failed:
            L.append(f'ALL JOBS OF NOTEBOOK {nb} ARE DONE. Download results_{nb}.zip from the output.')
        if left:
            L.append(f'{len(left)} job(s) left. NEXT STEP: run notebook {nb} again with the output of this session '
                     f'(session {ctx["session"]}) attached as an input. Finished jobs are skipped.')
        if failed:
            L.append(f'{len(failed)} job(s) failed. Send the matching files from logs/ (and STATUS.md).')
    L.append(f'Done {done} of {len(rows)}.')
    open(os.path.join(work, 'STATUS.md'), 'w').write('\n'.join(L) + '\n')


def pack_results(work, notebook):
    z = os.path.join(work, f'results_{notebook}.zip')
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as f:
        for sub in ('eval', 'logs'):
            for p in sorted(glob.glob(os.path.join(work, sub, '**', '*'), recursive=True)):
                if os.path.isfile(p):
                    f.write(p, os.path.relpath(p, work))
        for p in sorted(glob.glob(os.path.join(work, 'runs_*', 'seed*', '*', '*'))):
            if os.path.basename(p) in ('metrics.json', 'DONE', 'FAILED'):
                f.write(p, os.path.relpath(p, work))
        for p in ('STATUS.md', 'status.json', 'shape_runs.csv', 'shape_means.csv', 'shape_differences.csv',
                  'frames_as_trained_crop.png', 'frames_as_trained_pad.png'):
            if os.path.exists(os.path.join(work, p)):
                f.write(os.path.join(work, p), p)
    return z


# ------------------------------------------------------------------------------------------------ jobs
def run_proc(cmd, env, cwd, logfile, deadline, jid=None):
    """run one command with its output in logfile, stop it at the deadline; return 'ok', 'failed' or 'stopped'"""
    with open(logfile, 'a') as lf:
        lf.write(f'\n===== {time.strftime("%Y-%m-%d %H:%M:%S")} {" ".join(cmd)}\n')
        lf.flush()
        p = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        while p.poll() is None:
            if time.time() > deadline:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
                return 'stopped'
            if jid is not None:
                ep = progress(logfile)
                with LOCK:
                    if ep and STATE[jid]['state'] == 'training':
                        STATE[jid]['note'] = f'epoch {ep}'
            time.sleep(POLL)
    return 'ok' if p.returncode == 0 else 'failed'


def set_state(jid, **kw):
    with LOCK:
        STATE[jid].update(**kw)


def do_job(gpu, job, ctx):
    """train (or take the attached checkpoint) and score one job; return False if the session has run out of time"""
    a, work, deadline = ctx['args'], ctx['work'], ctx['deadline']
    proto, name, seed = job
    jid = job_id(job)
    score_only = proto == 'paper-score'
    small = proto == 'paper-small'
    without = proto == WITHOUT
    zoom_only = proto == 'zoom'
    shape = SHAPES.get(proto, '')
    root = os.path.join(work, 'runs_paperscore' if score_only else ('runs_' + proto.replace('-', '')))
    proto = 'paper' if (score_only or small or without) else ('benchmark' if (zoom_only or shape) else proto)   # the split it trained on
    run_dir = os.path.join(root, f'seed{seed}', name)
    ev_dir = os.path.join(work, 'eval', jid)
    logfile = os.path.join(work, 'logs', jid + '.log')
    env = dict(ctx['env'], CUDA_VISIBLE_DEVICES=str(gpu), DN_SPLIT=proto, DN_SHAPE=shape)
    if small:
        env['DN_TRAIN_MATCH'] = 'benchmark'
    if without:
        env['DN_LEAVE_OUT'] = 'MF-Video'
    set_state(jid, gpu=gpu)

    if os.path.exists(os.path.join(ev_dir, 'DONE')) and os.path.exists(os.path.join(run_dir, 'DONE')):
        set_state(jid, state='done', note='finished in an earlier session')
        return True
    if name in NEEDS_MAMBA and not ctx['mamba_ok']:
        set_state(jid, state='not started', note='needs mamba-ssm, which could not be installed in this session')
        return True
    if score_only and not os.path.exists(os.path.join(run_dir, 'DONE')):
        src = find_checkpoint_input(a.input_root, a.tmp, name, seed)
        if src is None:
            set_state(jid, state='skipped', note='descentnet_weights.zip is not attached; nothing to score')
            return True
        shutil.copytree(src, run_dir, dirs_exist_ok=True)
        open(os.path.join(run_dir, 'DONE'), 'w').write('released weights\n')
        log(f'GPU {gpu}: {jid} scores the attached checkpoint {src}')
    if zoom_only and not os.path.exists(os.path.join(run_dir, 'DONE')):
        src = find_benchmark_run(a.input_root, name, seed)
        if src is None:
            set_state(jid, state='skipped', note='the output of the notebook that trained this benchmark run is not '
                                                  'attached; nothing to score')
            return True
        shutil.copytree(src, run_dir, dirs_exist_ok=True, ignore=shutil.ignore_patterns('*_last.pth'))
        open(os.path.join(run_dir, 'DONE'), 'w').write(f'benchmark run from {src}\n')
        log(f'GPU {gpu}: {jid} takes the finished benchmark run {src}')

    if not os.path.exists(os.path.join(run_dir, 'DONE')):
        if deadline - time.time() < a.min_start_hours * 3600:
            set_state(jid, state='not started', note='too little time left in this session')
            return False
        resumed = bool(glob.glob(os.path.join(run_dir, '*_last.pth')))
        set_state(jid, state='training', note='resuming' if resumed else 'starting')
        log(f'GPU {gpu}: train {jid}' + (' (resuming)' if resumed else ''))
        write_status(ctx)
        res = run_proc(ctx['train_cmd'](name, seed, root), env, ctx['repo'], logfile, deadline, jid)
        if res == 'stopped':
            set_state(jid, state='stopped', note=f'at epoch {progress(logfile) or "?"}; continues in the next session')
            log(f'GPU {gpu}: {jid} stopped at the time limit')
            return False
        if res == 'failed' or not os.path.exists(os.path.join(run_dir, 'DONE')):
            set_state(jid, state='failed', note=f'training failed, see logs/{jid}.log')
            log(f'GPU {gpu}: {jid} FAILED')
            return True

    if deadline - time.time() < a.min_eval_hours * 3600:
        set_state(jid, state='trained', note='scoring left for the next session')
        return False
    set_state(jid, state='scoring', note='')
    log(f'GPU {gpu}: score {jid}')
    write_status(ctx)
    cmd = (ctx['shape_cmd'](name, seed, shape, run_dir, ev_dir) if shape else
           ctx['eval_cmd'](name, seed, proto, run_dir, ev_dir) + (['--zooms', ZOOM_LEVELS] if zoom_only else []))
    res = run_proc(cmd, dict(env, DN_SPLIT='benchmark', DN_TRAIN_MATCH='', DN_LEAVE_OUT=''),
                   ctx['repo'], logfile, deadline)
    if res == 'ok' and os.path.exists(os.path.join(ev_dir, 'DONE')):
        for p in glob.glob(os.path.join(run_dir, '*_last.pth')):    # the optimizer state is no longer needed
            os.remove(p)
        set_state(jid, state='done', note='trained and scored')
        log(f'GPU {gpu}: {jid} done')
        return True
    if res == 'stopped':
        set_state(jid, state='trained', note='scoring stopped at the time limit; repeated in the next session')
        return False
    set_state(jid, state='failed', note=f'scoring failed, see logs/{jid}.log')
    return True


def worker(gpu, pending, ctx):
    while True:
        with LOCK:
            if not pending:
                return
            job = pending.pop(0)
        try:
            go_on = do_job(gpu, job, ctx)
        except Exception as e:                        # keep the other GPU and the status file going
            set_state(job_id(job), state='failed', note=f'runner error: {e!r}'[:200])
            go_on = True
        write_status(ctx)
        if not go_on:
            with LOCK:
                for j in pending:
                    if STATE[job_id(j)]['state'] == 'waiting':
                        STATE[job_id(j)]['note'] = 'waits for the next session'
            return


def gpu_count():
    rc, out = sh('nvidia-smi -L', timeout=60)
    return len([x for x in out.splitlines() if x.startswith('GPU ')]) if rc == 0 else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--notebook', required=True)
    ap.add_argument('--jobs', required=True, help='JSON list of [protocol, name, seed], in priority order')
    ap.add_argument('--hours', type=float, default=11.2, help='stop every job this many hours after the start')
    ap.add_argument('--min-start-hours', type=float, default=0.25, help='start no training with less time left')
    ap.add_argument('--min-eval-hours', type=float, default=0.25, help='start no scoring with less time left')
    ap.add_argument('--input-root', default='/kaggle/input')
    ap.add_argument('--work', default='/kaggle/working')
    ap.add_argument('--tmp', default='/tmp')
    ap.add_argument('--fake', default=None, help='testing only: a script that stands in for training and scoring')
    a = ap.parse_args(argv)

    jobs = json.loads(a.jobs)
    for j in jobs:
        if len(j) != 3 or j[0] not in ('benchmark', 'paper', 'paper-small', 'paper-score', 'zoom', WITHOUT, *SHAPES):
            raise SystemExit(f'bad job {j}: use [protocol, name, seed] with protocol benchmark, paper, paper-small, '
                             'paper-without-mfvideo, paper-score, zoom, benchmark-crop or benchmark-pad')
    STATE.clear()
    ORDER.clear()
    for j in jobs:
        ORDER.append(job_id(j))
        STATE[job_id(j)] = dict(id=job_id(j), state='waiting', note='', gpu='')
    work, py = a.work, sys.executable
    for sub in ('logs', 'eval'):
        os.makedirs(os.path.join(work, sub), exist_ok=True)
    ctx = dict(args=a, work=work, notebook=a.notebook, deadline=time.time() + a.hours * 3600,
               backend='not checked yet', where={}, session=1, mamba_ok=True)

    n_gpu = 2 if a.fake else gpu_count()
    if n_gpu == 0:
        raise SystemExit('No GPU found. In the notebook settings choose Accelerator: GPU T4 x2.')
    ctx['session'] = bring_back_previous(a.input_root, work, a.notebook) + 1
    log(f'notebook {a.notebook}, session {ctx["session"]}, {n_gpu} GPU(s), {len(jobs)} job(s)')

    if a.fake:
        repo, data_env, ctx['backend'], ctx['where'] = (
            os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')), {}, 'fake run', {})
    else:
        repo = copy_repo(a.tmp)
        ctx['mamba_ok'], ctx['backend'] = setup_env(py)
        log(f'Mamba: {ctx["backend"]}')
        data_env, ctx['where'] = link_data(a.input_root, a.tmp)
        if 'PSFHS' not in ctx['where'] or 'MFVIDEO' not in ctx['where']:
            time.sleep(random.uniform(0, 60))           # notebooks started together do not all hit Zenodo at once
        for k, var in (('PSFHS', 'PSFHS_PATH'), ('MFVIDEO', 'MFVIDEO_PATH')):
            if k not in ctx['where']:
                z = fetch_from_zenodo(k, a.tmp)
                if z:
                    data_env[var] = z
                    ctx['where'][k] = f'downloaded from zenodo.org/records/{ZENODO[k][0]} ({ZENODO[k][1]}, md5 checked)'
        missing = [k for k in CANON if k not in ctx['where']]
        if missing:
            for jid in ORDER:
                STATE[jid].update(state='not started', note='data missing: ' + ', '.join(missing))
            write_status(ctx, final=True)
            raise SystemExit('Missing releases: ' + '; '.join(f'{k}: {HOW_TO_ADD[k]}' for k in missing))
    ctx['repo'] = repo
    env = dict(os.environ, **data_env)
    env.update(PYTHONPATH=os.path.join(repo, 'src'), DN_WORKERS='2', DN_CUDNN_BENCHMARK='1', PYTHONUNBUFFERED='1',
               DN_EXTRACT_THREADS='4',                 # cut the MF-Video frames with 4 threads (the same frames)
               DN_CACHE=os.path.join(work, 'dn_cache'))    # kept in the output, so the next session reuses the frames
    if ctx['mamba_ok'] and not a.fake:
        env['DESCENTNET_SSM'] = 'mamba_ssm'          # fail loudly rather than train the slow plain PyTorch layer
    ctx['env'] = env

    if not a.fake:
        # load the data once before the GPUs start: checks that every image of the split files is found, and fills
        # the MF-Video frame cache so that the two GPUs do not both write it at the same time
        protos = sorted({('paper' if j[0] in ('paper-score', 'paper-small', WITHOUT) else ('benchmark' if j[0] == 'zoom' or j[0] in SHAPES
                                                                                  else j[0])) for j in jobs} | {'benchmark'})
        shapes = sorted({SHAPES[j[0]] for j in jobs if j[0] in SHAPES})
        res = 'ok'
        if shapes:                                       # ten seconds on drawn frames, with the versions installed here
            res = run_proc([py, os.path.join(repo, 'tests', 'test_true_shape.py'), '--drawn'], env, repo,
                           os.path.join(work, 'logs', 'check_data.log'), ctx['deadline'])
            log(f'check of the true shape on drawn frames: {res}')
        log(f'checking the data for: {", ".join(protos + shapes)}')
        if res == 'ok':
            cmd = [py, os.path.join(repo, 'kaggle', 'check_data.py'), '--protocols', ','.join(protos)]
            if shapes:
                cmd += ['--shapes', ','.join(shapes), '--picture', os.path.join(work, 'frames_as_trained')]
            res = run_proc(cmd, env, repo, os.path.join(work, 'logs', 'check_data.log'), ctx['deadline'])
        log(f'data check: {res} (logs/check_data.log)')
        if res != 'ok':
            for jid in ORDER:
                STATE[jid].update(state='not started', note='data check failed, see logs/check_data.log')
            write_status(ctx, final=True)
            raise SystemExit('The data check failed: see logs/check_data.log in the output.')

    if a.fake:
        ctx['train_cmd'] = lambda name, seed, root: [py, a.fake, 'train', name, str(seed), root]
        ctx['eval_cmd'] = lambda name, seed, proto, run_dir, ev_dir: [py, a.fake, 'eval', run_dir, ev_dir]
        ctx['shape_cmd'] = ctx['eval_cmd']
    else:
        ctx['train_cmd'] = lambda name, seed, root: [py, os.path.join(repo, 'scripts', 'run.py'), '--name', name,
                                                     '--seed', str(seed), '--save-root', root]
        ctx['eval_cmd'] = lambda name, seed, proto, run_dir, ev_dir: [
            py, os.path.join(repo, 'scripts', 'protocol_eval.py'), '--run-dir', run_dir, '--name', name,
            '--seed', str(seed), '--protocol', proto, '--out', ev_dir]
        ctx['shape_cmd'] = lambda name, seed, shape, run_dir, ev_dir: [
            py, os.path.join(repo, 'scripts', 'shape_eval.py'), '--run-dir', run_dir, '--name', name,
            '--seed', str(seed), '--shape', shape, '--out', ev_dir]

    write_status(ctx)
    pending = list(jobs)
    threads = [threading.Thread(target=worker, args=(g, pending, ctx)) for g in range(n_gpu)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        for t in threads:
            t.join(timeout=max(POLL * 3, 1))
        write_status(ctx)
    write_status(ctx, final=True)
    if any(j[0] in SHAPES and STATE[job_id(j)]['state'] == 'done' for j in jobs) and not a.fake:
        t = os.path.join(work, 'logs', 'shape_table.log')
        run_proc([py, os.path.join(repo, 'scripts', 'shape_table.py'), '--eval', os.path.join(work, 'eval'), '--out', work],
                 env, repo, t, time.time() + 1200)
        print(open(t, errors='ignore').read(), flush=True)
    z = pack_results(work, a.notebook)
    print(open(os.path.join(work, 'STATUS.md')).read(), flush=True)
    log(f'results: {z}')


if __name__ == '__main__':
    main()
