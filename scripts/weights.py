#!/usr/bin/env python3
"""The trained weights: download them, check them, or pack and upload your own.

    python3 scripts/weights.py get                          the four networks analysed in detail (273 MB)
    python3 scripts/weights.py get --list                   every run of the paper and whether its weights are released
    python3 scripts/weights.py get --groups splits          the released runs of one group of configs/paper_runs.csv
    python3 scripts/weights.py get --groups true_shape      the 12 runs trained with the width of the frames restored
    python3 scripts/weights.py get --groups without_mfvideo the 8 runs trained without MF-Video, once their weights are uploaded
    python3 scripts/weights.py get --only abl_A4            the released runs of one network
    python3 scripts/weights.py get --all                    every released run
    python3 scripts/weights.py check                        every weight file that is here: is it the run of the paper, does it load

    python3 scripts/weights.py pack --from FOLDER --out OUT     one file per run from training folders
    python3 scripts/weights.py upload OUT                       to a draft release on GitHub (asks for a token)

`get` needs only Python. It takes the files from the Releases page of the repository, checks size and SHA-256, and puts each into
the folder that configs/paper_runs.csv names, so evaluation, audit and scripts/train_paper.py find them and do not train
these runs again. A download that was cut off goes on.

`pack` looks through the folders for runs of configs/paper_runs.csv (<kind>/seed<N>/<name>/*_best.pth, for example
runs_benchmark/seed42/abl_A4/). It takes a checkpoint only if its best validation score is, to the last digit, the one
in the stored metrics.json of that run, so a checkpoint of another run cannot slip in. It keeps the weights that the
evaluation loads, and for the runs with stale BatchNorm statistics both the averaged and the raw copy, which the audit compares.
A packed file is named after its folder, runs_other_splits__seed1__main__main_best.pth.
"""
import argparse
import csv
import getpass
import glob
import hashlib
import json
import os
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
API = os.environ.get('GITHUB_API_URL', 'https://api.github.com')
REPO, TAG, FOUR = 'Ammar-ss/DescentNet', 'v1.0', 'descentnet_weights.zip'
SKIP = {'.git', '__pycache__', 'cache', 'node_modules', '__MACOSX', 'rebuilt', 'release'}


def paper_runs():
    with open(os.path.join(ROOT, 'configs', 'paper_runs.csv'), newline='', encoding='utf-8') as fh:
        return {r['folder']: r for r in csv.DictReader(fh)}


def stored_metrics(r):
    """metrics.json of a run of the paper, from release/"""
    rel, name, seed = os.path.join(ROOT, 'release'), r['name'], f'seed{r["seed"]}'
    place = {'splits': ('retraining',), 'true_shape': ('shape', 'true_shape'), 'without_mfvideo': ('without_mfvideo',)}.get(r['group'])
    if place:
        inside = '/'.join(r['folder'].split('/')[1:]) + '/metrics.json'
        for z in sorted(glob.glob(os.path.join(rel, *place, '*.zip'))):
            with zipfile.ZipFile(z) as f:
                if inside in f.namelist():
                    return json.loads(f.read(inside))
        return None
    p = {'main': ('runs', seed, name), 'shipped_order': ('runs_original_landmark_order', seed, name),
         'other_splits': ('runs_other_splits', seed, name), 'stale_batchnorm': ('runs_stale_batchnorm', name),
         'second_softmax': ('runs_original_landmark_order', 'broken_baselines', name)}[r['group']]
    p = os.path.join(rel, *p, 'metrics.json')
    return json.load(open(p, encoding='utf-8')) if os.path.isfile(p) else None


def asset_name(folder, filename):
    return '__'.join(folder.split('/') + [filename])


def asset_place(name):
    """(folder, file name) of a packed file, or None"""
    *folder, f = name.split('__')
    return ('/'.join(folder), f) if folder and f.endswith('_best.pth') else None


def digest(path, kind):
    h = hashlib.new(kind)
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def mb(n):
    return f'{n / 2 ** 20:,.0f} MB'


# ------------------------------------------------------------------------------------------------ get
def fetch(asset, dst):
    """download one file of the release; goes on with a .part file and checks size and SHA-256"""
    size, part = asset['size'], dst + '.part'
    want = (asset.get('digest') or '').replace('sha256:', '')
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for attempt in range(5):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have > size:
            os.remove(part)
            have = 0
        try:
            if have < size:
                q = urllib.request.Request(asset['browser_download_url'], headers={'Range': f'bytes={have}-'} if have else {})
                with urllib.request.urlopen(q, timeout=60) as r, open(part, 'ab' if r.status == 206 else 'wb') as fh:
                    for block in iter(lambda: r.read(1 << 20), b''):
                        fh.write(block)
        except (urllib.error.URLError, OSError) as e:
            print(f'    {e}, trying again')
            continue
        if os.path.getsize(part) == size and (not want or digest(part, 'sha256') == want):
            os.replace(part, dst)
            return
        if os.path.getsize(part) >= size:
            print('    the file does not match its SHA-256, downloading it again')
            os.remove(part)
    raise SystemExit(f'could not download {asset["name"]}; start the same command again, or take it from the Releases page')


def released(repo, tag):
    url = f'{API}/repos/{repo}/releases/tags/{tag}'
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            rel = json.load(r)
        assets, page = [], 1
        while True:
            with urllib.request.urlopen(f'{API}/repos/{repo}/releases/{rel["id"]}/assets?per_page=100&page={page}', timeout=60) as r:
                a = json.load(r)
            assets += a
            page += 1
            if len(a) < 100:
                return {x['name']: x for x in assets if x.get('state', 'uploaded') == 'uploaded'}
    except urllib.error.HTTPError as e:
        raise SystemExit(f'{url}: {e}. The release is not published, or its page has moved.')
    except urllib.error.URLError as e:
        raise SystemExit(f'{url}: {e}. On a Mac with Python from python.org, run "Install Certificates.command" in its folder once.')


def get(a):
    runs, assets = paper_runs(), released(a.repo, a.tag)
    single = {}
    for n in assets:
        place = asset_place(n)
        if place and place[0] in runs:
            single[place[0]] = (n, place[1])
    four = {f'runs/seed42/{n}' for n in ('main', 'abl_A4', 'joint_dtnet', 'lmk_phdnet')} if FOUR in assets else set()
    if a.list:
        for g in dict.fromkeys(r['group'] for r in runs.values()):
            these = [f for f, r in runs.items() if r['group'] == g]
            ok = [f for f in these if f in single or f in four]
            print(f'\n{g}: weights of {len(ok)} of {len(these)} runs')
            for f in these:
                print(f'  {"yes" if f in ok else "-  "}  {f}')
        return 0
    groups, only = set(filter(None, a.groups.split(','))), set(filter(None, a.only.split(',')))
    pick = lambda f: a.all or runs[f]['group'] in groups or runs[f]['name'] in only
    default = not (a.all or groups or only)
    todo = [f for f in single if pick(f)]
    want_four = default or any(pick(f) for f in four)
    if want_four and not all(glob.glob(os.path.join(ROOT, f, '*_best.pth')) for f in four or ['none']):
        if FOUR not in assets:
            raise SystemExit(f'{FOUR} is not in the release')
        print(f'{FOUR}, {mb(assets[FOUR]["size"])}')
        z = os.path.join(ROOT, FOUR)
        fetch(assets[FOUR], z)
        with zipfile.ZipFile(z) as f:
            for m in f.namelist():
                if os.path.normpath(m).startswith('runs' + os.sep) and '..' not in m:
                    f.extract(m, ROOT)
        os.remove(z)
    elif want_four:
        print('the four networks analysed in detail are here')
    todo = [f for f in todo if not os.path.isfile(os.path.join(ROOT, f, single[f][1]))]
    if todo or not default:
        print(f'{len(todo)} single runs to download, {mb(sum(assets[single[f][0]]["size"] for f in todo))}')
    for f in todo:
        n, file = single[f]
        print(f'  {f}, {mb(assets[n]["size"])}', flush=True)
        fetch(assets[n], os.path.join(ROOT, f, file))
        with open(os.path.join(ROOT, f, 'DONE'), 'w') as fh:              # evaluation and training look for this marker
            fh.write('released weights\n')
    if not default:
        none = [f for f in runs if pick(f) and f not in single and f not in four]
        if none:
            print(f'{len(none)} runs of this choice have no released weights: ' + ', '.join(none[:6]) + (' ...' if len(none) > 6 else ''))
    return 0


# ------------------------------------------------------------------------------------------------ pack and check
def build(name):
    sys.path[:0] = [p for p in (os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts')) if p not in sys.path]
    import evaluate as E
    return E.build('main' if name.startswith('lodo_') else name)           # leave-one-release-out runs are DescentNet


def loads(m, state, kw):
    """the weights fit the network, and it gives finite numbers on a random image"""
    import torch
    res = m.load_state_dict(state, strict=False)
    if res.missing_keys or res.unexpected_keys:
        return False
    with torch.no_grad():
        o = m.eval()(torch.rand(1, 1, 256, 256), torch.tensor([0]), torch.tensor([0.5]), **kw)
    return bool(torch.isfinite(o['mask']).all() and torch.isfinite(o['heatmaps_tp']).all())


def find(folders, runs):
    """{folder of the run: [checkpoints]} for every run of the paper that is somewhere below the folders"""
    short = {'/'.join(f.split('/')[-3:]): f for f in runs}
    hits = {}
    for top in folders:
        top = os.path.abspath(os.path.expanduser(top))
        if not os.path.isdir(top):
            raise SystemExit(f'no folder {top}')
        for d, sub, files in os.walk(top, followlinks=True):
            sub[:] = sorted(s for s in sub if s not in SKIP)
            f = short.get('/'.join(d.split(os.sep)[-3:]))
            if f:
                hits.setdefault(f, []).extend(os.path.join(d, x) for x in sorted(files) if x.endswith('_best.pth'))
    return {f: p for f, p in hits.items() if p}


def pack(a):
    import torch
    runs, bad = paper_runs(), []
    hits = find(a.src, runs)
    print(f'{len(hits)} of the {len(runs)} runs of the paper found')
    os.makedirs(a.out, exist_ok=True)
    for f in [x for x in runs if x in hits]:
        r, want = runs[f], (stored_metrics(runs[f]) or {}).get('best_val')
        ck = src = None
        for p in hits[f]:
            c = torch.load(p, map_location='cpu', weights_only=False, mmap=True)
            if want is not None and c.get('best_val') == want:
                ck, src = c, p
                break
        if ck is None:
            print(f'  {f}: NOT TAKEN, best validation score {[torch.load(p, map_location="cpu", weights_only=False, mmap=True).get("best_val") for p in hits[f]]}, stored {want}')
            bad.append(f)
            continue
        dst = os.path.join(a.out, asset_name(f, os.path.basename(src)))
        if not os.path.exists(dst):
            m, _, key, kw = build(r['name'])
            key = key if ck.get(key) is not None else 'model'
            if not loads(m, ck[key], kw):
                print(f'  {f}: LOAD FAILED')
                bad.append(f)
                continue
            keep = ('ema', 'model') if r['group'] == 'stale_batchnorm' else (key,)
            new = {k: {n: t.clone() for n, t in ck[k].items()} for k in keep}
            new.update(name=r['name'], seed=int(r['seed']), run=f, epoch=int(ck['epoch']), best_val=float(ck['best_val']))
            torch.save(new, dst + '.tmp')
            os.replace(dst + '.tmp', dst)
        print(f'  {f}: ok, {mb(os.path.getsize(dst))}', flush=True)
    print('ALL OK' if not bad else f'{len(bad)} NOT PACKED: ' + ', '.join(bad))
    return 1 if bad or not hits else 0


def check(a):
    import torch
    runs, bad, n = paper_runs(), [], 0
    for f, r in runs.items():
        for p in glob.glob(os.path.join(ROOT, f, '*_best.pth')):
            n += 1
            try:
                ck = torch.load(p, map_location='cpu', weights_only=True)
            except Exception:                                             # a checkpoint of your own training run
                ck = torch.load(p, map_location='cpu', weights_only=False)
            m, _, key, kw = build(r['name'])
            ok = loads(m, ck[key] if ck.get(key) is not None else ck['model'], kw)
            want = (stored_metrics(r) or {}).get('best_val')
            if 'best_val' in ck:
                same = ck['best_val'] == want
            else:                                                         # descentnet_weights.zip notes the md5 of the source
                from pack_weights import PAPER
                same = f.startswith('runs/seed42/') and ck.get('source_md5') == PAPER.get(r['name'])
            print(f'  {f}: {"loads" if ok else "LOAD FAILED"}, {"the run of the paper" if same else "not the run of the paper"}', flush=True)
            if not ok:
                bad.append(f)
    print(f'{n} weight files, ' + ('all load' if not bad else f'{len(bad)} do not load: ' + ', '.join(bad)))
    return 1 if bad or not n else 0


# ------------------------------------------------------------------------------------------------ upload
def curl(token, method, url, data=None, file=None, show=False):
    """one call of the GitHub API with curl; the token goes through stdin, so it shows in no process list"""
    cmd = ['curl', '-K', '-', '-sS' if not show else '-#', '-X', method, '-w', '\n%{http_code}', '--retry', '3']
    if file:
        cmd += ['-T', file, '-H', 'Content-Type: application/octet-stream']
    elif data is not None:
        cmd += ['-d', json.dumps(data), '-H', 'Content-Type: application/json']
    conf = f'header = "Authorization: Bearer {token}"\nheader = "Accept: application/vnd.github+json"\nurl = "{url}"\n'
    p = subprocess.run(cmd, input=conf, stdout=subprocess.PIPE, stderr=None if show else subprocess.PIPE, text=True)
    body, _, code = p.stdout.rpartition('\n')
    try:
        out = json.loads(body) if body.strip() else {}
    except json.JSONDecodeError:
        out = {'message': body[:200]}
    return int(code or 0), out


def upload(a):
    files = sorted(p for d in a.folder for p in glob.glob(os.path.join(os.path.expanduser(d), '*'))
                   if os.path.basename(p) == FOUR or asset_place(os.path.basename(p)))
    if not files:
        raise SystemExit(f'no weight files in {", ".join(a.folder)}')
    token = os.environ.get('GITHUB_TOKEN') or getpass.getpass('GitHub token (not shown while you paste it): ').strip()
    base = f'{API}/repos/{a.repo}/releases'
    code, rels = curl(token, 'GET', f'{base}?per_page=100')
    if code != 200:
        raise SystemExit(f'GitHub answers {code}: {rels.get("message")}. The token needs read and write access to the contents of {a.repo}.')
    rel = next((r for r in rels if r['tag_name'] == a.tag), None)
    if rel is None:
        code, rel = curl(token, 'POST', base, dict(tag_name=a.tag, name=a.tag, draft=True, body='Code, split, results and trained weights of the paper.'))
        if code != 201:
            raise SystemExit(f'GitHub answers {code}: {rel.get("message")}. The token needs read and write access to the contents of {a.repo}.')
        print(f'draft release {a.tag} made')
    have, page = {}, 1
    while True:
        code, part = curl(token, 'GET', f'{base}/{rel["id"]}/assets?per_page=100&page={page}')
        if code != 200:
            raise SystemExit(f'GitHub answers {code}: {part}')
        have.update({x['name']: x for x in part})
        page += 1
        if len(part) < 100:
            break
    target, bad = rel['upload_url'].split('{')[0], []
    print(f'{len(files)} files, {mb(sum(map(os.path.getsize, files)))}, to the release {a.tag} of {a.repo}')
    for i, p in enumerate(files, 1):
        n, size = os.path.basename(p), os.path.getsize(p)
        old = have.get(n)
        if old and old['state'] == 'uploaded' and (old['size'] == size or not a.replace):
            print(f'[{i}/{len(files)}] {n}: already there' + ('' if old['size'] == size else ' with another size, kept (--replace overwrites it)'))
            continue
        print(f'[{i}/{len(files)}] {n}, {mb(size)}', flush=True)
        if old:                                                           # a transfer that was cut off, or --replace
            curl(token, 'DELETE', f'{base}/assets/{old["id"]}')
        code, new = curl(token, 'POST', f'{target}?name={urllib.parse.quote(n)}', file=p, show=sys.stderr.isatty())
        sha = (new.get('digest') or '').replace('sha256:', '')
        if code != 201 or new.get('size') != size or (sha and sha != digest(p, 'sha256')):
            print(f'    FAILED: {code} {new.get("message", "")} {new.get("errors", "")}')
            bad.append(n)
    print('ALL UPLOADED' if not bad else f'{len(bad)} FAILED, start the same command again: ' + ', '.join(bad))
    if rel.get('draft'):
        print(f'The release is still a draft that only you can see. When everything is there, publish it at https://github.com/{a.repo}/releases')
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='what', required=True)
    g = sub.add_parser('get', help='download released weights')
    g.add_argument('--all', action='store_true')
    g.add_argument('--groups', default='', help='groups of configs/paper_runs.csv, comma-separated')
    g.add_argument('--only', default='', help='networks, comma-separated')
    g.add_argument('--list', action='store_true')
    sub.add_parser('check', help='check the weight files in this repository')
    p = sub.add_parser('pack', help='one file per run from training folders')
    p.add_argument('--from', dest='src', nargs='+', required=True)
    p.add_argument('--out', default='weights_release')
    u = sub.add_parser('upload', help='upload packed files to a draft release')
    u.add_argument('folder', nargs='+')
    u.add_argument('--replace', action='store_true', help='overwrite files of the same name and another size')
    for x in (g, u):
        x.add_argument('--repo', default=REPO)
        x.add_argument('--tag', default=TAG)
    a = ap.parse_args(argv)
    return {'get': get, 'check': check, 'pack': pack, 'upload': upload}[a.what](a)


if __name__ == '__main__':
    sys.exit(main())
