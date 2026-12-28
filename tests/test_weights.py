#!/usr/bin/env python
"""scripts/weights.py: pack, upload, get and check, with random weights and a stand-in for the GitHub server.

    python tests/test_weights.py

Needs curl for the upload. Nothing leaves the computer.
"""
import csv
import hashlib
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts')]
import torch  # noqa: E402

import evaluate as E  # noqa: E402
import weights as W  # noqa: E402

PICK = ['runs_stale_batchnorm/seed42/lmk_lunet_lmk', 'retraining/runs_benchmark/seed1/abl_A4', 'runs_other_splits/seed1/main',
        'retraining/runs_benchmarkcrop/seed1/lmk_phdnet']


class GitHub(http.server.BaseHTTPRequestHandler):
    """the few calls of the GitHub API that the script makes"""
    rel, files, token, log = None, {}, 'secret', []

    def out(self, code, data=b'', kind='application/json', headers=()):
        data = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def body(self):
        if self.headers.get('Transfer-Encoding', '') == 'chunked':
            raise AssertionError('GitHub wants a Content-Length')
        return self.rfile.read(int(self.headers.get('Content-Length', 0)))

    def assets(self):
        return [dict(id=i, name=n, size=len(b), state=st, digest='sha256:' + hashlib.sha256(b).hexdigest(),
                     browser_download_url=f'{self.url()}/dl/{n}') for i, (n, (b, st)) in enumerate(sorted(self.files.items()), 1)]

    def url(self):
        return f'http://127.0.0.1:{self.server.server_port}'

    def signed_in(self):
        return self.headers.get('Authorization') == f'Bearer {self.token}'

    def do_GET(self):
        c, path = type(self), self.path.split('?')[0]
        if path.startswith('/dl/'):
            b, a = c.files[path[4:]][0], int((self.headers.get('Range') or 'bytes=0-')[6:].rstrip('-'))
            return self.out(206 if a else 200, b[a:], 'application/octet-stream')
        if path.endswith('/releases'):
            return self.out(200, [c.rel] if c.rel else []) if self.signed_in() else self.out(401, dict(message='Bad credentials'))
        if path.endswith('/releases/tags/v1.0'):
            return self.out(200, c.rel) if c.rel and not c.rel['draft'] else self.out(404, dict(message='Not Found'))
        if path.endswith('/assets'):
            return self.out(200, self.assets() if self.path.endswith('page=1') else [])
        self.out(404, {})

    def do_POST(self):
        c, b = type(self), self.body()
        if not self.signed_in():
            return self.out(401, dict(message='Bad credentials'))
        if self.path.startswith('/up'):
            n = self.path.split('name=')[1]
            if n in c.files:
                return self.out(422, dict(message='already_exists'))
            c.files[n] = (b, 'uploaded')
            c.log.append(n)
            return self.out(201, next(x for x in self.assets() if x['name'] == n))
        c.rel = dict(json.loads(b), id=7, upload_url=self.url() + '/up{?name,label}')
        self.out(201, c.rel)

    def do_DELETE(self):
        c, i = type(self), int(self.path.split('/')[-1])
        c.files.pop(sorted(c.files)[i - 1])
        self.out(204)

    def log_message(self, *a):
        pass


def training_folder(base):
    """random checkpoints in the layout that training leaves, with the stored best validation score"""
    runs = W.paper_runs()
    for f in PICK:
        torch.manual_seed(1)
        m, tag, _, _ = E.build(runs[f]['name'])
        d = os.path.join(base, 'somewhere', *f.split('/')[-3:])
        os.makedirs(d)
        sd = m.state_dict()
        torch.save(dict(model=sd, ema=sd, epoch=3, best_val=W.stored_metrics(runs[f])['best_val']), os.path.join(d, f'{tag}_best.pth'))
    d = os.path.join(base, 'somewhere', 'runs_benchmark', 'seed2', 'abl_A4')         # a run that is not the one of the paper
    os.makedirs(d)
    torch.save(dict(model=sd, ema=sd, epoch=3, best_val=0.123), os.path.join(d, 'abl_A4_best.pth'))
    return base


def test_all():
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), GitHub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = dict({k: v for k, v in os.environ.items() if 'proxy' not in k.lower()}, GITHUB_API_URL=f'http://127.0.0.1:{server.server_port}', GITHUB_TOKEN='secret')

    def run(root, *args, code=0, **more):
        p = subprocess.run([sys.executable, os.path.join(root, 'scripts', 'weights.py'), *args], env=dict(env, **more), capture_output=True, text=True)
        assert p.returncode == code, (args, p.returncode, p.stdout[-1500:], p.stderr[-1500:])
        return p.stdout + p.stderr

    with tempfile.TemporaryDirectory() as t:
        out = os.path.join(t, 'packed')
        text = run(ROOT, 'pack', '--from', training_folder(os.path.join(t, 'training')), '--out', out, code=1)
        assert 'seed2/abl_A4: NOT TAKEN' in text and '5 of the 174 runs' in text, text
        names = sorted(W.asset_name(f, os.path.basename(p)) for f in PICK for p in W.glob.glob(os.path.join(t, 'training', 'somewhere', *f.split('/')[-3:], '*.pth')))
        assert sorted(os.listdir(out)) == names
        stale = torch.load(os.path.join(out, names[-1]), weights_only=True)
        assert {'ema', 'model'} <= set(stale) and stale['run'] == PICK[0], names

        assert '401' in run(ROOT, 'upload', out, code=1, GITHUB_TOKEN='wrong')
        GitHub.files[names[0]] = (b'half', 'starter')                                # a transfer that was cut off
        GitHub.files['descentnet_weights.zip'] = (b'z', 'uploaded')
        GitHub.rel = None
        assert 'ALL UPLOADED' in run(ROOT, 'upload', out)
        assert GitHub.rel['draft'] and sorted(GitHub.log) == names
        assert run(ROOT, 'upload', out).count('already there') == 4 and len(GitHub.log) == 4
        assert all(GitHub.files[n][0] == open(os.path.join(out, n), 'rb').read() for n in names)

        repo = os.path.join(t, 'repo')                                                # somebody else, after it is published
        for d in ('src', 'scripts', 'configs'):
            shutil.copytree(os.path.join(ROOT, d), os.path.join(repo, d), ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copytree(os.path.join(ROOT, 'release'), os.path.join(repo, 'release'), ignore=lambda d, n: [x for x in n if x in ('audit_out', 'runs', 'overlap')])
        assert 'not published' in run(repo, 'get', '--list', code=1)
        GitHub.rel['draft'] = False
        listing = run(repo, 'get', '--list')
        assert listing.count('  yes  ') == 4 + 4 and 'splits: weights of 1 of 45 runs' in listing, listing
        first = os.path.join(repo, PICK[1])
        os.makedirs(first)
        with open(os.path.join(first, 'abl_A4_best.pth.part'), 'wb') as fh:           # a download that was cut off
            fh.write(GitHub.files[next(n for n in names if 'runs_benchmark' in n)][0][:5000])
        text = run(repo, 'get', '--groups', 'splits,true_shape,stale_batchnorm,other_splits')
        assert '4 single runs' in text and '72 runs of this choice have no released weights' in text, text
        assert all(os.path.exists(os.path.join(repo, f, 'DONE')) for f in PICK)
        assert '0 single runs' in run(repo, 'get', '--groups', 'splits,true_shape,stale_batchnorm,other_splits')
        text = run(repo, 'check')
        assert text.count('loads, the run of the paper') == 4 and '4 weight files, all load' in text, text
        with open(os.path.join(ROOT, 'configs', 'paper_runs.csv'), newline='') as fh:
            assert not any('__' in r['folder'] for r in csv.DictReader(fh))
    server.shutdown()


if __name__ == '__main__':
    test_all()
    print('passed test_weights')
