#!/usr/bin/env python
"""scripts/get_data.py on small made-up zips and a local web server (nothing is downloaded from the real sites).

    python tests/test_get_data.py
"""
import hashlib
import http.server
import io
import os
import sys
import tempfile
import threading
import zipfile

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import get_data as G  # noqa: E402

SMALL = {'PSFHS': {'images': 2, 'masks': 2}, 'JNU-IFM': {'frames': 2, 'masks': 2},
         'MF-Video': {'train masks': 2, 'val masks': 1, 'test masks': 1},
         'IUGC 2025': {'labelled training': 1, 'unlabelled training': 2, 'validation': 1, 'test': 1}}


def make_zip(path, names, inside=None):
    with zipfile.ZipFile(path, 'w') as z:
        for n in names:
            z.writestr(n, b'x')
        for n, sub in (inside or {}).items():
            b = io.BytesIO()
            with zipfile.ZipFile(b, 'w') as y:
                for m in sub:
                    y.writestr(m, b'x')
            z.writestr(n, b.getvalue())


def zips(folder):
    make_zip(f'{folder}/PSFHS.zip', [f'PSFHS/{d}/{i}.mha' for d in ('image_mha', 'label_mha') for i in (1, 2)] + ['__MACOSX/PSFHS/._x'])
    make_zip(f'{folder}/JNU-IFM.zip', ['JNU-IFM/frame_label.csv'] + [f'JNU-IFM/image/v_{i}.png' for i in (1, 2)]
             + [f'JNU-IFM/enhance_mask/v_{i}_mask.png' for i in (1, 2)])
    make_zip(f'{folder}/DatasetV3.zip', ['DatasetV3/README.md'], {          # zips inside the zip, as cloud folders are packed
        'DatasetV3/train-1.zip': ['train/videos/a.avi', 'train/seg/a/mask/a_0_6.png', 'train/seg/a/mask/a_9_6.png', 'train/seg/a/mask_enhance/a_0_6.png'],
        'DatasetV3/val-1.zip': ['val/videos/b.avi', 'val/seg/b.png'], 'DatasetV3/test-1.zip': ['test/videos/c.avi', 'test/seg/c.png']})
    make_zip(f'{folder}/iugc.zip', ['Dataset/Training/Labeled cases/1.jpg', 'Dataset/Training/Unlabeled cases/a/1.png', 'Dataset/Training/Unlabeled cases/b/2.png',
                                    'Dataset/Validation/1.jpg', 'Dataset/Testing/1.jpg'])


def with_small(fn):
    def run():
        old, G.EXPECTED = G.EXPECTED, SMALL
        try:
            with tempfile.TemporaryDirectory() as t:
                fn(t)
        finally:
            G.EXPECTED = old
    run.__name__ = fn.__name__
    return run


@with_small
def test_unpack_and_layout(t):
    src, out = os.path.join(t, 'downloads'), os.path.join(t, 'data')
    os.makedirs(src)
    zips(src)
    assert G.main(['--files', src, '--out', out]) == 0
    for d in ('PSFHS_10969427/PSFHS/PSFHS/image_mha', 'JNU_IFM_dataset/enhance_mask', 'MF_Video/train/seg', 'IUGC_Ultrasound_Dataset/Dataset/Testing'):
        assert os.path.isdir(os.path.join(out, d)), d
    assert sorted(os.listdir(src)) == ['DatasetV3.zip', 'JNU-IFM.zip', 'PSFHS.zip', 'iugc.zip']      # your zips stay
    assert G.main(['--files', src, '--out', out]) == 0                                             # a second call changes nothing
    os.remove(os.path.join(out, 'JNU_IFM_dataset', 'image', 'v_1.png'))
    assert G.main(['--check', '--out', out]) == 1


@with_small
def test_kaggle_zip_is_asked_for(t):
    src, out, which = os.path.join(t, 'downloads'), os.path.join(t, 'data'), G.shutil.which
    os.makedirs(src)
    zips(src)
    os.rename(f'{src}/iugc.zip', f'{t}/archive.zip')
    G.shutil.which = lambda name: None
    try:
        assert G.main(['--files', src, '--out', out]) == 1               # everything but IUGC 2025
        assert G.main(['--files', src, '--out', out, '--iugc', f'{t}/archive.zip']) == 0
    finally:
        G.shutil.which = which


def test_nothing_outside_the_folder():
    with tempfile.TemporaryDirectory() as t:
        make_zip(f'{t}/bad.zip', ['../evil.txt', 'ok.txt'])
        G.unpack(f'{t}/bad.zip', f'{t}/out')
        assert os.listdir(f'{t}/out') == ['ok.txt'] and not os.path.exists(f'{t}/evil.txt')


def test_download_checks_md5():
    body = os.urandom(300000)

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            a = int((self.headers.get('Range') or 'bytes=0-')[6:].rstrip('-'))
            self.send_response(206 if a else 200)
            self.end_headers()
            self.wfile.write(body[a:])

        def log_message(self, *a):
            pass
    s = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    url, md5 = f'http://127.0.0.1:{s.server_port}/x', hashlib.md5(body).hexdigest()
    env = {k: os.environ.pop(k) for k in list(os.environ) if k.lower() in ('http_proxy', 'https_proxy', 'all_proxy')}
    try:
        with tempfile.TemporaryDirectory() as t:
            with open(f'{t}/f.part', 'wb') as fh:
                fh.write(body[:1000])                                     # a transfer that was cut off goes on
            assert open(G.fetch(url, f'{t}/f', md5, wait=0), 'rb').read() == body
            try:
                G.fetch(url, f'{t}/g', '0' * 32, tries=2, wait=0)
            except SystemExit:
                pass
            else:
                raise AssertionError('a wrong md5 was accepted')
            assert not os.path.exists(f'{t}/g')
    finally:
        os.environ.update(env)
        s.shutdown()


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('passed', name)
