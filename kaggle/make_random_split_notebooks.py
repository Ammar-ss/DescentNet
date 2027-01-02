#!/usr/bin/env python3
"""Write the Kaggle notebooks S1 and S2 of the random-split experiment (Finding 1).

    python kaggle/make_random_split_notebooks.py [OUT]

Each notebook downloads the code of the paper from the public repository at a fixed commit and writes the two scripts of this
experiment from plain cells, so that everything that runs can be read in the notebook. The only input is the dataset with the
releases (descentnet-data).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..'))
COMMIT = '780b5a3526f482a5b4a81c81c801723664671285'
BOOKS = {'S1': ('A4', 'A4, the plain convolutional network'), 'S2': ('nnunet', 'the nnU-Net-style network')}

TOP = '''# DescentNet, random-split experiment, notebook {nb}

**Question.** How much does a Dice score rise when copies of the test images, and other frames of the test patients, are in training?

**Method.** The 5,101 images of the MICCAI 2023 challenge are split three times. For each split, the same network ({label}) is trained twice, once with and once without such images. Both trainings have the same number of images, the same validation images and the same test images.

**Before you run it**

1. Accelerator: **GPU T4 x2**. Internet: **on**.
2. Add Input: your dataset **descentnet-data** and nothing else.
3. Save Version, **Save & Run All (Commit)**.
4. When it has finished, download **results_{nb}.zip** from the output.

If STATUS.md in the output says that runs are left, run the notebook again with the output of the first session as a second input.
'''

GET = '''import os, subprocess

REPO = 'https://github.com/Ammar-ss/DescentNet'
COMMIT = '{commit}'
CODE = '/tmp/DescentNet'

if not os.path.exists(f'{{CODE}}/src/descentnet/data.py'):
    os.makedirs(CODE, exist_ok=True)
    for args in (['init', '-q'], ['fetch', '-q', '--depth', '1', REPO, COMMIT], ['checkout', '-q', 'FETCH_HEAD']):
        r = subprocess.run(['git', *args], cwd=CODE, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError('The code could not be downloaded. Is Internet on in the notebook settings?\\n' + r.stderr)
print('code of the paper at commit', COMMIT[:7])
'''

RUN = '''import glob, subprocess, sys

p = subprocess.Popen([sys.executable, '/tmp/DescentNet/kaggle/run_random_split.py', '--notebook', '{nb}', '--net', '{net}'],
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end='', flush=True)
if p.wait():
    if glob.glob('/kaggle/working/random_split/runs/*/DONE'):      # keep the output of the runs that did finish
        print('\\nTHE SESSION ENDED WITH AN ERROR, see the lines above. The finished runs are in the output.')
    else:
        raise RuntimeError('The session stopped with an error, see the lines above.')
'''


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n').splitlines(keepends=True)}


def code(text):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': text.rstrip('\n').splitlines(keepends=True)}


def script(path):
    return code(f'%%writefile /tmp/DescentNet/{path}\n' + open(os.path.join(ROOT, path), encoding='utf-8').read())


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'notebooks')
    os.makedirs(out, exist_ok=True)
    for nb, (net, label) in BOOKS.items():
        cells = [md(TOP.format(nb=nb, label=label)),
                 md('## 1. Get the code of the paper\n\nThe networks, the augmentation, the loss and the scoring are those of the paper, taken from the public repository.'),
                 code(GET.format(commit=COMMIT)),
                 md('## 2. The experiment\n\nThis script draws the splits, trains one network and scores it.'),
                 script('scripts/random_split.py'),
                 md('## 3. The runner\n\nThis script finds the data, trains six runs on the two GPUs and stops before the time limit of Kaggle.'),
                 script('kaggle/run_random_split.py'),
                 md('## 4. Run it\n\nAfter about ten minutes the log should say `official test images with a duplicate in the official training images: 120`.'),
                 code(RUN.format(nb=nb, net=net))]
        for i, c in enumerate(cells):
            c['id'] = f'cell-{i}'
        path = os.path.join(out, f'{nb}.ipynb')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'cells': cells,
                       'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'},
                                    'kaggle': {'accelerator': 'nvidiaTeslaT4', 'isGpuEnabled': True, 'isInternetEnabled': True}},
                       'nbformat': 4, 'nbformat_minor': 5}, f, indent=1)
        print(f'{nb}.ipynb', os.path.getsize(path), 'bytes')


if __name__ == '__main__':
    main()
