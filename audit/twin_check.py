#!/usr/bin/env python3
"""Check the twin detector by eye: two raters label image pairs drawn at random from three correlation bands.

Step 1, make the labelling kit (on the computer that has the images):

    python3 -I twin_check.py make --pairs twins_exact.csv --roots ~/descentnet_work ~/DescentNet --out ~/twin_check

Step 2, each rater opens ~/twin_check/labelling.html in a browser, labels every pair and clicks "Download CSV".
They should not look at key.csv or talk about the pairs until both are done.

Step 3, score the two label files:

    python3 -I twin_check.py score --kit ~/twin_check rater_A.csv rater_B.csv

and, after the two raters have settled their disagreements together, the agreed labels:

    python3 -I twin_check.py score --kit ~/twin_check rater_A.csv rater_B.csv --consensus agreed.csv

One rater can also label the pairs twice, a day or more apart, in a new order the second time (intra-rater agreement):

    python3 -I twin_check.py reshuffle --kit ~/twin_check
    (label labelling_round2.html with other initials, e.g. AB2)
    python3 -I twin_check.py score --kit ~/twin_check rater_AB.csv rater_AB2.csv --same-rater

Pairs come from twins_exact.csv (release/overlap/ or release/audit_out/step4/ of the repository): every test image and
its closest training image, with their thumbnail correlation r. Bands (lower bound included, upper excluded):
    below   0.90 <= r < 0.95   just under the near-copy threshold
    near    0.95 <= r < 0.99   near-copies, merged into one group by the split
    twin    r >= 0.99          twins
The image paths in twins_exact.csv start with data/ or cache/. Each --roots folder is tried as the folder that holds
them, and a file not found that way is looked up by its file name under the roots.

Labels:
    S  same image: the same frame, possibly re-encoded, resized, cropped, brightened or with marks added
    N  same scene, different frame: the same recording a moment apart (the anatomy or the probe has moved a little)
    D  different: another scene, patient or view

Needs numpy and Pillow, and SimpleITK for the PSFHS .mha images (pip install SimpleITK).
"""
import argparse
import csv
import html
import json
import os
import random
import sys

BANDS = [('twin', 0.99, 9.0), ('near', 0.95, 0.99), ('below', 0.90, 0.95)]
LABELS = {'S': 'Same image', 'N': 'Same scene, different frame', 'D': 'Different'}
HEIGHT, GAP = 300, 16


# ------------------------------------------------------------------------------------------------ images
def index_by_name(roots):
    idx = {}
    for r in roots:
        for dp, dns, fns in os.walk(r):
            dns[:] = [d for d in dns if not d.startswith('.') and d != '__MACOSX']
            for f in fns:
                idx.setdefault(f, []).append(os.path.join(dp, f))
    return idx


def _common_tail(a, b):
    x, y = a.replace('\\', '/').split('/')[::-1], b.replace('\\', '/').split('/')[::-1]
    n = 0
    while n < min(len(x), len(y)) and x[n] == y[n]:
        n += 1
    return n


def resolve(rel, roots, idx_holder):
    """the file at root/rel for one of the roots, else the file of the same name whose path ends most like rel; None
    when nothing matches or two files match equally well (a wrong image is worse than a skipped pair)"""
    for r in roots:
        p = os.path.join(r, rel)
        if os.path.isfile(p):
            return p
    if idx_holder[0] is None:
        print('  building a file-name index of the roots (once)...', flush=True)
        idx_holder[0] = index_by_name(roots)
    cands = sorted(set(idx_holder[0].get(os.path.basename(rel), [])))
    if not cands:
        return None
    score = sorted(((_common_tail(c, rel), c) for c in cands), reverse=True)
    if len(score) > 1 and score[0][0] == score[1][0]:
        return None
    return score[0][1]


def load_grey(path):
    """greyscale uint8 array of an image file, for display only"""
    import numpy as np
    if path.lower().endswith(('.mha', '.mhd', '.nii', '.nii.gz', '.nrrd')):
        try:
            import SimpleITK as sitk
        except ImportError:
            raise RuntimeError('SimpleITK is needed for ' + os.path.basename(path) + ' (pip install SimpleITK)')
        a = sitk.GetArrayFromImage(sitk.ReadImage(path)).astype(np.float32)
    else:
        from PIL import Image
        with Image.open(path) as im:
            a = np.asarray(im.convert('RGB') if im.mode not in ('L', 'I', 'I;16', 'F') else im, dtype=np.float32)
    a = np.squeeze(a)
    if a.ndim == 3 and a.shape[0] in (1, 3, 4) and a.shape[-1] not in (1, 3, 4):
        a = np.moveaxis(a, 0, -1)
    if a.ndim == 3:
        a = a[..., :3].mean(-1)
    if a.ndim != 2:
        raise RuntimeError(f'unexpected image shape {a.shape} in {path}')
    lo, hi = np.percentile(a, 0.5), np.percentile(a, 99.5)
    a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255
    return a.astype(np.uint8)


def side_by_side(a, b, out):
    import numpy as np
    from PIL import Image

    def fit(x):
        im = Image.fromarray(x)
        w = max(1, round(im.width * HEIGHT / im.height))
        return np.asarray(im.resize((w, HEIGHT), Image.BILINEAR))
    a, b = fit(a), fit(b)
    canvas = np.full((HEIGHT, a.shape[1] + GAP + b.shape[1]), 255, np.uint8)
    canvas[:, :a.shape[1]] = a
    canvas[:, a.shape[1] + GAP:] = b
    Image.fromarray(canvas).save(out)


# ------------------------------------------------------------------------------------------------ make
def band_of(r):
    for name, lo, hi in BANDS:
        if lo <= r < hi:
            return name
    return None


def make(a):
    rows = list(csv.DictReader(open(a.pairs, newline='')))
    need = {'image', 'train_image', 'best_corr'}
    if not rows or not need <= set(rows[0]):
        sys.exit(f'{a.pairs} lacks the columns {sorted(need)}')
    roots = [os.path.abspath(os.path.expanduser(r)) for r in a.roots]
    for r in roots:
        if not os.path.isdir(r):
            print(f'note: root {r} does not exist')
    seen, cand = set(), {n: [] for n, _, _ in BANDS}
    for r in rows:
        if not r['train_image'] or not r['best_corr']:
            continue
        key = tuple(sorted((r['image'], r['train_image'])))
        if key in seen:
            continue
        seen.add(key)
        b = band_of(float(r['best_corr']))
        if b:
            cand[b].append(r)
    rng = random.Random(a.seed)
    os.makedirs(os.path.join(a.out, 'pairs'), exist_ok=True)
    idx, chosen, missing = [None], [], []
    for name, lo, hi in BANDS:
        pool = sorted(cand[name], key=lambda r: (r['image'], r['train_image']))
        rng.shuffle(pool)
        got = 0
        for r in pool:
            if got >= a.per_band:
                break
            p1, p2 = resolve(r['image'], roots, idx), resolve(r['train_image'], roots, idx)
            if not p1 or not p2:
                missing.append(dict(band=name, image=r['image'], train_image=r['train_image'],
                                    problem='file not found: ' + ', '.join(x for x, p in ((r['image'], p1),
                                                                                         (r['train_image'], p2)) if not p)))
                continue
            try:
                g1, g2 = load_grey(p1), load_grey(p2)
            except Exception as e:  # noqa: BLE001  (one unreadable file must not stop the kit)
                missing.append(dict(band=name, image=r['image'], train_image=r['train_image'], problem=str(e)))
                continue
            chosen.append(dict(row=r, band=name, g=(g1, g2), paths=(p1, p2)))
            got += 1
        print(f'{name:5s} band: {got} pairs (of {len(pool)} candidates)')
        if got < a.per_band:
            print(f'  only {got} of {a.per_band} wanted pairs could be made in the {name} band')
    if missing and len(missing) > 3 * len(chosen):
        print('most files were not found: check --roots (the folder that holds data/ and cache/)')
    rng.shuffle(chosen)
    key_rows = []
    for i, c in enumerate(chosen, 1):
        pid = f'P{i:03d}'
        swap = rng.random() < 0.5
        g = c['g'][::-1] if swap else c['g']
        rel = (c['row']['train_image'], c['row']['image']) if swap else (c['row']['image'], c['row']['train_image'])
        side_by_side(g[0], g[1], os.path.join(a.out, 'pairs', pid + '.png'))
        key_rows.append(dict(pair=pid, band=c['band'], r=c['row']['best_corr'], left=rel[0], right=rel[1],
                             test_image=c['row']['image'], test_set=c['row'].get('set', ''),
                             test_dataset=c['row'].get('dataset', ''), train_image=c['row']['train_image'],
                             train_dataset=c['row'].get('train_dataset', '')))
    with open(os.path.join(a.out, 'key.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(key_rows[0]) if key_rows else ['pair'])
        w.writeheader()
        w.writerows(key_rows)
    with open(os.path.join(a.out, 'missing.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['band', 'image', 'train_image', 'problem'])
        w.writeheader()
        w.writerows(missing)
    write_html(os.path.join(a.out, 'labelling.html'), [k['pair'] for k in key_rows])
    with open(os.path.join(a.out, 'README.txt'), 'w') as f:
        f.write(__doc__)
    print(f'{len(key_rows)} pairs written to {a.out} ({len(missing)} skipped, see missing.csv)')
    print(f'open {os.path.join(a.out, "labelling.html")} in a browser. Raters must not open key.csv.')


def reshuffle(a):
    """a second labelling page with the same pairs in a new order, for a second round by the same rater"""
    key = list(csv.DictReader(open(os.path.join(a.kit, 'key.csv'), newline='')))
    pairs = [k['pair'] for k in key]
    random.Random(a.seed).shuffle(pairs)
    out = os.path.join(a.kit, 'labelling_round2.html')
    write_html(out, pairs)
    print(f'{len(pairs)} pairs in a new order written to {out}. Label it a day or more after the first round, with '
          'other initials (for example AB2), and do not look at the first round\'s labels.')


def write_html(path, pairs):
    opts = ''.join(f'<label><input type="radio" name="__P__" value="{k}"> {k} {html.escape(v)}</label>'
                   for k, v in LABELS.items())
    items = '\n'.join(
        f'<div class="pair" id="{p}"><div class="head"><b>{p}</b>'
        f'<span class="opts">{opts.replace("__P__", p)}</span>'
        f'<input class="note" data-pair="{p}" placeholder="note (optional)"></div>'
        f'<img src="pairs/{p}.png" alt="{p}" loading="lazy"></div>' for p in pairs)
    doc = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Twin check</title>
<style>
body{{font:14px/1.4 -apple-system,Helvetica,Arial,sans-serif;margin:0;background:#f4f4f4;color:#111}}
.bar{{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:10px 16px;z-index:2}}
.pair{{background:#fff;margin:14px 16px;padding:10px;border:1px solid #ddd}}
.pair.done{{border-left:6px solid #2a7}} .head{{margin-bottom:6px}} .opts label{{margin-left:14px}}
.note{{margin-left:14px;width:260px}} img{{max-width:100%;display:block;background:#000}}
button{{font-size:14px;padding:4px 12px}}
</style></head><body>
<div class="bar">Rater: <input id="rater" placeholder="your initials" size="8">
<span id="count"></span> &nbsp; <button id="dl">Download CSV</button>
<div><b>S</b> same frame, even if re-encoded, resized, cropped, brightened or marked. <b>N</b> same recording, a
different moment (anatomy or probe moved). <b>D</b> another scene, patient or view. Judge each pair on its own.</div></div>
{items}
<script>
const pairs = {json.dumps(pairs)};
function store() {{ try {{ return window.localStorage; }} catch (e) {{ return null; }} }}
function key() {{ return 'twincheck_' + (document.getElementById('rater').value || 'anon'); }}
function collect() {{
  const out = {{}};
  for (const p of pairs) {{
    const c = document.querySelector('input[name="' + p + '"]:checked');
    const n = document.querySelector('.note[data-pair="' + p + '"]');
    out[p] = {{label: c ? c.value : '', note: n ? n.value : ''}};
  }}
  return out;
}}
function refresh() {{
  const d = collect(); let k = 0;
  for (const p of pairs) {{ const ok = d[p].label !== ''; k += ok; document.getElementById(p).classList.toggle('done', ok); }}
  document.getElementById('count').textContent = k + ' of ' + pairs.length + ' labelled';
  const s = store(); if (s) {{ try {{ s.setItem(key(), JSON.stringify(d)); }} catch (e) {{}} }}
}}
function restore() {{
  const s = store(); if (!s) return; let d = null;
  try {{ d = JSON.parse(s.getItem(key()) || 'null'); }} catch (e) {{ d = null; }}
  if (!d) return;
  for (const p of pairs) {{
    if (!d[p]) continue;
    const c = document.querySelector('input[name="' + p + '"][value="' + d[p].label + '"]'); if (c) c.checked = true;
    const n = document.querySelector('.note[data-pair="' + p + '"]'); if (n) n.value = d[p].note || '';
  }}
  refresh();
}}
document.addEventListener('change', refresh);
document.addEventListener('input', e => {{ if (e.target.classList.contains('note')) refresh(); }});
document.getElementById('rater').addEventListener('change', restore);
document.getElementById('dl').addEventListener('click', () => {{
  const r = document.getElementById('rater').value.trim();
  if (!r) {{ document.getElementById('count').textContent = 'enter your initials first'; return; }}
  const d = collect(); const left = pairs.filter(p => !d[p].label).length;
  if (left) {{ document.getElementById('count').textContent = left + ' pairs still unlabelled'; return; }}
  const q = s => '"' + String(s).replace(/"/g, '""') + '"';
  const lines = ['pair,label,note,rater'].concat(pairs.map(p => [p, d[p].label, q(d[p].note), q(r)].join(',')));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([lines.join('\\n') + '\\n'], {{type: 'text/csv'}}));
  a.download = 'rater_' + r.replace(/[^A-Za-z0-9_-]/g, '') + '.csv';
  document.body.appendChild(a); a.click(); a.remove();
}});
refresh();
</script></body></html>
"""
    with open(path, 'w') as f:
        f.write(doc)


# ------------------------------------------------------------------------------------------------ score
def read_labels(path, pairs):
    out = {}
    for r in csv.DictReader(open(path, newline='')):
        lab = (r.get('label') or '').strip().upper()
        if r.get('pair') in pairs:
            if lab not in LABELS:
                sys.exit(f'{path}: pair {r["pair"]} has label "{lab}", expected one of {"/".join(LABELS)}')
            out[r['pair']] = lab
    miss = sorted(set(pairs) - set(out))
    if miss:
        sys.exit(f'{path}: {len(miss)} pairs have no label, e.g. {", ".join(miss[:5])}')
    return out


def kappa(x, y, cats):
    n = len(x)
    if n == 0:
        return float('nan')
    po = sum(a == b for a, b in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return float('nan') if pe >= 1 else (po - pe) / (1 - pe)


def score(a):
    key = list(csv.DictReader(open(os.path.join(a.kit, 'key.csv'), newline='')))
    pairs = [k['pair'] for k in key]
    A, Bl = read_labels(a.rater_a, pairs), read_labels(a.rater_b, pairs)
    C = read_labels(a.consensus, pairs) if a.consensus else None
    res, dis = [], []
    for name, lo, hi in BANDS + [('all', None, None)]:
        ks = [k for k in key if name == 'all' or k['band'] == name]
        if not ks:
            continue
        x = [A[k['pair']] for k in ks]
        y = [Bl[k['pair']] for k in ks]
        bx, by = ['S' if v == 'S' else 'X' for v in x], ['S' if v == 'S' else 'X' for v in y]
        row = dict(band=name, r_range=('all' if lo is None else (f'>= {lo}' if hi > 1 else f'{lo} to {hi}')), n=len(ks),
                   A_same=x.count('S'), B_same=y.count('S'), both_same=sum(p == q == 'S' for p, q in zip(x, y)),
                   A_scene=x.count('N'), B_scene=y.count('N'),
                   agreement=round(sum(p == q for p, q in zip(x, y)) / len(ks), 3),
                   kappa_3=round(kappa(x, y, list(LABELS)), 3), kappa_same=round(kappa(bx, by, ['S', 'X']), 3))
        if C is not None:
            z = [C[k['pair']] for k in ks]
            row.update(agreed_same=z.count('S'), agreed_scene=z.count('N'), agreed_different=z.count('D'))
        res.append(row)
    for k in key:
        if A[k['pair']] != Bl[k['pair']]:
            dis.append(dict(pair=k['pair'], band=k['band'], r=k['r'], rater_A=A[k['pair']], rater_B=Bl[k['pair']]))
    out = os.path.join(a.kit, 'scores.csv')
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)
    with open(os.path.join(a.kit, 'disagreements.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['pair', 'band', 'r', 'rater_A', 'rater_B'])
        w.writeheader()
        w.writerows(dis)
    cols = list(res[0])
    print(' | '.join(cols))
    for r in res:
        print(' | '.join(str(r[c]) for c in cols))
    print(f'\n{len(dis)} disagreements written to disagreements.csv; table in scores.csv')
    by = {r['band']: r for r in res}
    if all(b in by for b in ('twin', 'near', 'below')):
        t, n_, b_ = by['twin'], by['near'], by['below']
        if C is not None:
            same, scene = 'agreed_same', 'agreed_scene'
            how = 'after settling the differences between the two rounds' if a.same_rater else \
                'after settling their disagreements'
        else:
            same, scene, how = 'both_same', None, 'in both rounds' if a.same_rater else 'both of them'
        sc = (f', and {t[scene]}, {n_[scene]} and {b_[scene]} to be the same scene a moment apart' if scene else '')
        who = ('one author labelled ' if a.same_rater else 'two authors inspected ')
        when = (' twice, at least a day apart and in a new order the second time,' if a.same_rater else '')
        kap = ('intra-rater' if a.same_rater else 'Cohen\'s')
        print('\nFor the paper (Audit checks): ' + who +
              f'{t["n"]}, {n_["n"]} and {b_["n"]} pairs drawn at random at $r \\ge 0.99$, $0.95 \\le r < 0.99$ and '
              f'$0.90 \\le r < 0.95${when} and judged {t[same]}, {n_[same]} and {b_[same]} of them to be the same image'
              f'{sc} ({how}, {kap} $\\kappa = {by["all"]["kappa_3"]:.2f}$ over the three labels'
              + (' before settling).' if C is not None else ').'))
        print('Kappa within one band is unstable when nearly every pair gets the same label; quote the overall value.')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('make', help='build the labelling kit')
    m.add_argument('--pairs', required=True, help='twins_exact.csv')
    m.add_argument('--roots', nargs='+', required=True, help='folders that hold data/ and cache/ (or the image files)')
    m.add_argument('--out', default='twin_check')
    m.add_argument('--per-band', type=int, default=40)
    m.add_argument('--seed', type=int, default=7)
    s = sub.add_parser('score', help='score two raters')
    s.add_argument('--kit', required=True, help='the folder made by "make"')
    s.add_argument('rater_a')
    s.add_argument('rater_b')
    s.add_argument('--consensus', default=None, help='labels agreed by both raters after discussion')
    s.add_argument('--same-rater', action='store_true', help='the two files are two rounds of the same rater')
    r = sub.add_parser('reshuffle', help='a second labelling page, same pairs in a new order')
    r.add_argument('--kit', required=True)
    r.add_argument('--seed', type=int, default=2)
    a = ap.parse_args(argv)
    if a.cmd == 'make':
        a.out = os.path.abspath(os.path.expanduser(a.out))
        make(a)
    elif a.cmd == 'reshuffle':
        a.kit = os.path.abspath(os.path.expanduser(a.kit))
        reshuffle(a)
    else:
        a.kit = os.path.abspath(os.path.expanduser(a.kit))
        score(a)


if __name__ == '__main__':
    main()
