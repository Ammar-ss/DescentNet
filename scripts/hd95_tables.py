#!/usr/bin/env python
"""HD95 tables from the evaluation results (no GPU, no model loading).

    python3 -I scripts/hd95_tables.py --runs runs --out tables_out

Reads <runs>/eval/summary.csv and summary_per_dataset.csv (written by scripts/evaluate.py).
The HD95 from every mask pixel (Finding 6 of the paper) is shown next to it as hd95_px_old. It comes from the column
hd95_all_px of the evaluation, or from <runs>/eval_before_patch/ if that folder exists.
Writes <out>/hd95_by_model.csv/.md and <out>/hd95_by_dataset.csv/.md.
"""
import argparse, csv, os, statistics as st

GROUPS = [('main', 'Test network'), ('abl_', 'Ablation'), ('seg_', 'Segmentation baseline'),
          ('joint_', 'Joint baseline')]


def group(m):
    for p, g in GROUPS:
        if m == p or m.startswith(p) or m.startswith(p + '@'): return g
    return None                                   # lmk_ models have no masks


def num(x):
    try:
        v = float(x); return v if v == v else None
    except (TypeError, ValueError):
        return None


def read(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def f(v, d=2):
    return '' if v is None else f'{v:.{d}f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='runs'); ap.add_argument('--out', default='tables_out')
    a = ap.parse_args()
    ev = os.path.join(a.runs, 'eval'); old = os.path.join(a.runs, 'eval_before_patch')
    summ = read(os.path.join(ev, 'summary.csv'))
    if not summ: raise SystemExit(f'{ev}/summary.csv not found - run scripts/evaluate.py first')
    old_hd = {r['model']: num(r.get('hd95_px_mean')) for r in read(os.path.join(old, 'summary.csv'))}
    old_hd = old_hd or {r['model']: num(r.get('hd95_all_px_mean')) for r in summ}
    os.makedirs(a.out, exist_ok=True)

    # ---- per model
    rows, by = [], {r['model']: r for r in summ}
    seeds = [by[m] for m in ('main', 'main@1', 'main@2') if m in by]
    if len(seeds) > 1:
        def ms(k):
            v = [num(r[k]) for r in seeds if num(r[k]) is not None]
            return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0) if v else (None, None)
        d, hp, hm = ms('dice_mean'), ms('hd95_px_mean'), ms('hd95_mm_mean')
        o = [old_hd.get(m) for m in ('main', 'main@1', 'main@2') if old_hd.get(m) is not None]
        rows.append({'model': f'main ({len(seeds)} seeds)', 'group': 'Test network', 'dice': d[0],
                     'hd95_px': hp[0], 'hd95_px_sd': hp[1], 'hd95_mm': hm[0], 'hd95_mm_sd': hm[1],
                     'hd95_px_old': st.mean(o) if o else None, 'n': seeds[0].get('n_seg')})
    for r in summ:
        m = r['model']; g = group(m)
        if g is None or m.startswith('main (') or num(r.get('dice_mean')) is None: continue
        rows.append({'model': m, 'group': g, 'dice': num(r['dice_mean']),
                     'hd95_px': num(r['hd95_px_mean']), 'hd95_px_sd': num(r['hd95_px_std']),
                     'hd95_mm': num(r['hd95_mm_mean']), 'hd95_mm_sd': num(r['hd95_mm_std']),
                     'hd95_px_old': old_hd.get(m), 'n': r.get('n_seg')})
    order = {g: i for i, (_, g) in enumerate(GROUPS)}
    rows.sort(key=lambda r: (order[r['group']], not r['model'].startswith('main ('),
                             r['hd95_px'] if r['hd95_px'] is not None else 1e9))
    has_old = any(r['hd95_px_old'] is not None for r in rows)
    keys = ['model', 'group', 'n', 'dice', 'hd95_px', 'hd95_px_sd', 'hd95_mm', 'hd95_mm_sd'] + (['hd95_px_old'] if has_old else [])
    with open(os.path.join(a.out, 'hd95_by_model.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    L = ['# HD95 by model', '', 'HD95 = 95th percentile of boundary-to-boundary distances (lower is better); '
         'mean +- SD over test images (for DescentNet: mean over seeds, SD over seeds). '
         'mm assumes 0.5 mm/px except PSFHS.', '',
         '| Model | Group | n | Dice | HD95 (px) | HD95 (mm) |' + (' Old HD95 (px) |' if has_old else ''),
         '|---|---|---|---|---|---|' + ('---|' if has_old else '')]
    for r in rows:
        L.append(f"| {r['model']} | {r['group']} | {r['n']} | {f(r['dice'], 4)} | {f(r['hd95_px'])} +- {f(r['hd95_px_sd'])} "
                 f"| {f(r['hd95_mm'])} +- {f(r['hd95_mm_sd'])} |" + (f" {f(r['hd95_px_old'])} |" if has_old else ''))
    open(os.path.join(a.out, 'hd95_by_model.md'), 'w').write('\n'.join(L) + '\n')

    # ---- per dataset
    pdr = [r for r in read(os.path.join(ev, 'summary_per_dataset.csv'))
           if group(r['model']) and num(r.get('hd95_px_mean')) is not None]
    dsets = sorted({r['dataset'] for r in pdr})
    tab = {}
    for r in pdr: tab.setdefault(r['model'], {})[r['dataset']] = (num(r['hd95_px_mean']), num(r['hd95_mm_mean']))
    models = sorted(tab, key=lambda m: (order[group(m)], m))
    with open(os.path.join(a.out, 'hd95_by_dataset.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['model'] + [f'{d}_hd95_{u}' for d in dsets for u in ('px', 'mm')])
        for m in models: w.writerow([m] + [f(tab[m].get(d, (None, None))[i]) for d in dsets for i in (0, 1)])
    L = ['# HD95 by dataset (px; mm in brackets)', '', '| Model | ' + ' | '.join(dsets) + ' |', '|---|' + '---|' * len(dsets)]
    for m in models:
        L.append(f'| {m} | ' + ' | '.join(f'{f(tab[m][d][0])} ({f(tab[m][d][1])})' if d in tab[m] else '' for d in dsets) + ' |')
    open(os.path.join(a.out, 'hd95_by_dataset.md'), 'w').write('\n'.join(L) + '\n')
    print(f'wrote {a.out}/hd95_by_model.csv/.md and hd95_by_dataset.csv/.md ({len(rows)} models, {len(dsets)} datasets)')


if __name__ == '__main__':
    main()
