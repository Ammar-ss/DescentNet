#!/usr/bin/env python
"""Collect runs/seed*/<name>/metrics.json -> CSV tables + multi-seed headline.

    python scripts/aggregate.py --save-root ./runs
"""
import argparse, os, json, glob, csv, statistics as st

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--save-root', default=None)
    a = ap.parse_args()
    if a.save_root is None:
        from descentnet import config as C
        a.save_root = C.SAVE_ROOT
    out = os.path.join(a.save_root, 'aggregate'); os.makedirs(out, exist_ok=True)
    rows = []
    for fp in sorted(glob.glob(os.path.join(a.save_root, 'seed*', '*', 'metrics.json'))):
        parts = fp.split(os.sep); seed = parts[-3].replace('seed',''); name = parts[-2]
        try: m = json.load(open(fp))
        except Exception: continue
        r = {'experiment': name, 'seed': seed}
        r.update({k:v for k,v in m.items() if isinstance(v,(int,float,str))}); rows.append(r)
    if rows:
        keys = sorted({k for r in rows for k in r})
        with open(os.path.join(out,'results_by_experiment.csv'),'w',newline='') as f:
            w=csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    md=[float(r['test_dice_mean']) for r in rows if r['experiment']=='main' and 'test_dice_mean' in r]
    mm=[float(r['test_mre_mean']) for r in rows if r['experiment']=='main' and 'test_mre_mean' in r]
    head={}
    if md: head.update(dice_mean=st.mean(md), dice_std=st.pstdev(md) if len(md)>1 else 0.0, n_seeds=len(md))
    if mm: head.update(mre_mean=st.mean(mm), mre_std=st.pstdev(mm) if len(mm)>1 else 0.0)
    with open(os.path.join(out,'headline_multiseed.csv'),'w',newline='') as f:
        w=csv.writer(f); w.writerow(head.keys()); w.writerow(head.values())
    json.dump({'n':len(rows),'rows':rows,'headline':head}, open(os.path.join(out,'manifest.json'),'w'), indent=2, default=str)
    print(f"Aggregated {len(rows)} results -> {out}/"); print("headline:", head)

if __name__ == '__main__': main()
