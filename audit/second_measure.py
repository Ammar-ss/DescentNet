#!/usr/bin/env python3
"""second_measure.py: repeat the search for shared images with two other similarity measures.

    python3 second_measure.py

It reads the 64 x 64 thumbnails that step 6 of the audit left on this computer (thumbs.npz), so no image is read again.
Measures:
  corr    the thumbnail correlation of the paper (as a check, it must give the known numbers)
  phash   64-bit perceptual hash (8 x 8 lowest DCT terms of the 32 x 32 thumbnail against their median)
  embed   cosine of ImageNet ResNet-50 features of the thumbnails (needs torch and torchvision; left out if they
          are missing or the weights cannot be downloaded)
Each measure gets its thresholds in the same way, from JNU-IFM frames of different patients (videos recorded at least three
days apart): "twin" is the loosest value that no such pair reaches, "near-copy" the loosest value that at most 0.26% of
the frames reach, the rate of the correlation at r = 0.95.

Writes summary.csv, insplit_test.csv and dedup_test.csv to --out and packs them as second_measure.zip next to this script.
"""
import argparse, collections, csv, datetime as dt, glob, os, re, sys, time, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def split_file(name):
    """the split files, beside this script or in release/split of the repository"""
    for d in (HERE, os.path.join(HERE, '..', 'release', 'split')):
        if os.path.isfile(os.path.join(d, name)): return os.path.join(d, name)
    sys.exit(f'{name} not found: put it beside this script')


LABELLED = ['PSFHS', 'JNU-IFM', 'MFV-train', 'MFV-val', 'MFV-test', 'IUGC25-train-labelled', 'IUGC25-val', 'IUGC25-test']
RELEASE = {'PSFHS': 'PSFHS', 'JNU-IFM': 'JNU-IFM', 'MFV-train': 'MF-Video', 'MFV-val': 'MF-Video', 'MFV-test': 'MF-Video',
           'IUGC25-train-labelled': 'IUGC 2025', 'IUGC25-val': 'IUGC 2025', 'IUGC25-test': 'IUGC 2025'}
ROOTS = [('data/PSFHS_10969427/', 'PSFHS'), ('data/JNU_IFM_dataset/', 'JNU-IFM'), ('cache/mfv_frames_train/', 'MFV-train'),
         ('cache/mfv_frames_val/', 'MFV-val'), ('cache/mfv_frames_test/', 'MFV-test'),
         ('data/IUGC_Ultrasound_Dataset/Dataset/Training/Labeled cases/', 'IUGC25-train-labelled'),
         ('data/IUGC_Ultrasound_Dataset/Dataset/Validation/', 'IUGC25-val'), ('data/IUGC_Ultrasound_Dataset/Dataset/Testing/', 'IUGC25-test')]
WHEN = re.compile(r'(20\d{6})T(\d{6})')
FALSE_RATE = 0.0026


def say(*a): print(*a, flush=True)


def find_thumbs(given):
    if given:
        p = os.path.abspath(os.path.expanduser(given))
        if not os.path.isfile(p): sys.exit(f'{p} does not exist')
        return p
    c = []
    if os.environ.get('DESCENTNET_WORK'): c.append(os.path.join(os.environ['DESCENTNET_WORK'], 'out', 'step6', 'thumbs.npz'))
    c.append(os.path.expanduser('~/descentnet_work/out/step6/thumbs.npz'))
    for pat in ('~/*/out/step6/thumbs.npz', '~/*/*/out/step6/thumbs.npz', '~/*/*/*/out/step6/thumbs.npz', '~/leak_check/thumbs_labelled.npz', '~/*/leak_check/thumbs_labelled.npz'):
        c += sorted(glob.glob(os.path.expanduser(pat)), key=os.path.getmtime, reverse=True)
    for p in c:
        if os.path.isfile(p): return p
    sys.exit('thumbs.npz not found. Find it with:  find ~ -name thumbs.npz   and give it with  --thumbs PATH')


def phash_bits(T):
    """(n, 4096) thumbnails to (n, 64) of +1 and -1"""
    n = len(T); X = T.reshape(n, 32, 2, 32, 2).mean((2, 4)).astype(np.float64)
    k = np.arange(32); D = np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / 64)[:8]
    C = np.einsum('ui,nij,vj->nuv', D, X, D).reshape(n, 64)
    med = np.median(C[:, 1:], axis=1, keepdims=True)
    return np.where(C > med, 1.0, -1.0).astype(np.float32)


def embed(T, batch=64):
    import torch, torchvision
    w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
    net = torchvision.models.resnet50(weights=w); net.fc = torch.nn.Identity(); net.eval()
    dev = 'mps' if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    net.to(dev); say(f'  ResNet-50 on {dev}'); m = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(dev); s = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(dev)
    out = []; t = time.time()
    with torch.no_grad():
        for i in range(0, len(T), batch):
            x = torch.from_numpy(T[i:i + batch]).view(-1, 1, 64, 64).to(dev)
            lo, hi = x.amin((1, 2, 3), keepdim=True), x.amax((1, 2, 3), keepdim=True); x = (x - lo) / (hi - lo).clamp(min=1e-6)
            x = torch.nn.functional.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False).expand(-1, 3, -1, -1)
            f = net((x - m) / s).float().cpu().numpy(); out.append(f)
            if i and i % (batch * 40) == 0: say(f'  {i} of {len(T)} images, {time.time() - t:.0f} s')
    F = np.concatenate(out); F = F - F.mean(0, keepdims=True); return (F / np.linalg.norm(F, axis=1, keepdims=True)).astype(np.float32)


class Union:
    def __init__(s, n): s.p = list(range(n))
    def find(s, x):
        while s.p[x] != x: s.p[x] = s.p[s.p[x]]; x = s.p[x]
        return x
    def join(s, a, b):
        a, b = s.find(a), s.find(b)
        if a != b: s.p[a] = b


def closest(V, q, ref, step=1024):
    best, arg = np.empty(len(q), np.float32), np.empty(len(q), np.int64)
    for k in range(0, len(q), step):
        s = V[q[k:k + step]] @ V[ref].T; j = s.argmax(1); best[k:k + step] = s[np.arange(len(j)), j]; arg[k:k + step] = ref[j]
    return best, arg


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--thumbs'); ap.add_argument('--no-embed', action='store_true'); ap.add_argument('--out', default=os.path.join(HERE, 'out')); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); t0 = time.time(); p = find_thumbs(a.thumbs); say('thumbnails:', p)
    z = np.load(p, allow_pickle=True)
    rows = list(csv.DictReader(open(split_file('benchmark_split.csv'), newline='', encoding='utf-8')))
    ix, T = {}, []
    for n in LABELLED:
        if f'{n}__keys' not in z: sys.exit(f'{p} has no subset {n}')
        for k, v in zip(z[f'{n}__keys'], z[f'{n}__T'].astype(np.float32)): ix[(n, str(k))] = len(T); T.append(v.reshape(-1))
    T = np.stack(T); miss = [r for r in rows if (r['subset'], r['image']) not in ix]
    if miss: sys.exit(f'{len(miss)} images of the split have no thumbnail, first {miss[0]["subset"]} {miss[0]["image"]}')
    T = T[[ix[(r['subset'], r['image'])] for r in rows]]; n = len(rows); say(n, 'labelled images')
    pos = {(r['subset'], r['image']): i for i, r in enumerate(rows)}
    test = np.array([i for i, r in enumerate(rows) if r['split'] == 'test']); fit = np.array([i for i, r in enumerate(rows) if r['split'] != 'test'])
    et, ef, ids, lost = [], [], [], 0
    for r in csv.DictReader(open(split_file('paper_split.csv'), newline='', encoding='utf-8')):
        hit = next(((s, r['image'][len(root):]) for root, s in ROOTS if r['image'].startswith(root)), None); i = pos.get(hit)
        if i is None: lost += 1; continue
        if r['split'] == 'test': et.append(i); ids.append((r['id'], r['dataset']))
        elif r['split'] == 'train': ef.append(i)
    et, ef = np.array(et), np.array(ef); say(f'earlier split: {len(et)} test and {len(ef)} training images found, {lost} not found')
    tm = [WHEN.search(r['image']) for r in rows]; when = [dt.datetime.strptime(m.group(1) + m.group(2), '%Y%m%d%H%M%S') if m else None for m in tm]
    jnu = np.array([i for i, r in enumerate(rows) if r['subset'] == 'JNU-IFM' and when[i]]); mfv = np.array([i for i, r in enumerate(rows) if r['subset'] == 'MFV-train' and when[i]])
    day = np.array([(when[i].date() - dt.date(2000, 1, 1)).days for i in jnu]); gid = {g: k for k, g in enumerate(sorted({r['recording_group'] for r in rows}))}; grp = np.array([gid[r['recording_group']] for r in rows])
    V = {'corr': T, 'phash': phash_bits(T) / 8.0}
    if not a.no_embed:
        try: V['embed'] = embed(T)
        except Exception as e: say(f'  embedding left out: {type(e).__name__}: {str(e)[:160]}')
    summary, per, per2 = [], [dict(id=i, dataset=d) for i, d in ids], [dict(subset=rows[i]['subset'], image=rows[i]['image']) for i in test]
    for name, S in V.items():
        t = time.time(); d = np.empty(len(jnu), np.float32)
        for k in range(0, len(jnu), 1024):
            s = S[jnu[k:k + 1024]] @ S[jnu].T; s[np.abs(day[k:k + 1024, None] - day[None, :]) < 3] = -2; d[k:k + 1024] = s.max(1)
        eps = 1e-6; srt = np.sort(d)[::-1]; twin = float(srt[0]) + (1 / 32 if name == 'phash' else 1e-4); near = float(srt[int(FALSE_RATE * len(d))]) + (1 / 32 if name == 'phash' else 1e-4)
        if name == 'corr': twin, near = 0.99, 0.95
        row = {'measure': name, 'twin_threshold': round(twin, 4), 'near_threshold': round(near, 4), 'different_patients_at_twin': float((d >= twin - eps).mean()), 'different_patients_at_near': float((d >= near - eps).mean())}
        if name == 'phash': row.update(twin_bits=round((1 - twin) * 32), near_bits=round((1 - near) * 32))
        b, j = closest(S, et, ef)
        for q, (x, y) in enumerate(zip(b, j)): per[q].update({name: round(float(x), 5), name + '_image': rows[y]['image'], name + '_subset': rows[y]['subset']})
        row.update(insplit_twin=float((b >= twin - eps).mean()), insplit_near=float((b >= near - eps).mean()), insplit_twin_other_release=int(sum(x >= twin - eps and RELEASE[rows[y]['subset']] != RELEASE[rows[i]['subset']] for i, x, y in zip(et, b, j))))
        b, j = closest(S, test, fit)
        for q, (x, y) in enumerate(zip(b, j)): per2[q].update({name: round(float(x), 5), name + '_image': rows[y]['image'], name + '_subset': rows[y]['subset']})
        row.update(dedup_test_twin=int((b >= twin - eps).sum()), dedup_test_near=int((b >= near - eps).sum()))
        for tag, th in (('twin', twin), ('near', near)):
            b, j = closest(S, jnu, mfv); h = b >= th - eps; g = np.array([abs((when[x] - when[y]).total_seconds()) for x, y in zip(jnu, j)])
            row.update({f'time_{tag}_matches': int(h.sum()), f'time_{tag}_same': float((g[h] == 0).mean()) if h.any() else '', f'time_{tag}_over_1h': int((g[h] > 3600).sum())})
            U = Union(len(gid))
            for k in range(0, n, 1024):
                x, y = np.nonzero(S[k:k + 1024] @ S.T >= th - eps)
                for u, v in {(int(p_), int(q_)) for p_, q_ in zip(grp[x + k], grp[y]) if p_ < q_}: U.join(u, v)
            root = collections.defaultdict(list)
            for i in range(n): root[U.find(int(grp[i]))].append(i)
            row.update({f'groups_{tag}': len(root), f'largest_{tag}': max(map(len, root.values())), f'cross_release_images_{tag}': sum(len(v) for v in root.values() if len({RELEASE[rows[i]['subset']] for i in v}) > 1)})
        summary.append(row); say(f'{name}: done in {time.time() - t:.0f} s')
    def write(f, R):
        keys = list(dict.fromkeys(k for r in R for k in r))
        with open(os.path.join(a.out, f), 'w', newline='', encoding='utf-8') as fh: w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(R)
    write('summary.csv', summary); write('insplit_test.csv', per); write('dedup_test.csv', per2)
    for r in summary: say('\n' + '\n'.join(f'  {k}: {round(v, 4) if isinstance(v, float) else v}' for k, v in r.items()))
    c = summary[0]; say(f'\ncheck against the paper: twins {100 * c["insplit_twin"]:.1f}% (53.1), near-copies {100 * c["insplit_near"]:.1f}% (70.5), groups {c["groups_near"]} (774), largest {c["largest_near"]} (5970)')
    zp = os.path.join(HERE, 'second_measure.zip')
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as f: [f.write(os.path.join(a.out, x), 'second_measure/' + x) for x in ('summary.csv', 'insplit_test.csv', 'dedup_test.csv')]
    say(f'\nPACKED {zp} in {time.time() - t0:.0f} s')


if __name__ == '__main__': main()
