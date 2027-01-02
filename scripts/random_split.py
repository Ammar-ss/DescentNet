#!/usr/bin/env python3
"""How much do copies and shared patients raise a score on the MICCAI 2023 challenge images? (Finding 1)

Published methods often split the 5,101 images of this challenge at random by image, so that other images of a test patient
stay in training. This script trains the same network twice, with and without them, and scores both on the same test images.

  prepare   read the 5,101 images once (3,743 JNU-IFM frames that show both structures and the 1,358 images of PSFHS), link
            them to groups (near-copies at r >= 0.95 or one JNU-IFM patient), draw three splits and compare the masks of
            images that two releases share
  train     train one network on one side of one draw and score it: --net A4|nnunet --side random|grouped --draw 1|2|3
  table     mean scores of the finished runs

One draw: 45% of the images, taken as whole groups and per release, are the tested groups. 40% of their images are the test
images T and the other 60% are R. Of the remaining groups, 8% of all images are the validation images V, and the rest is O.
  random    trains on R and as many random images of O as are needed
  grouped   trains on images of O only, of which none is a near-copy of an image of T
Both sides have the same number of training images, the same validation images, the same test images and the same seed.

The networks, the augmentation, the loss, the optimiser and the scoring (flip averaging, averaged weights, HD95 on outlines)
are those of the paper. The one difference is the output, which has one channel for the symphysis and one for the head, so
that every structure gets its own Dice, as published methods report it.
"""
import argparse
import copy
import csv
import gzip
import json
import math
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.environ.setdefault('DESCENTNET_SSM', 'torch')          # neither network has a Mamba layer

import numpy as np  # noqa: E402

DRAWS, SEED = (1, 2, 3), {1: 42, 2: 1, 3: 2}              # each draw has its own split and its own training seed
SIDES, NETS = ('random', 'grouped'), ('A4', 'nnunet')
SHARE_GROUPS, SHARE_TEST, SHARE_VAL = 0.45, 0.40, 0.08
NEAR, DUP = 0.95, 0.99


def stem(p):
    return os.path.splitext(os.path.basename(str(p).replace('\\', '/')))[0]


def rows_of(path):
    op = gzip.open if path.endswith('.gz') else open
    with op(path, 'rt', newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------------------ images
def label_map(path, size=256):
    """0 background, 1 symphysis, 2 head on the size x size grid, from a release's own label file"""
    from PIL import Image
    if path.lower().endswith('.mha'):
        import SimpleITK as sitk
        a = sitk.GetArrayFromImage(sitk.ReadImage(path))
        if a.ndim == 3:
            a = a[a.shape[0] // 2]
        ps, fh = a == 1, a == 2
    else:
        a = np.asarray(Image.open(path))
        if a.ndim == 3 and np.array_equal(a[..., 0], a[..., 1]):
            a = a[..., 0]
        if a.ndim == 3:                                    # red symphysis, green head
            ps, fh = (a[..., 0] > 127) & (a[..., 1] < 128), a[..., 1] > 127
        else:                                              # 7 symphysis, 8 head
            ps, fh = a == 7, a == 8
    m = np.zeros(ps.shape, np.uint8)
    m[ps], m[fh] = 1, 2
    return np.asarray(Image.fromarray(m).resize((size, size), Image.NEAREST))


def grey(path):
    """the full picture as float32, read as audit/dataset_overlap_audit.py reads it"""
    if path.lower().endswith('.mha'):
        import SimpleITK as sitk
        a = sitk.GetArrayFromImage(sitk.ReadImage(path)).astype(np.float32)
        while a.ndim > 2:
            a = a[a.shape[0] // 2]
        return a
    from PIL import Image
    return np.asarray(Image.open(path).convert('L'), dtype=np.float32)


def read_one(job):
    import cv2
    from descentnet.data import DNDataset
    img, seg = job
    x = DNDataset([], augment=False, shape='')._load_img(img)                     # what every network of the paper was given
    t = cv2.resize(grey(img), (64, 64), interpolation=cv2.INTER_AREA).ravel().astype(np.float32)
    t -= t.mean()
    return np.round(x * 255).astype(np.uint8), label_map(seg), t / max(float(np.linalg.norm(t)), 1e-6)


def challenge_files(jnu, psfhs, split_file=None):
    """(name, release, image, mask) of the 5,101 images, JNU-IFM frames of class 6 first, then PSFHS by number"""
    from descentnet.data import find_jnuifm_root, find_psfhs_root
    j, p = find_jnuifm_root(jnu), find_psfhs_root(psfhs)
    out = []
    for r in rows_of(os.path.join(j, 'frame_label.csv')):
        if int(float(r['frame_label'])) == 6:
            n = f"{r['video_name']}_{int(float(r['frame_id']))}"
            out.append((n, 'JNU-IFM', os.path.join(j, 'image', n + '.png'), os.path.join(j, 'enhance_mask', n + '_mask.png')))
    out.sort()
    names = sorted(f for f in os.listdir(os.path.join(p, 'image_mha')) if f.endswith('.mha'))
    out += [(stem(f), 'PSFHS', os.path.join(p, 'image_mha', f), os.path.join(p, 'label_mha', f)) for f in names]
    gone = [x for x in out if not (os.path.exists(x[2]) and os.path.exists(x[3]))]
    if gone:
        raise SystemExit(f'{len(gone)} images or masks are missing, for example {gone[0][2]}')
    return out


# ------------------------------------------------------------------------------------------------------------ groups and draws
def group_images(R, names, release, patient):
    """one group number per image: linked by a near-copy or by the patient of a JNU-IFM frame"""
    par = list(range(len(names)))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    first = {}
    for i, n in enumerate(names):
        if release[i] == 'JNU-IFM':
            q = patient[n.rsplit('_', 1)[0]]
            par[find(i)] = find(first.setdefault(q, i))
    for i, j in zip(*np.where(np.triu(R >= NEAR, 1))):
        par[find(int(i))] = find(int(j))
    roots = [find(i) for i in range(len(names))]
    number = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return np.array([number[r] for r in roots])


def take_groups(order, group, release, share):
    """whole groups, in the given order, until each release has about `share` of its images"""
    want = {r: share * (release == r).sum() for r in np.unique(release)}
    have = dict.fromkeys(want, 0)
    chosen = []
    for g in order:
        k = group == g
        add = {r: int((k & (release == r)).sum()) for r in want}
        if all(have[r] + add[r] <= want[r] * 1.03 + 1 for r in want if add[r]):
            chosen.append(g)
            for r in want:
                have[r] += add[r]
    return np.isin(group, chosen)


def draw_split(draw, R, group, release):
    """{'test', 'val', 'random', 'grouped'}: image numbers of one draw"""
    rng = np.random.default_rng(1000 + draw)
    n = len(group)
    tested = take_groups(rng.permutation(np.unique(group)), group, release, SHARE_GROUPS)
    test = np.zeros(n, bool)
    for r in np.unique(release):
        k = np.where(tested & (release == r))[0]
        test[rng.choice(k, int(round(SHARE_TEST * len(k))), replace=False)] = True
    rest = tested & ~test
    others = ~tested
    val = np.zeros(n, bool)
    val[others] = take_groups(rng.permutation(np.unique(group[others])), group[others], release[others], SHARE_VAL / (1 - SHARE_GROUPS))
    pool = np.where(others & ~val)[0]
    assert not (R[np.ix_(pool, np.where(test)[0])] >= NEAR).any(), 'a near-copy of a test image is on the grouped side'
    assert not (R[np.ix_(np.where(val)[0], np.where(test)[0])] >= NEAR).any(), 'a near-copy of a test image is in validation'
    extra = rng.choice(pool, len(pool) - int(rest.sum()), replace=False)
    return {'test': np.where(test)[0], 'val': np.where(val)[0], 'grouped': pool, 'random': np.sort(np.concatenate([np.where(rest)[0], extra]))}


def dice(a, b):
    s = int(a.sum()) + int(b.sum())
    return 2 * int((a & b).sum()) / s if s else float('nan')


def mfvideo_pairs():
    """(MF-Video image, JNU-IFM image, correlation) of the duplicates that the audit found between videos of the same time"""
    out = []
    for r in rows_of(os.path.join(ROOT, 'release', 'overlap', 'image_matches.csv.gz')):
        if r['dataset'].startswith('MFV') and r['other dataset'] == 'JNU-IFM' and float(r['correlation']) >= DUP:
            a, b = stem(r['image']), stem(r['closest image there'])
            if a[:15] == b[:15]:                              # the name starts with the time of the recording
                out.append((a, b, float(r['correlation'])))
    return out


def mask_pairs(M, names, release, R, mf_root):
    """Dice between the masks that two releases give for one image"""
    out = []
    ix = {n: i for i, n in enumerate(names)}
    j, p = np.where(release == 'JNU-IFM')[0], np.where(release == 'PSFHS')[0]
    C = R[np.ix_(p, j)]
    for a, b, r in zip(p, j[C.argmax(1)], C.max(1)):
        if r >= DUP:
            out.append(('PSFHS', names[a], names[b], float(r), M[a], M[b]))
    if mf_root:
        from descentnet.data import MFVideoDataset
        masks = {}
        for d, _, files in os.walk(mf_root, followlinks=True):
            if os.path.basename(d) == 'mask':
                v = os.path.basename(os.path.dirname(d))
                for f in files:
                    fi = MFVideoDataset._parse_fi_from_mask(f, v)
                    if fi is not None:
                        masks[f'{v}_{fi:06d}'] = os.path.join(d, f)
        miss = 0
        for mf, jn, c in mfvideo_pairs():
            q, i = masks.get(mf), ix.get(jn)
            if i is None:
                continue
            if q is None:
                miss += 1
                continue
            out.append(('MF-Video', mf, names[i], c, label_map(q), M[i]))
        print(f'MF-Video masks found: {len(masks)}, pairs without a mask file: {miss}')
    rows = []
    for rel, a, b, r, x, y in out:
        rows.append(dict(release=rel, image=a, jnu_ifm_image=b, correlation=f'{r:.4f}', dice_symphysis=round(dice(x == 1, y == 1), 5),
                         dice_head=round(dice(x == 2, y == 2), 5), dice_both=round(dice(x > 0, y > 0), 5)))
    return rows


def prepare(a):
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    files = challenge_files(a.jnu, a.psfhs)
    names, release = [f[0] for f in files], np.array([f[1] for f in files])
    print(f'{(release == "JNU-IFM").sum()} JNU-IFM frames with both structures and {(release == "PSFHS").sum()} PSFHS images')
    if not a.any_size and ((release == 'JNU-IFM').sum(), (release == 'PSFHS').sum()) != (3743, 1358):
        raise SystemExit('expected 3,743 and 1,358 images: check that both releases are complete')
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        got = list(ex.map(read_one, [(f[2], f[3]) for f in files], chunksize=16))
    X, M, T = (np.stack([g[k] for g in got]) for k in range(3))
    np.savez(os.path.join(a.cache or a.out, 'images.npz'), X=X, M=M)
    lacking = [names[i] for i in range(len(names)) if not ((M[i] == 1).any() and (M[i] == 2).any())]
    print(f'read in {time.time() - t0:.0f} s; images without a symphysis or without a head in the label: {len(lacking)} {lacking[:5]}')
    if len(lacking) > 0.02 * len(names):
        raise SystemExit('too many labels lack a structure: the label values were not read correctly')
    R = T @ T.T
    np.fill_diagonal(R, -1)
    # the official test images with a duplicate in the official training images, as in Table 9 (120 of 1,101)
    known = os.path.join(ROOT, 'release', 'challenge', 'test_images.csv')
    if os.path.exists(known) and not a.any_size:
        num = np.array([0 if r == 'JNU-IFM' else int(n) for n, r in zip(names, release)])
        d = (R[np.ix_(np.where(num > 4000)[0], np.where(num <= 4000)[0])] >= DUP).any(1).sum()
        print(f'official test images with a duplicate in the official training images: {d} (the paper: 120)')
        if abs(int(d) - 120) > 5:
            raise SystemExit('the thumbnails do not reproduce the duplicates of the paper')
    patient = {r['video']: int(r['patient']) for r in rows_of(os.path.join(ROOT, 'release', 'split', 'jnu_ifm_patients.csv'))}
    group = group_images(R, names, release, patient)
    size = np.bincount(group)
    print(f'{len(size)} groups, the largest with {sorted(size.tolist())[::-1][:6]} images')
    pat = np.array([patient[n.rsplit('_', 1)[0]] if r == 'JNU-IFM' else -1 for n, r in zip(names, release)])
    j = np.where(release == 'JNU-IFM')[0]
    for i in np.where(release == 'PSFHS')[0]:                 # PSFHS names no patients: known only through a duplicate
        b = j[R[i, j].argmax()]
        pat[i] = pat[b] if R[i, b] >= DUP else -1
    rows, facts = [], []
    for draw in DRAWS:
        s = draw_split(draw, R, group, release)
        te = s['test']
        part = {k: set(v.tolist()) for k, v in s.items()}
        f = dict(draw=draw, test=len(te), val=len(s['val']), train=len(s['random']), test_groups=len(set(group[te])), test_jnu_ifm=int((release[te] == 'JNU-IFM').sum()))
        assert len(s['random']) == len(s['grouped'])
        flags = {}
        for side in SIDES:
            tr = s[side]
            C = R[np.ix_(te, tr)]
            flags[side] = ((C >= DUP).any(1), (C >= NEAR).any(1), np.isin(pat[te], pat[tr][pat[tr] >= 0]) & (pat[te] >= 0), np.isin(group[te], group[tr]))
            for k, v in zip(('duplicate', 'near_copy', 'known_patient', 'group'), flags[side]):
                f[f'{side}_{k}_percent'] = round(100 * float(v.mean()), 1)
        assert not flags['grouped'][3].any()
        facts.append(f)
        w = {int(i): k for k, i in enumerate(te)}
        for i, n in enumerate(names):
            r = dict(draw=draw, image=n, release=release[i], group=int(group[i]), patient=int(pat[i]) if pat[i] >= 0 else '',
                     test=int(i in part['test']), val=int(i in part['val']), train_random=int(i in part['random']), train_grouped=int(i in part['grouped']))
            k = w.get(i)
            d, c, q, g = (int(v[k]) if k is not None else '' for v in flags['random'])
            rows.append(dict(r, duplicate_in_random=d, near_copy_in_random=c, patient_in_random=q, group_in_random=g))
    write_rows(os.path.join(a.out, 'splits.csv'), rows)
    write_rows(os.path.join(a.out, 'split_facts.csv'), facts)
    for f in facts:
        print(json.dumps(f))
    pairs = mask_pairs(M, names, release, R, a.mfvideo)
    if pairs:
        write_rows(os.path.join(a.out, 'mask_agreement.csv'), pairs)
        for rel in ('PSFHS', 'MF-Video'):
            for low in (.99, .995, .998):
                q = [r for r in pairs if r['release'] == rel and float(r['correlation']) >= low]
                if q:
                    print(f'masks of {rel} and JNU-IFM at r >= {low}: {len(q)} pairs, mean Dice symphysis {np.nanmean([r["dice_symphysis"] for r in q]):.4f}, '
                          f'head {np.nanmean([r["dice_head"] for r in q]):.4f}, both {np.nanmean([r["dice_both"] for r in q]):.4f}')
    open(os.path.join(a.out, 'PREPARED'), 'w').write('ok\n')
    print(f'prepared in {time.time() - t0:.0f} s')


# ------------------------------------------------------------------------------------------------------------ networks
def build(net):
    """the network of the paper with two mask channels (symphysis, head)"""
    import torch.nn as nn

    def two(conv):
        return nn.Conv2d(conv.in_channels, 2, 1)
    if net == 'nnunet':
        from descentnet.sota import nnUNetStyle
        m = nnUNetStyle()
        m.ds_heads = nn.ModuleList([two(c) for c in m.ds_heads])
        m.head[0] = two(m.head[0])
        nn.init.zeros_(m.head[0].bias)                       # as the trainer of the paper starts it
    else:
        from descentnet.engine import DescentNet_NoCDFR_NoMamba
        m = DescentNet_NoCDFR_NoMamba()
        m.sd4.aux, m.sd3.aux, m.seg_head[0] = two(m.sd4.aux), two(m.sd3.aux), two(m.seg_head[0])
    return m


def dataset(X, M, index, augment):
    from descentnet.data import DNDataset
    import torch

    class Cached(DNDataset):
        """DNDataset on the images in memory, with the two structures in two channels"""
        def __init__(self):
            super().__init__([None] * len(index), augment=augment, shape='')

        def __getitem__(self, k):
            i = index[k]
            img, lab = X[i].astype(np.float32) / 255.0, M[i].astype(np.float32)
            if self.augment:
                img, lab, _ = self._aug(img, lab, None)
            mask = np.stack([lab == 1, lab == 2]).astype(np.float32)
            return {'image': torch.tensor(np.ascontiguousarray(img), dtype=torch.float32).unsqueeze(0), 'mask': torch.from_numpy(mask), 'has_seg': torch.tensor(1.0),
                    'has_lmk_tp': torch.tensor(0.0), 'domain': torch.tensor(0), 'pixel_size': torch.tensor(0.5), 'index': torch.tensor(int(i))}
    return Cached()


def save(obj, path):
    import torch
    torch.save(obj, path + '.tmp')
    os.replace(path + '.tmp', path)


def train(a):
    import torch
    from torch import optim
    from torch.utils.data import DataLoader
    from descentnet.config import CFG
    from descentnet.engine import compute_loss_ablated
    from descentnet.metrics import seg_metrics_full
    from descentnet.utils import set_global_seed
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    run = f'{a.net}_draw{a.draw}_{a.side}'
    d = os.path.join(a.out, 'runs', run)
    os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, 'DONE')):
        print(run, 'is done')
        return
    z = np.load(os.path.join(a.cache or a.out, 'images.npz'))
    X, M = z['X'], z['M']
    split = [r for r in rows_of(os.path.join(a.out, 'splits.csv')) if int(r['draw']) == a.draw]
    assert len(split) == len(X)
    pick = lambda k: np.array([i for i, r in enumerate(split) if r[k] == '1'])
    tr, va, te = pick(f'train_{a.side}'), pick('val'), pick('test')
    if a.smoke:
        tr, va, te = tr[:32], va[:16], te[:16]
    epochs, patience, warm = (a.smoke or CFG['EPOCHS']), CFG['PATIENCE'], CFG['WARMUP']
    acc, decay = CFG['ACCUM'], CFG['EMA_DECAY']
    set_global_seed(SEED[a.draw])
    torch.backends.cudnn.benchmark = True
    workers = int(os.environ.get('DN_WORKERS', 2))
    kw = dict(batch_size=CFG['BATCH'], num_workers=workers, pin_memory=dev.type == 'cuda', multiprocessing_context='fork' if workers else None)
    tr_ld = DataLoader(dataset(X, M, tr, True), shuffle=True, drop_last=True, **kw)
    va_ld = DataLoader(dataset(X, M, va, False), shuffle=False, **kw)
    te_ld = DataLoader(dataset(X, M, te, False), shuffle=False, **kw)
    m = build(a.net).to(dev)
    ema = copy.deepcopy(m).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    print(f'{run}: {sum(p.numel() for p in m.parameters()) / 1e6:.2f} M parameters, train {len(tr)}, val {len(va)}, test {len(te)}, seed {SEED[a.draw]}, {dev}', flush=True)
    opt = optim.AdamW(m.parameters(), lr=CFG['LR'], weight_decay=CFG['WD'])
    sched = optim.lr_scheduler.LambdaLR(opt, lambda e: (e + 1) / warm if e < warm else 0.5 * (1 + math.cos(math.pi * (e - warm) / max(epochs - warm, 1))))
    best_path, last_path = os.path.join(d, 'best.pth'), os.path.join(d, 'last.pth')
    best, stale, start, t0 = float('inf'), 0, 1, time.time()
    if os.path.exists(last_path):
        c = torch.load(last_path, map_location=dev, weights_only=False)
        m.load_state_dict(c['model']); ema.load_state_dict(c['ema']); opt.load_state_dict(c['optimizer']); sched.load_state_dict(c['scheduler'])
        start, best, stale = c['epoch'] + 1, c['best'], c['stale']
        print(f'continues from epoch {start}', flush=True)
    put = lambda b: {k: v.to(dev, non_blocking=True) for k, v in b.items()}
    for ep in range(start, epochs + 1):
        if stale >= patience:
            break
        m.train()
        opt.zero_grad()
        for k, b in enumerate(tr_ld):
            b = put(b)
            loss, _ = compute_loss_ablated(m(b['image'], b['domain'], b['pixel_size']), b, lam_lmk=0., lam_dom=0.)
            (loss / acc).backward()
            if (k + 1) % acc == 0 or k + 1 == len(tr_ld):
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                with torch.no_grad():
                    for p, q in zip(m.parameters(), ema.parameters()):
                        q.mul_(decay).add_(p, alpha=1 - decay)
                    for p, q in zip(m.buffers(), ema.buffers()):
                        q.copy_(p)
        sched.step()
        vals = []
        with torch.no_grad():
            for b in va_ld:
                b = put(b)
                _, l = compute_loss_ablated(ema(b['image'], b['domain'], b['pixel_size']), b, lam_lmk=0., lam_dom=0.)
                vals.append(l['seg'] + (0.3 * l['aux'] if a.net == 'A4' else 0.0))      # the rule of each trainer of the paper
        v = float(np.mean(vals))
        if v < best:
            best, stale = v, 0
            save({'ema': ema.state_dict(), 'epoch': ep, 'best': best}, best_path)
        elif ep > warm:
            stale += 1
        save({'model': m.state_dict(), 'ema': ema.state_dict(), 'optimizer': opt.state_dict(), 'scheduler': sched.state_dict(), 'epoch': ep, 'best': best, 'stale': stale}, last_path)
        print(f'  Ep {ep:02d}/{epochs}  val={v:.4f}  best={best:.4f}  patience={stale}/{patience}  {(time.time() - t0) / 60:.1f} min', flush=True)
    c = torch.load(best_path, map_location=dev, weights_only=False)
    ema.load_state_dict(c['ema'])
    out = []
    with torch.no_grad():
        for b in te_ld:
            b = put(b)
            p = ema(b['image'], b['domain'], b['pixel_size'])['mask']
            p = (p + torch.flip(ema(torch.flip(b['image'], [-1]), b['domain'], b['pixel_size'])['mask'], [-1])) / 2
            P, G = p.float().cpu().numpy() > 0.5, b['mask'].cpu().numpy() > 0.5
            for x, y, i in zip(P, G, b['index'].cpu().numpy()):
                r = split[int(i)]
                row = dict(net=a.net, draw=a.draw, side=a.side, image=r['image'], release=r['release'], group=r['group'], patient=r['patient'],
                           duplicate_in_random=r['duplicate_in_random'], near_copy_in_random=r['near_copy_in_random'], patient_in_random=r['patient_in_random'],
                           group_in_random=r['group_in_random'])
                for name, u, w in (('symphysis', x[0], y[0]), ('head', x[1], y[1]), ('both', x[0] | x[1], y[0] | y[1])):
                    q = seg_metrics_full(u, w)
                    row[f'dice_{name}'], row[f'hd95_{name}'] = round(q['dice'], 5), round(q['hd95'], 3)
                row['symphysis_covered'] = round(float((x[0] & y[0]).sum() / max(int(y[0].sum()), 1)), 4)
                out.append(row)
    write_rows(os.path.join(d, 'per_image.csv'), out)
    json.dump(dict(run=run, best_epoch=c['epoch'], epochs=ep if start <= epochs else epochs, best_val=c['best'], train=len(tr), val=len(va), test=len(te), minutes=round((time.time() - t0) / 60, 1),
                   **{k: float(np.mean([r[k] for r in out])) for k in ('dice_symphysis', 'dice_head', 'dice_both', 'hd95_symphysis', 'hd95_head', 'hd95_both')}),
              open(os.path.join(d, 'metrics.json'), 'w'), indent=1)
    if os.path.exists(last_path):
        os.remove(last_path)
    open(os.path.join(d, 'DONE'), 'w').write('ok\n')
    print(open(os.path.join(d, 'metrics.json')).read(), flush=True)


def table(a):
    runs = []
    for d in sorted(os.listdir(os.path.join(a.out, 'runs'))):
        p = os.path.join(a.out, 'runs', d, 'per_image.csv')
        if os.path.exists(p):
            runs += rows_of(p)
    if not runs:
        print('no finished run yet')
        return
    get = {}
    for r in runs:
        get.setdefault((r['net'], int(r['draw']), r['side']), {})[r['image']] = r
    print(f'{"network":8s} {"draw":>4s} {"images":>6s}   Dice random / grouped / difference, for symphysis, head and both')
    for net in NETS:
        for draw in DRAWS:
            x, y = get.get((net, draw, 'random')), get.get((net, draw, 'grouped'))
            if not x or not y:
                continue
            assert set(x) == set(y)
            s = f'{net:8s} {draw:4d} {len(x):6d}'
            for k in ('dice_symphysis', 'dice_head', 'dice_both'):
                p, q = np.mean([float(r[k]) for r in x.values()]), np.mean([float(r[k]) for r in y.values()])
                s += f'   {p:.4f} / {q:.4f} / {p - q:+.4f}'
            print(s)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', choices=('prepare', 'train', 'table'))
    p.add_argument('--out', required=True, help='folder for the splits and the runs')
    p.add_argument('--cache', help='folder for the prepared images (0.7 GB), --out if not given')
    p.add_argument('--jnu', help='folder of JNU-IFM')
    p.add_argument('--psfhs', help='folder of PSFHS')
    p.add_argument('--mfvideo', help='folder of MF-Video (only for the comparison of masks)')
    p.add_argument('--net', choices=NETS)
    p.add_argument('--side', choices=SIDES)
    p.add_argument('--draw', type=int, choices=DRAWS)
    p.add_argument('--smoke', type=int, default=0, help='testing: this many epochs on a few images')
    p.add_argument('--any-size', action='store_true', help='testing: accept other numbers of images')
    a = p.parse_args()
    {'prepare': prepare, 'train': train, 'table': table}[a.what](a)


if __name__ == '__main__':
    main()
