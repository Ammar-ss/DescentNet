"""HD95 in src/descentnet/metrics.py.

    python -m pytest tests/test_hd95.py      or      python tests/test_hd95.py

HD95 must be the 95th percentile of the distances between the two mask outlines, in both directions
(the definition of MedPy's hd95). The test compares seg_metrics_full with a brute-force computation of
that definition, with MedPy itself when it is installed, and shows that computing it from all mask pixels gives
smaller values on the same masks (Finding 6 of the paper).
"""
import os
import sys

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, generate_binary_structure
from scipy.spatial.distance import cdist

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from descentnet.metrics import seg_metrics_full  # noqa: E402


def outline(m):
    return m & ~binary_erosion(m, structure=generate_binary_structure(2, 1), border_value=0)


def brute_hd95(p, g):
    pb, gb = np.argwhere(outline(p)), np.argwhere(outline(g))
    d = cdist(pb, gb)
    return float(np.percentile(np.concatenate([d.min(1), d.min(0)]), 95))


def allpixel_hd95(p, g):
    """distances from every pixel inside each mask, as some code computes HD95: most of them are 0"""
    return float(np.percentile(np.concatenate([distance_transform_edt(~g)[p], distance_transform_edt(~p)[g]]), 95))


def disk(cx, cy, r, n=256):
    y, x = np.mgrid[:n, :n]
    return (x - cx) ** 2 + (y - cy) ** 2 <= r ** 2


def ellipse(cx, cy, a, b, n=256):
    y, x = np.mgrid[:n, :n]
    return ((x - cx) / a) ** 2 + ((y - cy) / b) ** 2 <= 1


def cases():
    out = [('same mask', disk(128, 128, 50), disk(128, 128, 50)),
           ('radius 53 against 50', disk(128, 128, 53), disk(128, 128, 50)),
           ('shifted by 4 px', disk(132, 128, 50), disk(128, 128, 50)),
           ('ellipse against disk', ellipse(128, 128, 60, 45), disk(128, 128, 52)),
           ('spur 20 px away', disk(128, 128, 50) | disk(128, 190, 6), disk(128, 128, 50))]
    rng = np.random.default_rng(0)
    for i in range(5):
        g = ellipse(*rng.uniform(100, 156, 2), *rng.uniform(30, 70, 2))
        p = binary_dilation(g, iterations=int(rng.integers(1, 4)))
        p = np.roll(p, int(rng.integers(-3, 4)), axis=int(rng.integers(0, 2)))
        out.append((f'random ellipse {i}', p, g))
    return out


def test_outline_definition():
    for name, p, g in cases():
        got, want = seg_metrics_full(p, g)['hd95'], brute_hd95(p, g)
        assert abs(got - want) < 1e-6, (name, got, want)


def test_allpixel_code_is_smaller():
    for name, p, g in cases()[1:]:
        assert allpixel_hd95(p, g) < seg_metrics_full(p, g)['hd95'], name


def test_medpy_if_installed():
    try:
        from medpy.metric.binary import hd95
    except Exception:
        print('MedPy not installed: comparison skipped')
        return
    for name, p, g in cases()[1:]:
        assert abs(seg_metrics_full(p, g)['hd95'] - hd95(p, g)) < 1e-6, name


def test_empty_masks():
    e = np.zeros((256, 256), bool)
    assert seg_metrics_full(e, e)['hd95'] == 0.0
    assert seg_metrics_full(e, disk(128, 128, 20))['hd95'] == 256.0


if __name__ == '__main__':
    print(f'{"case":24s} {"Dice":>7s} {"HD95":>7s} {"brute":>7s} {"all-pixel":>9s}')
    for name, p, g in cases():
        r = seg_metrics_full(p, g)
        print(f'{name:24s} {r["dice"]:7.4f} {r["hd95"]:7.2f} {brute_hd95(p, g):7.2f} {allpixel_hd95(p, g):9.2f}')
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('passed', name)
