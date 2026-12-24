"""The search of audit/altered_copies.py must find a copy that was mirrored, cropped or shifted, and nothing in noise."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'audit'))
import altered_copies as A  # noqa: E402

rng = np.random.default_rng(0)
FULL = [cv2.GaussianBlur(rng.random((320, 320)).astype(np.float32), (0, 0), 8) for _ in range(5)]


def thumb(x):
    return cv2.resize(np.ascontiguousarray(x), (64, 64), interpolation=cv2.INTER_AREA)


Q = np.stack([thumb(x[32:288, 32:288]) for x in FULL])


def test_there_are_thirty_ways():
    assert len(A.ways()) == 30


def test_altered_copies_are_found():
    copies = {'mirrored': [x[32:288, 32:288][:, ::-1] for x in FULL], 'cropped': [x[36:284, 36:284] for x in FULL],
              'shifted': [x[40:296, 32:288] for x in FULL]}
    for name, X in copies.items():
        plain, best, arg, _ = A.search(Q, np.stack([thumb(x) for x in X]))
        assert plain.max() < 0.97 and best.min() > 0.98 and (arg == np.arange(5)).all(), name


def test_an_unaltered_copy_keeps_its_correlation():
    plain, best, arg, how = A.search(Q, Q)
    assert np.allclose(plain, 1, atol=1e-4) and np.allclose(best, 1, atol=1e-4) and (arg == np.arange(5)).all()


def test_other_images_stay_apart():
    R = np.stack([thumb(cv2.GaussianBlur(rng.random((256, 256)).astype(np.float32), (0, 0), 8)) for _ in range(20)])
    assert A.search(Q, R)[1].max() < 0.9
