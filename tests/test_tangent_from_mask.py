"""The head point read from a mask (audit/tangent_from_mask.py) against a circle, where the answer is known."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'audit'))
import tangent_from_mask as T  # noqa: E402

PS1, PS2, C, R = np.array([60., 70.]), np.array([108., 80.]), np.array([150., 160.]), 60.0


def scene(touching=False):
    """a head (circle) and a symphysis (bar), joined into one region when `touching`"""
    yy, xx = np.mgrid[:256, :256]
    p = np.stack([xx, yy], -1).astype(float)
    m = (np.linalg.norm(p - C, axis=-1) <= R) | (T.seg_dist(p, PS1, PS2) <= 5)
    return m | (T.seg_dist(p, PS2, C) <= 3) if touching else m


def true_far_point():
    d = np.linalg.norm(C - PS2)
    phi, al = math.atan2(*(PS2 - C)[::-1]), math.acos(R / d)
    return max((C + R * np.array([math.cos(phi + s * al), math.sin(phi + s * al)]) for s in (1, -1)), key=lambda q: T.aop_deg(PS1, PS2, q))


def test_known_angle():
    assert abs(T.aop_deg((-1, 0), np.zeros(2), (1, 1)) - 135) < 1e-6


def test_far_side_tangent_matches_the_circle():
    q = true_far_point()
    for touching in (False, True):
        out, no_t, no_e = T.read_all(scene(touching), PS1, PS2, C)          # heatmap point in the middle of the head
        assert no_t == no_e == 0
        assert abs(T.aop_deg(PS1, PS2, out['far-side']) - T.aop_deg(PS1, PS2, q)) < 1.0
        assert abs(T.aop_deg(PS1, PS2, out['heatmap']) - T.aop_deg(PS1, PS2, q)) > 20


def test_no_head_keeps_the_heatmap_point():
    out, no_t, no_e = T.read_all(np.zeros((256, 256), bool), PS1, PS2, C)
    assert no_t == no_e == 1 and all((out[k] == C).all() for k in out)
