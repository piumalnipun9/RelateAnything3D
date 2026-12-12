"""The 3D cues on synthetic boxes whose relations are known."""
import numpy as np

from ra3d.geometry3d import K, all_pairs


def box(lo, hi, n=2000, seed=0):
    """Points on the surface of an axis-aligned box."""
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    p = lo + rng.random((n, 3)) * (hi - lo)
    ax = rng.integers(0, 3, n)
    side = rng.random(n) < 0.5
    p[np.arange(n), ax] = np.where(side, lo[ax], hi[ax])
    return p


def test_cup_on_table():
    table = box([0, 0, 0.70], [1.0, 0.6, 0.75], seed=1)           # table top
    cup = box([0.4, 0.2, 0.75], [0.5, 0.3, 0.85], seed=2)          # resting on it
    ids, f = all_pairs({1: cup, 2: table})
    assert f.shape == (2, 2, K)
    cup_on_table = f[list(ids).index(1), list(ids).index(2)]
    assert abs(cup_on_table[0]) < 0.02                              # gap: cup bottom at table top
    assert cup_on_table[3] > 0.9                                    # cup footprint inside the table's
    assert cup_on_table[8] > 0.5                                    # contact at the cup's bottom
    assert cup_on_table[14] > 0.7                                   # cup base above the floor
    table_under_cup = f[list(ids).index(2), list(ids).index(1)]
    assert table_under_cup[0] < -0.05                               # the reverse pair is not "on"


def test_picture_on_wall():
    wall = box([0, 0, 0], [0.02, 3.0, 2.6], seed=3)
    picture = box([0.02, 1.0, 1.2], [0.05, 1.6, 1.7], seed=4)
    ids, f = all_pairs({1: picture, 2: wall})
    pw = f[list(ids).index(1), list(ids).index(2)]
    assert pw[6] < 0.03                                             # touching
    assert pw[16] < 0.2                                             # the object is vertical (nz_o ~ 0)
    assert pw[14] > 1.0                                             # well above the floor


def test_far_apart():
    a, b = box([0, 0, 0], [0.5, 0.5, 0.5], seed=5), box([3, 3, 0], [3.5, 3.5, 0.5], seed=6)
    ids, f = all_pairs({1: a, 2: b})
    ab = f[0, 1]
    assert ab[6] > 3.0 and ab[7] == 0.0 and ab[3] == 0.0
    assert abs(ab[10] - np.hypot(3, 3)) < 0.1


def test_skips_tiny_objects():
    ids, f = all_pairs({1: box([0, 0, 0], [1, 1, 1]), 2: np.zeros((3, 3))})
    assert list(ids) == [1] and f.shape == (1, 1, K)
