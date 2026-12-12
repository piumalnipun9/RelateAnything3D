import json

import numpy as np

from ra3d.data.folds import folds
from ra3d.data.prepare_3rscan import SPLIT, sample_surface, upright_turns


def rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    i, j = [(1, 2), (0, 2), (0, 1)][axis]
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def test_upright_turns():
    # camera looking horizontally (OpenCV axes: z forward, y down) -> world z up: y_cam = -z_world
    level = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    c2w = np.eye(4)
    c2w[:3, :3] = level
    assert upright_turns(c2w) == 0
    for k, deg in [(1, 90), (2, 180), (3, 270)]:
        c2w[:3, :3] = level @ rot(2, deg)          # roll the camera about its optical axis
        img_down = c2w[:3, :3].T @ np.array([0, 0, -1.0])
        v = img_down[:2]
        for _ in range(upright_turns(c2w)):
            v = np.array([v[1], -v[0]])
        assert v[1] > 0.99                          # after the turns, gravity points to the image bottom


def test_sample_surface_density():
    xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)      # 0.5 m^2
    pts, ids = sample_surface(xyz, np.array([7, 7, 7]), np.array([[0, 1, 2]]), np.array([7]), per_m2=2000)
    assert abs(len(pts) - 3 - 1000) < 120 and (ids == 7).all()
    assert (pts[:, 0] + pts[:, 1] <= 1 + 1e-9).all() and (pts[:, 2] == 0).all()


def test_folds_are_room_disjoint():
    room = {f"s{i}": f"r{i // 3}" for i in range(30)}
    fs = folds(list(room), room, 5)
    assert sorted(s for f in fs for s in f) == sorted(room)
    for a in range(5):
        for b in range(a + 1, 5):
            assert not {room[s] for s in fs[a]} & {room[s] for s in fs[b]}


def test_shipped_split():
    sp = json.loads(SPLIT.read_text())
    assert len(sp["test"]) == 59 and len(sp["folds"]) == 5
    assert not set(sp["test"]) & set(sp["train"]) and not set(sp["val"]) & set(sp["train"])
    assert sorted(s for f in sp["folds"] for s in f) == sorted(sp["test"])
