import numpy as np

from ra3d.graph import edges, pooled, ranked
from ra3d.vocab import PHRASES

V = PHRASES
col = {p: i for i, p in enumerate(V)}


def frame_scores(pairs):
    """[(s, o, {phrase: score})] -> sub, obj, scores [n, |V|]."""
    sub, obj, sc = [], [], []
    for s, o, d in pairs:
        row = np.zeros(len(V), np.float32)
        for p, v in d.items():
            row[col[p]] = v
        sub.append(s); obj.append(o); sc.append(row)
    return np.array(sub), np.array(obj), np.stack(sc)


def test_pooling_averages_frames_and_takes_group_max():
    sub, obj, sc = frame_scores([(1, 2, {"standing on": 0.9, "lying on": 0.2}),
                                 (1, 2, {"lying on": 0.5})])
    p = pooled(sub, obj, sc, V)
    assert abs(p[(1, 2)]["on"] - 0.7) < 1e-6          # mean of 0.9 and 0.5 (group max per frame)


def test_one_parent_per_subject_and_symmetric_near():
    sub, obj, sc = frame_scores([(1, 2, {"standing on": 0.9}), (1, 3, {"standing on": 0.8}),
                                 (4, 5, {"close by": 0.3}), (5, 4, {"close by": 0.95}),
                                 (6, 7, {"attached to": 0.97})])
    e = edges(pooled(sub, obj, sc, V), {"on": 0.5, "near": 0.9, "mounted_on": 0.96, "in": 0.99})
    assert e == {(1, "on", 2), (4, "near", 5), (6, "mounted_on", 7)}


def test_ranked_near_is_undirected():
    sub, obj, sc = frame_scores([(4, 5, {"close by": 0.3}), (5, 4, {"close by": 0.6})])
    r = ranked(pooled(sub, obj, sc, V), "near")
    assert len(r) == 1 and abs(r[0][0] - 0.6) < 1e-6 and r[0][1:] == (4, 5)
