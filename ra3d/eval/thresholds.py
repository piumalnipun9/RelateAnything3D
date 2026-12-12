#!/usr/bin/env python3
"""Edge thresholds per relation, chosen on the 3RScan validation scans (never on test data): the value that
maximises F1 of the edges (ra3d.graph.edges, the same rule as at run time) against 3DSSG.

    python -m ra3d.eval.predict --root DATA --split val --tag stage2_3d --head runs/stage2_3d/head.pt
    python -m ra3d.eval.thresholds --root DATA --tag stage2_3d --out thresholds.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..graph import RELS, edges, pooled
from ..vocab import GROUPS


def gt_edges(meta: dict) -> set:
    out = set()
    for s, o, p in meta["gt"]:
        s, o = int(s), int(o)
        for rel, g in GROUPS.items():
            if p in g and s != o:
                out.add((min(s, o), rel, max(s, o)) if rel == "near" else (s, rel, o))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--tag", action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    split = json.loads((a.root / "split.json").read_text())
    res = {}
    for tag in a.tag:
        pools, gts = [], []
        for name in split["val"]:
            f = a.root / name / f"ra_{tag}.npz"
            if not f.exists():
                continue
            d = np.load(f)
            pools.append(pooled(d["sub"], d["obj"], d["scores"], d["vocab"]))
            gts.append(gt_edges(json.loads((a.root / name / "meta.json").read_text())))
        res[tag] = {}
        for rel in RELS:
            best = (0.0, 0.5, 0, 0)
            for t in np.arange(0.02, 0.99, 0.01):
                tp = npred = ngt = 0
                for pool, gt in zip(pools, gts):
                    pr = {e for e in edges(pool, {r: (t if r == rel else 2.0) for r in RELS}) if e[1] == rel}
                    g = {e for e in gt if e[1] == rel}
                    tp += len(pr & g); npred += len(pr); ngt += len(g)
                f1 = 2 * tp / max(npred + ngt, 1)
                if f1 > best[0]:
                    best = (f1, float(round(t, 2)), npred, ngt)
            res[tag][rel] = {"threshold": best[1], "val_f1": round(best[0], 4), "val_gt_edges": best[3]}
            print(f"{tag:10s} {rel:11s} threshold {best[1]:.2f}  val F1 {best[0]:.3f}  ({best[3]} val edges)", flush=True)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
