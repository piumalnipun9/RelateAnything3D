#!/usr/bin/env python3
"""Room-disjoint cross-validation folds over a list of scans (no room, i.e. a 3RScan reference scan and its rescans,
in two folds). The shipped split (splits/3rscan.json) already has 5 folds over its 59 test scans; this rebuilds them,
e.g. for another set of scans.

    python -m ra3d.data.folds --meta 3RScan.json --root DATA [--k 5]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def rooms(meta: Path) -> dict:
    room = {}
    for r in json.load(open(meta)):
        room[r["reference"]] = r["reference"]
        for s in r["scans"]:
            room[s["reference"]] = r["reference"]
    return room


def folds(scans: list[str], room: dict, k: int, seed: int = 0) -> list[list[str]]:
    rs = sorted({room[s] for s in scans})
    np.random.default_rng(seed).shuffle(rs)
    size = {r: sum(room[s] == r for s in scans) for r in rs}
    out = [[] for _ in range(k)]
    for r in sorted(rs, key=lambda r: -size[r]):        # largest rooms first, each to the smallest fold
        min(out, key=len).extend(s for s in scans if room[s] == r)
    return [sorted(f) for f in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=Path, required=True, help="3RScan.json")
    ap.add_argument("--root", type=Path, required=True, help="prepared data (split.json)")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    sp = json.loads((args.root / "split.json").read_text())
    sp["folds"] = folds(sp["test"], rooms(args.meta), args.k)
    (args.root / "split.json").write_text(json.dumps(sp, indent=1))
    print(len(sp["test"]), "scans in", args.k, "folds of", [len(f) for f in sp["folds"]])


if __name__ == "__main__":
    main()
