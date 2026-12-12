#!/usr/bin/env python3
"""Download the 3RScan scans of the training / test split, only the files the relation data needs:
sequence.zip (RGB-D frames, poses) and labels.instances.annotated.v2.ply (per-vertex instance ids).

Order, for diversity first: the test scans, then one scan per training room (its reference scan), then the
rescans. Re-running resumes (finished files are kept, *.part restarted); it stops starting new scans when free
disk space drops below --min_free_gb. About 45 MB per scan.

Downloading means accepting the 3RScan Terms of Use (https://campar.in.tum.de/public_datasets/3RScan/3RScanTOU.pdf).

    python -m ra3d.data.download_3rscan --meta 3RScan.json --out /data/3rscan [--max_scans N] [--workers 6]

--meta: 3RScan.json from the 3RScan release (reference scans and their rescans).
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .prepare_3rscan import SPLIT

URL = "https://campar.in.tum.de/public_datasets/3RScan/Dataset/{scan}/{file}"
FILES = ["sequence.zip", "labels.instances.annotated.v2.ply"]


def order(meta: Path, split: Path) -> list[str]:
    sp = json.loads(split.read_text())
    wanted = set(sp["train"]) | set(sp["val"]) | set(sp["test"])
    refs, rescans = [], []
    for r in json.load(open(meta)):
        refs += [r["reference"]] if r["reference"] in wanted else []
        rescans += [s["reference"] for s in r["scans"] if s["reference"] in wanted]
    test = [s for s in sp["test"]]
    return test + [s for s in refs + rescans if s not in set(test)]


def fetch(url: str, out: Path) -> int:
    if out.exists() and out.stat().st_size > 0:
        return 0
    part = out.with_suffix(out.suffix + ".part")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            part.rename(out)
            return out.stat().st_size
        except Exception as e:            # network hiccup: retry, then give up on this file
            if attempt == 3:
                raise RuntimeError(f"{url}: {e}")
            time.sleep(5 * (attempt + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=Path, required=True, help="3RScan.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=SPLIT)
    ap.add_argument("--max_scans", type=int, default=0, help="0: every scan of the split")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--min_free_gb", type=float, default=20.0)
    args = ap.parse_args()
    scans = order(args.meta, args.split)
    scans = scans[:args.max_scans] if args.max_scans else scans
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(scans)} scans to fetch into {args.out}", flush=True)

    def one(scan: str) -> str:
        if shutil.disk_usage(args.out).free / 1e9 < args.min_free_gb:
            return f"{scan}: skipped (disk floor)"
        d = args.out / scan
        d.mkdir(parents=True, exist_ok=True)
        try:
            n = sum(fetch(URL.format(scan=scan, file=f), d / f) for f in FILES)
            return f"{scan}: {n / 1e6:.0f} MB"
        except Exception as e:
            return f"{scan}: FAILED {e}"

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        for i, msg in enumerate(ex.map(one, scans)):
            print(f"[{i + 1}/{len(scans)}] {msg} | {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
