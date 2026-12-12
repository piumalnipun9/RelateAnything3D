#!/usr/bin/env python3
"""Frozen-backbone cache, per prepared scan:

  regions.npz        the regions the head gets per frame (ra3d.regions: object ids covering >= 0.2 % of the image,
                     largest first, at most 60), their pixel boxes (xyxy), 32 x 32 coverage rasters and fill
                     (mask area / box area); ragged, so stored flat with n[F] regions per frame
  feats_dinov3.npy   [F, 42, 42, 384] fp16  Meta's DINOv3 ViT-S+/16 map (ra3d.backbone, 672 px)   --source dinov3
  feats.npy          [F, 28, 28, 384] fp16  RelateAnything's fused backbone map (448 px)           --source relsgg

Training and validation scans cache every 2nd prepared frame (consecutive frames are near copies), test scans all.

    python -m ra3d.train.features --root DATA --source dinov3     (writes regions.npz too)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ..model import FEATS
from ..regions import from_id_image

TRAIN_STRIDE = 2


def cached_names(sdir: Path, test: set) -> list:
    """Frames that get cached; regions.npz and the feature files use the same list, in this order."""
    names = [f["name"] for f in json.loads((sdir / "meta.json").read_text())["frames"]]
    return names if sdir.name in test else names[::TRAIN_STRIDE]


def cache_regions(sdir: Path, names: list) -> None:
    from relsgg.api import RASTER_RES, RelateAnything
    n, oid_l, box_l, cov_l, fill_l, wh = [], [], [], [], [], []
    for name in names:
        ids = cv2.imread(str(sdir / "frames" / f"{name}.ids.png"), cv2.IMREAD_UNCHANGED)
        H, W = ids.shape
        oids, masks, boxes = from_id_image(ids)
        if len(oids):
            cov, fill = RelateAnything._rasterize(masks, boxes, W, H)
            cov_l.append(cov[0].numpy().astype(np.float16))
            fill_l.append(fill[0].numpy())
        n.append(len(oids)); oid_l.append(oids.astype(np.int32)); box_l.append(boxes); wh.append((W, H))
    np.savez(sdir / "regions.npz", names=np.asarray(names), n=np.asarray(n), oids=np.concatenate(oid_l),
             boxes=np.concatenate(box_l), wh=np.asarray(wh),
             cov=np.concatenate(cov_l) if cov_l else np.zeros((0, RASTER_RES, RASTER_RES), np.float16),
             fill=np.concatenate(fill_l) if fill_l else np.zeros(0, np.float32))


@torch.no_grad()
def cache_feats(source: str, model, sdir: Path, names: list, batch: int = 16) -> None:
    """Feature maps of the cached frames into a memory-mapped .npy (written to a temporary name, then renamed)."""
    fname = FEATS[source]
    tmp = sdir / (fname + ".tmp")
    feats = None
    for i0 in range(0, len(names), batch):
        chunk = names[i0:i0 + batch]
        if source == "dinov3":
            f = np.stack([model.feature_map(cv2.cvtColor(cv2.imread(str(sdir / "frames" / f"{n}.jpg")),
                                                         cv2.COLOR_BGR2RGB)).half().cpu().numpy() for n in chunk])
        else:
            bb = model.model.backbone
            imgs = [model._to_chw(cv2.imread(str(sdir / "frames" / f"{n}.jpg")), model.img_size)[0] for n in chunk]
            f = bb.extract(bb.preprocess(torch.cat(imgs).to(model.device))).half().cpu().numpy()
        if feats is None:
            feats = np.lib.format.open_memmap(tmp, "w+", np.float16, (len(names),) + f.shape[1:])
        feats[i0:i0 + len(f)] = f
    feats.flush()
    del feats
    tmp.rename(sdir / fname)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--source", choices=list(FEATS), default="dinov3")
    args = ap.parse_args()
    if args.source == "dinov3":
        from ..backbone import DinoV3
        model = DinoV3(device="cuda")
    else:
        from ..model import load
        model = load(["on"], device="cuda")
    split = json.loads((args.root / "split.json").read_text())
    test = set(split["test"])
    keep = test | set(split["train"]) | set(split["val"])
    scans = sorted(p for p in args.root.iterdir() if (p / "meta.json").exists() and p.name in keep)
    for i, sdir in enumerate(scans):
        t0 = time.time()
        names = cached_names(sdir, test)
        if not (sdir / "regions.npz").exists():
            cache_regions(sdir, names)
        if (sdir / FEATS[args.source]).exists():
            continue
        cache_feats(args.source, model, sdir, names)
        print(f"[{i + 1}/{len(scans)}] {sdir.name}: {len(names)} frames, "
              f"{(time.time() - t0) / max(len(names), 1) * 1000:.0f} ms/frame", flush=True)


if __name__ == "__main__":
    main()
