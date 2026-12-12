#!/usr/bin/env python3
"""Score every cached frame of a split with RelateAnything (released weights) or a RelateAnything3D head.

Writes <scan>/ra_<tag>.npz: sub, obj, frame, scores, vocab (every pair the sampler kept in every frame, every
phrase, the model's score contract applied), which ra3d.eval.evaluate and ra3d.eval.thresholds read.

    python -m ra3d.eval.predict --root DATA --tag original --feats relsgg --vocab original
    python -m ra3d.eval.predict --root DATA --tag stage2_3d --head runs/stage2_3d/head.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .. import model as ra_model
from ..train.frames import Scan, collate
from ..vocab import ORIGINAL_VOCAB, PHRASES


@torch.no_grad()
def score_scan(ra, scan: Scan):
    """Every kept pair of every frame with at least two regions."""
    S, O, F, SC = [], [], [], []
    for f in range(len(scan)):
        if scan.n[f] < 2:
            continue
        fr = scan.frame(f)
        out = ra_model.run(ra.model, collate([fr], ra.device))
        N = len(fr["oids"])
        scores = ra.contract.scores(out["logits"][0].float(), out["pair_logits"][0].float()).cpu().numpy()
        s, o = out["sub_idx"][0].cpu().numpy(), out["obj_idx"][0].cpu().numpy()
        keep = out["valid_mask"][0].cpu().numpy().astype(bool) & (s < N) & (o < N) & (s != o)
        S.append(fr["oids"][s[keep]]); O.append(fr["oids"][o[keep]])
        F.append(np.full(int(keep.sum()), f)); SC.append(scores[keep].astype(np.float16))
    cat = lambda x, empty: np.concatenate(x) if x else empty   # noqa: E731
    return (cat(S, np.zeros(0, int)), cat(O, np.zeros(0, int)), cat(F, np.zeros(0, int)),
            cat(SC, np.zeros((0, len(ra.predicates)), np.float16)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--head", type=Path, default=None, help="RelateAnything3D head (default: the released model)")
    ap.add_argument("--vocab", choices=["ours", "original"], default="ours",
                    help="ours: the 16 3DSSG phrases; original: 20 phrases incl. on / next to (ra3d.vocab.ORIGINAL_VOCAB)")
    ap.add_argument("--feats", choices=list(ra_model.FEATS), default="dinov3")
    ap.add_argument("--cv", type=Path, default=None,
                    help="cross-validation run dir: fold k's scans are scored with <cv>/fold<k>/head.pt")
    args = ap.parse_args()
    vocab = ORIGINAL_VOCAB if args.vocab == "original" else PHRASES
    split = json.loads((args.root / "split.json").read_text())
    jobs = ([(args.cv / f"fold{k}" / "head.pt", f) for k, f in enumerate(split["folds"])] if args.cv
            else [(args.head, split[args.split])])
    for head, scans in jobs:
        ra = ra_model.load(vocab, head=head, device="cuda")
        print(head or "original model", "| vocabulary", len(vocab), "| contract", ra.contract.describe())
        for name in scans:
            sdir = args.root / name
            s, o, f, sc = score_scan(ra, Scan(sdir, ra_model.FEATS[args.feats], hasattr(ra.model, "geo3d")))
            np.savez_compressed(sdir / f"ra_{args.tag}.npz", sub=s, obj=o, frame=f, scores=sc, vocab=np.array(vocab))
            print(f"{name}: {len(s)} scored pairs", flush=True)


if __name__ == "__main__":
    main()
