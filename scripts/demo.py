#!/usr/bin/env python3
"""Demo video on an Infinigen house episode: ground-truth instance masks and depth in, relations out.

Left: the frame with the object masks (labels from the episode's scene graph) and the floor / wall regions
RelateAnything3D adds from depth. Right: the relations found so far that involve an object in view, green when the
episode's ground-truth scene graph has them, red when it does not.

    python scripts/demo.py --episode EPISODE --head ra3d_stage2_3d.pt --out assets/demo.mp4 \
        [--start 0] [--frames 150] [--stride 2] [--fps 10]

EPISODE: an Infinigen episode folder (rgb/, depth/*.npy, instance/, poses/, camera.yaml, scene_graphs/).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from ra3d.infer import RelateAnything3D
from ra3d.structure import CEILING, FLOOR, structure_name

KINDS = {"countable", "part"}                    # objects given to the model (rooms, structure and the person are not)
PANEL = 440
REL_COLOR = {True: (90, 200, 90), False: (235, 80, 80)}           # RGB


def palette(i: int):
    rng = np.random.default_rng(int(i) * 7919 + 13)
    return tuple(int(c) for c in rng.integers(60, 255, 3))


def gt_graph(ep: Path, frame: int):
    """Nodes {id: node} and edges {(s, rel, o)} of the ground-truth state the frame belongs to."""
    states = json.loads((ep / "scene_graphs" / "timeline.json").read_text())["states"]
    st = next((s for s in states if s["start_frame"] <= frame < s["end_frame"]), states[-1])
    g = json.loads((ep / "scene_graphs" / st["file"]).read_text())
    nodes = {n["id"]: n for n in g["nodes"]}
    return nodes, {(e["subject"], e["relation"], e["object"]) for e in g["edges"]}


def gt_has(edge, nodes, gt) -> bool:
    """Is a predicted edge in the ground-truth graph? Structure regions match any GT node of that class."""
    s, r, o = edge
    sn, on = structure_name(s), structure_name(o)
    for gs, gr, go in gt:
        if gr != r and not (r == "near" and gr == "near"):
            continue
        for a, b in ((gs, go), (go, gs)) if r == "near" else ((gs, go),):
            ok_s = (nodes.get(a, {}).get("class") == sn) if sn else a == s
            ok_o = (nodes.get(b, {}).get("class") == on) if on else b == o
            if ok_s and ok_o:
                return True
    return False


def draw(rgb, masks, ids, struct_masks, names, edges, nodes, gt, info):
    vis = rgb.copy()
    for sid, m in struct_masks.items():
        c = (180, 140, 90) if sid == FLOOR else (150, 150, 150) if sid == CEILING else (120, 160, 200)
        vis[m] = (0.65 * vis[m] + 0.35 * np.array(c)).astype(np.uint8)
    for i, m in zip(ids, masks):
        vis[m] = (0.45 * vis[m] + 0.55 * np.array(palette(i))).astype(np.uint8)
    for i, m in zip(ids, masks):
        ys, xs = np.nonzero(m)
        cv2.putText(vis, names[i], (int(xs.mean()) - 30, int(ys.mean())), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, names[i], (int(xs.mean()) - 30, int(ys.mean())), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
    H = vis.shape[0]
    panel = np.full((H, PANEL, 3), 28, np.uint8)
    cv2.putText(panel, "RelateAnything3D", (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(panel, info, (16, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 190, 190), 1, cv2.LINE_AA)
    cv2.putText(panel, "green: in ground truth   red: not", (16, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (190, 190, 190), 1, cv2.LINE_AA)
    y = 116
    for rel in ("on", "mounted_on", "in", "near"):
        es = sorted(e for e in edges if e[1] == rel)
        if not es:
            continue
        cv2.putText(panel, rel, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 220, 120), 1, cv2.LINE_AA)
        y += 24
        for s, _, o in es[:8 if rel != "near" else 5]:
            ok = gt_has((s, rel, o), nodes, gt)
            cv2.putText(panel, f"{names.get(s, s)}  ->  {names.get(o, o)}"[:44], (28, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.48, REL_COLOR[ok], 1, cv2.LINE_AA)
            y += 21
            if y > H - 20:
                break
        y += 8
        if y > H - 40:
            break
    return np.concatenate([vis, panel], 1)


def label(n: dict) -> str:
    return n.get("class", str(n["id"])).replace("_", " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=Path, required=True)
    ap.add_argument("--head", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("assets/demo.mp4"))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--width", type=int, default=640, help="frame width in the video (the model sees full size)")
    args = ap.parse_args()
    ep = args.episode
    cam = yaml.safe_load(open(ep / "camera.yaml"))
    K = np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1]], float)
    rel = RelateAnything3D(head=args.head)
    tmp = args.out.with_suffix(".frames")
    tmp.mkdir(parents=True, exist_ok=True)
    names, ms = {}, []
    for k in range(args.frames):
        f = args.start + k * args.stride
        n = f"{f:06d}"
        rgb = cv2.cvtColor(cv2.imread(str(ep / "rgb" / f"{n}.png")), cv2.COLOR_BGR2RGB)
        depth = np.load(ep / "depth" / f"{n}.npy").astype(np.float32)
        c2w = np.loadtxt(ep / "poses" / f"{n}.txt")
        inst = cv2.imread(str(ep / "instance" / f"{n}.png"), cv2.IMREAD_UNCHANGED)
        nodes, gt = gt_graph(ep, f)
        ids = [int(i) for i in np.unique(inst) if i and nodes.get(int(i), {}).get("kind") in KINDS]
        masks = np.stack([inst == i for i in ids]) if ids else np.zeros((0,) + inst.shape, bool)
        for i in ids:
            names[i] = label(nodes[i])
        t = time.perf_counter()
        out = rel.frame(rgb, masks, ids, depth=depth, K=K, c2w=c2w)
        ms.append(1000 * (time.perf_counter() - t))
        for i in out["ids"]:
            if structure_name(int(i)):
                names[int(i)] = structure_name(int(i))
        visible = set(int(i) for i in out["ids"])
        edges = {e for e in rel.graph() if e[0] in visible and (e[2] in visible or structure_name(e[2]))}
        H, W = rgb.shape[:2]
        smask = {}
        for sid in visible:
            if structure_name(sid):
                smask[sid] = rel.last_regions.get(sid, np.zeros((H, W), bool))
        info = f"frame {f}   {len(ids)} objects   {np.mean(ms[-10:]):.0f} ms/frame"
        img = draw(rgb, masks, ids, smask, names, edges, nodes, gt, info)
        s = args.width / W
        img = cv2.resize(img, (int(img.shape[1] * s) // 2 * 2, int(H * s) // 2 * 2), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(tmp / f"{k:05d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        if k % 10 == 0:
            print(f"[{k + 1}/{args.frames}] frame {f}: {len(out['sub'])} pairs, {len(rel.graph())} edges, "
                  f"{ms[-1]:.0f} ms", flush=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", str(tmp / "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "28", "-preset", "slow", str(args.out)],
                   check=True)
    print(f"{args.out}: {args.frames} frames, median {np.median(ms):.0f} ms/frame (model incl. DINOv3)")


if __name__ == "__main__":
    main()
