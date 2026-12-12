#!/usr/bin/env python3
"""3RScan + 3DSSG -> relation training / test data (needs the `data` extra: open3d, plyfile).

Per scan, read in place from sequence.zip (nothing is extracted):
  frames/<name>.jpg       every 2nd RGB frame, turned upright (gravity down in the image)
  frames/<name>.ids.png   the instance mesh ray-cast from the frame's pose: an object-id image, same turn
  points.npz              every object's surface points (mesh vertices + about one sample per 2 x 2 cm, thinned
                          to a 2 cm grid), floor shifted to z = 0: the input of ra3d.geometry3d
  meta.json               camera, objects (id -> 3DSSG label), frames, 3DSSG relations
and split.json in the output folder: the scans of ra3d/data/splits/3rscan.json (room-disjoint train / val / test,
cross-validation folds over the test scans) that were prepared.

    python -m ra3d.data.prepare_3rscan --scans /data/3rscan --ssg /data/3dssg --out /data/ra3d [--workers 8]

--scans: folders with <scan id>/sequence.zip (or sequence/) and labels.instances.annotated.v2.ply, as
ra3d.data.download_3rscan writes them; several folders are searched in order.
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SPLIT = Path(__file__).with_name("splits") / "3rscan.json"
log = logging.getLogger("prepare")


def nonempty(p: Path) -> bool:
    return p.exists() and p.stat().st_size > 0


def scan_dir(scan: str, roots: list[Path]) -> Path | None:
    """The first root holding a complete download of the scan (zero-byte placeholders count as missing)."""
    for root in roots:
        d = root / scan
        if nonempty(d / "labels.instances.annotated.v2.ply") and (
                nonempty(d / "sequence.zip") or nonempty(d / "sequence" / "_info.txt")):
            return d
    return None


class Sequence:
    """sequence/ if it was extracted, else sequence.zip, read in place."""

    def __init__(self, sdir: Path):
        self.dir = sdir / "sequence"
        self.zip = None if (self.dir / "_info.txt").exists() else zipfile.ZipFile(sdir / "sequence.zip")

    def names(self):
        files = self.zip.namelist() if self.zip else [p.name for p in self.dir.iterdir()]
        return sorted(Path(f).name.split(".")[0] for f in files if f.endswith(".pose.txt"))

    def read(self, name: str) -> bytes:
        return self.zip.read(name) if self.zip else (self.dir / name).read_bytes()

    def info(self) -> dict:
        info = dict(l.split("=", 1) for l in self.read("_info.txt").decode().splitlines() if "=" in l)
        info = {k.strip(): v.strip() for k, v in info.items()}
        K = np.array(info["m_calibrationColorIntrinsic"].split(), float).reshape(4, 4)[:3, :3]
        return {"K": K, "W": int(info["m_colorWidth"]), "H": int(info["m_colorHeight"])}


def sample_surface(xyz, vid, faces, face_obj, per_m2: float = 2500.0, seed: int = 0):
    """Mesh vertices plus random points on its triangles (about per_m2 per square metre), each with its object id
    (a sample takes its face's id). Flat parts of a mesh have few vertices; the samples fill them in."""
    rng = np.random.default_rng(seed)
    tri = xyz[faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    fi = np.repeat(np.arange(len(faces)), rng.poisson(area * per_m2))
    u, v = rng.random(len(fi)), rng.random(len(fi))
    out = u + v > 1
    u[out], v[out] = 1 - u[out], 1 - v[out]
    t = tri[fi]
    pts = t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])
    return np.vstack([xyz, pts]), np.concatenate([vid, face_obj[fi]])


def upright_turns(c2w: np.ndarray) -> int:
    """Counter-clockwise quarter turns (np.rot90's k) that bring world-down (-z) closest to the image bottom."""
    down = c2w[:3, :3].T @ np.array([0.0, 0.0, -1.0])        # in camera axes: x right, y down
    v = down[:2].copy()
    best = []
    for _ in range(4):
        best.append(v[1])
        v = np.array([v[1], -v[0]])                          # one counter-clockwise turn of the image
    return int(np.argmax(best))


def prepare(scan: str, out_root: str, roots: list[str], ssg: str, frame_stride: int = 2) -> str:
    import cv2
    import open3d as o3d
    from plyfile import PlyData

    out = Path(out_root) / scan
    if (out / "meta.json").exists() and json.loads((out / "meta.json").read_text())["frames"]:
        return f"{scan}: done already"
    sdir = scan_dir(scan, [Path(r) for r in roots])
    if sdir is None:
        return f"{scan}: not downloaded"
    seq = Sequence(sdir)
    info = seq.info()
    ply = PlyData.read(str(sdir / "labels.instances.annotated.v2.ply"))
    v = ply["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    vid = np.asarray(v["objectId"], np.int64)
    faces = np.vstack(ply["face"]["vertex_indices"]).astype(np.int64)
    face_obj = vid[faces[:, 0]]

    objs = {s["scan"]: s for s in json.load(open(Path(ssg) / "objects.json"))["scans"]}[scan]
    labels = {str(int(o["id"])): o["label"] for o in objs["objects"]}
    rels = {s["scan"]: s for s in json.load(open(Path(ssg) / "relationships.json"))["scans"]}[scan]
    gt = [[str(s), str(o), p] for s, o, _, p in rels["relationships"]]

    mesh = o3d.t.geometry.TriangleMesh()
    mesh.vertex.positions = o3d.core.Tensor(xyz.astype(np.float32))
    mesh.triangle.indices = o3d.core.Tensor(faces.astype(np.int32))
    rc = o3d.t.geometry.RaycastingScene()
    rc.add_triangles(mesh)

    (out / "frames").mkdir(parents=True, exist_ok=True)
    frames = []
    for name in seq.names()[::frame_stride]:
        try:
            c2w = np.loadtxt(io.StringIO(seq.read(f"{name}.pose.txt").decode()))
        except ValueError:            # some downloads hold empty pose files
            continue
        if c2w.shape != (4, 4) or not np.isfinite(c2w).all():
            continue
        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
            o3d.core.Tensor(info["K"]), o3d.core.Tensor(np.linalg.inv(c2w)), info["W"], info["H"])
        prim = rc.cast_rays(rays)["primitive_ids"].numpy().astype(np.int64)
        ids = np.zeros(prim.shape, np.uint16)
        ok = prim != o3d.t.geometry.RaycastingScene.INVALID_ID
        ids[ok] = face_obj[prim[ok]]
        k = upright_turns(c2w)
        rgb = cv2.imdecode(np.frombuffer(seq.read(f"{name}.color.jpg"), np.uint8), cv2.IMREAD_COLOR)
        cv2.imwrite(str(out / "frames" / f"{name}.jpg"), np.ascontiguousarray(np.rot90(rgb, k)),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(out / "frames" / f"{name}.ids.png"), np.ascontiguousarray(np.rot90(ids, k)))
        frames.append({"name": name, "rot_k": k, "c2w": c2w.tolist()})
    if not frames:
        raise RuntimeError("no readable frames")

    dense, dense_id = sample_surface(xyz, vid, faces, face_obj)
    floor = np.isin(vid, [int(i) for i, l in labels.items() if l == "floor"])
    z0 = float(np.percentile(xyz[floor, 2], 2) if floor.sum() > 100 else np.percentile(xyz[:, 2], 1))
    dense = dense - np.array([0.0, 0.0, z0])
    cell = np.floor(dense / 0.02).astype(np.int64)
    _, keep = np.unique(np.concatenate([cell, dense_id[:, None]], 1), axis=0, return_index=True)
    keep = np.sort(keep)
    np.savez_compressed(out / "points.npz", points=dense[keep].astype(np.float32),
                        ids=dense_id[keep].astype(np.int32), z0=z0)
    meta = {"scan": scan, "K": info["K"].tolist(), "W": info["W"], "H": info["H"], "z0": z0,
            "objects": labels, "frames": frames, "gt": gt}
    (out / "meta.json").write_text(json.dumps(meta))
    return f"{scan}: {len(frames)} frames, {len(labels)} objects, {len(gt)} relations, {len(keep)} points"


def prepare_safe(args) -> str:
    try:
        return prepare(*args)
    except Exception as e:            # a broken download: the scan is left out, and said so
        return f"{args[0]}: FAILED ({type(e).__name__}: {e})"[:300]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scans", type=Path, nargs="+", required=True, help="3RScan download folder(s)")
    ap.add_argument("--ssg", type=Path, required=True, help="3DSSG folder (objects.json, relationships.json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=SPLIT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first N scans (a quick check)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    sp = json.loads(args.split.read_text())
    scans = sp["test"] + sp["val"] + sp["train"]
    scans = scans[:args.limit] if args.limit else scans
    jobs = [(s, str(args.out), [str(r) for r in args.scans], str(args.ssg)) for s in scans]
    with ProcessPoolExecutor(args.workers) as ex:
        for i, msg in enumerate(ex.map(prepare_safe, jobs)):
            log.info("[%d/%d] %s", i + 1, len(scans), msg)
    ok = lambda s: (args.out / s / "meta.json").exists() and json.loads((args.out / s / "meta.json").read_text())["frames"]  # noqa: E731
    out = {k: [s for s in sp[k] if ok(s)] for k in ("train", "val", "test")}
    out["folds"] = [[s for s in f if ok(s)] for f in sp.get("folds", [])]
    (args.out / "split.json").write_text(json.dumps(out, indent=1))
    log.info("prepared: train %d / val %d / test %d scans", len(out["train"]), len(out["val"]), len(out["test"]))


if __name__ == "__main__":
    main()
