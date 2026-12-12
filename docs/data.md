# Data

Training and testing use [3RScan](https://github.com/WaldJohannesU/3RScan) (RGB-D scans of 478 indoor rooms, each
scanned several times, with instance-labelled meshes) and [3DSSG](https://3dssg.github.io/) (object relations for
those scans). Both require accepting their terms of use.

## 1. Download

```bash
python -m ra3d.data.download_3rscan --meta 3RScan.json --out /data/3rscan [--max_scans N] [--workers 6]
```

`3RScan.json` comes with the 3RScan release. Only two files per scan are fetched: `sequence.zip` (frames, poses,
intrinsics) and `labels.instances.annotated.v2.ply` (the mesh with per-vertex instance ids), about 45 MB per scan
and 56 GB for the 1 320 scans of the split. Test scans are fetched first, then one scan per training room, then
the rescans, so a partial download is still diverse. Re-running resumes, and the download stops starting new scans
below `--min_free_gb` of free disk.

3DSSG: download `objects.json` and `relationships.json` into one folder (`--ssg`).

## 2. Prepare

```bash
python -m ra3d.data.prepare_3rscan --scans /data/3rscan --ssg /data/3dssg --out /data/ra3d [--workers 8]
```

Per scan, reading `sequence.zip` in place (nothing is extracted):

| file | content |
|---|---|
| `frames/<name>.jpg` | every 2nd RGB frame, rotated upright (gravity towards the image bottom; 3RScan frames are often sideways) |
| `frames/<name>.ids.png` | the instance mesh ray-cast from the frame's pose: object id per pixel, same rotation |
| `points.npz` | every object's surface points: mesh vertices plus random samples on its triangles (about 1 per 2 x 2 cm), thinned to a 2 cm grid, floor shifted to z = 0 |
| `meta.json` | intrinsics, objects (id -> 3DSSG label), frames (name, rotation, pose), 3DSSG relations |

Scans whose download is broken are reported and left out. `split.json` lists what was prepared.

## The split

`ra3d/data/splits/3rscan.json`: 1 235 training, 26 validation and 59 test scans. **No room is in two parts** (a
3RScan reference scan and its rescans always go together), so test rooms are never seen in training. The test scans
are 20 rooms; `folds` divides them into 5 room-disjoint folds for cross-validation (`scripts/cross_validate.sh`).
`python -m ra3d.data.folds` rebuilds folds for another set of scans.

Validation scans are only used to pick the edge thresholds (`ra3d.eval.thresholds`), never for model selection on
test data.

## 3. Cache (part of training)

```bash
python -m ra3d.train.features --root /data/ra3d --source dinov3   # regions.npz + feats_dinov3.npy per scan
python -m ra3d.geometry3d --root /data/ra3d                       # pair3d.npz: 3D cues of every object pair
```

`regions.npz`: the regions per frame (objects covering >= 0.2 % of the image, largest first, at most 60), their boxes,
32 x 32 coverage rasters and fill. `feats_dinov3.npy`: the frozen DINOv3 map of every cached frame (fp16, 42 x 42 x
384). Training and validation scans cache every 2nd prepared frame, test scans every one. `--source relsgg` caches
RelateAnything's own backbone instead, which is needed to evaluate the released model. `pair3d.npz` holds the 18 cues
(`ra3d.geometry3d`) for every ordered object pair, from the full instance meshes.

Disk: about 30 GB for the DINOv3 cache of the full split.
