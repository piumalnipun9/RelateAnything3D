# RelateAnything3D

Relations between objects for 3D scene graphs (*the lamp is **on** the side table, the mirror is **mounted on** the
wall, the chair is **near** the table*) from an RGB-D stream, built on
[RelateAnything](https://github.com/Maelic/RelateAnything).

RelateAnything predicts open-vocabulary relations from a single image. RelateAnything3D keeps its relation head and:

- runs it on **Meta's frozen DINOv3 ViT-S+/16**, the backbone a 3D tracker often computes already, so relations add
  no second backbone; a small adapter bridges the two;
- fine-tunes the head on **3RScan / 3DSSG**, indoor scans with labelled object relations;
- adds a **3D branch**: 18 metric cues per object pair (vertical gap, footprint overlap, contact and where it
  happens, containment, surface orientation, ...) from the objects' 3D points, added to the head's geometry
  embedding through a zero-initialised layer;
- adds **floor, ceiling and wall** regions from depth, so "standing on floor" and "attached to wall" are predicted
  even when the detector drops them;
- pools per-frame scores over time into a scene graph with `on`, `in`, `near` and `mounted_on` edges.

<p align="center"><a href="assets/demo.mp4"><img src="assets/demo.gif" width="700" alt="demo"></a></p>

*An Infinigen house episode, with ground-truth masks and depth. The panel lists the relations found so far between
objects in view: green when the episode's ground-truth scene graph has them, red when it does not. 262 ms per frame on
one GPU, DINOv3 included. [Video](assets/demo.mp4).*

> **Weights.** The trained heads will be released on the Hugging Face Hub. Until then, train them with the recipe
> below: one GPU, the backbone cached once.

## Results

**3RScan**: 59 test scans of 20 rooms that are not in training, ground-truth objects. R-precision over all co-visible
pairs: 3DSSG labels only some true pairs and the rest count as wrong, so this is a lower bound.

| Model | on | near | mounted_on | support parent |
|---|---:|---:|---:|---:|
| RelateAnything (released) | 59.8 | 20.7 | 24.2 | 76.6 |
| stage 1: head on DINOv3, 2D | 78.6 | 55.1 | 73.6 | 95.3 |
| stage 2 control: 2 more epochs, 2D | 78.1 | 56.4 | 72.3 | 95.9 |
| **stage 2: with 3D cues** | **79.9** | **64.9** | **76.3** | **97.4** |

Against a control trained for the same number of epochs, the 3D branch adds +8.5 on near (95 % CI +5.0 to +12.4)
and +4.0 on mounted_on (+1.7 to +6.2); bootstrap over test scans.

**Infinigen house episodes**: 3 episodes, a real open-vocabulary detector and a 3D tracker. Edge F1 against the
ground-truth scene graph:

| Method | on | near | mounted_on | relation step |
|---|---:|---:|---:|---:|
| geometric rules on fused objects | 50.0 | **28.9** | 52.6 | 215 ms |
| tracker + RelateAnything (released) | 55.4 | 12.1 | 62.1 | 101 ms |
| **tracker + RelateAnything3D** | **72.2** | 6.9 | **69.4** | 125 ms |

Near is weak on Infinigen. There it means "centres within 1.5 m in the same room", a distance rule much looser than
3DSSG's "close by". See [docs/results.md](docs/results.md) for the full tables: precision / recall, AP and timing.

## Install

```bash
git clone https://github.com/piumalnipun9/RelateAnything3D && cd RelateAnything3D
pip install -e .            # RelateAnything (relsgg, from GitHub), PyTorch, transformers, ...
pip install -e ".[data]"    # + open3d, plyfile: only to prepare 3RScan for training
```

DINOv3 is gated on the Hugging Face Hub. Accept its licence at
[facebook/dinov3-vits16plus-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vits16plus-pretrain-lvd1689m)
and run `hf auth login`. The RelateAnything checkpoint (`maelic/relsgg-vits16plus`) downloads on first use. On
offline machines, point `RA3D_DINOV3` and `RA3D_RELSGG` at local copies.

## Quick start

```python
from ra3d.infer import RelateAnything3D

rel = RelateAnything3D(head="ra3d_stage2_3d.pt")
for rgb, depth, c2w, masks, ids in stream:          # masks: [N, H, W] bool; ids: stable object ids (a tracker's)
    rel.frame(rgb, masks, ids, depth=depth, K=K, c2w=c2w)   # depth in metres; c2w gravity-aligned (z up)

for s, r, o in rel.graph():                          # {(12, "on", 3), (7, "mounted_on", 1000002), ...}
    print(rel.name(s, labels), r, rel.name(o, labels))
```

Without depth, the head runs on 2D only. `head=None` uses RelateAnything's released model. A tracker that already
computes the DINOv3 map and keeps a 3D map can hand both over: `rel.frame(..., fmap=fmap, points={id: xyz})`.
See [docs/inference.md](docs/inference.md).

The demo:

```bash
python scripts/demo.py --episode /path/to/infinigen_episode --head ra3d_stage2_3d.pt --out assets/demo.mp4
```

## Training

```bash
python -m ra3d.data.download_3rscan --meta 3RScan.json --out /data/3rscan    # ~56 GB; 3RScan terms of use apply
python -m ra3d.data.prepare_3rscan --scans /data/3rscan --ssg /data/3dssg --out /data/ra3d
DATA=/data/ra3d RUN=runs bash scripts/train_stages.sh     # cache, stage 1, stage 2 (+ control), test report
```

The backbone is frozen and cached once, so the head trains on a single 16 GB GPU. See [docs/data.md](docs/data.md)
and [docs/training.md](docs/training.md).

## Layout

| path | |
|---|---|
| `ra3d/infer.py` | streaming inference: `RelateAnything3D` |
| `ra3d/model.py` | loading, feature adapter, the 3D branch (`Geo3D`), training objective |
| `ra3d/geometry3d.py` | the 18 pairwise 3D cues |
| `ra3d/structure.py` | floor / ceiling / wall regions from depth; voxel point sets |
| `ra3d/graph.py` | pooling per-frame scores into scene-graph edges |
| `ra3d/backbone.py`, `hub.py`, `vocab.py`, `regions.py` | DINOv3, weight locations, predicates, region inputs |
| `ra3d/data/` | 3RScan download and preparation, the room-disjoint split |
| `ra3d/train/`, `ra3d/eval/` | feature cache, training; prediction, evaluation, edge thresholds |
| `scripts/` | the training recipe, cross-validation, the demo |
| `docs/` | [architecture](docs/architecture.md), [data](docs/data.md), [training](docs/training.md), [inference](docs/inference.md), [results](docs/results.md) |
| `tests/` | `pytest` (CPU, no weights needed) |

## Licence and credits

AGPL-3.0, the same as RelateAnything, whose model and code this builds on. RelateAnything is used as a dependency;
none of its code is copied here. DINOv3 is under Meta's DINOv3 licence, and 3RScan / 3DSSG are under their terms
of use. See [NOTICE](NOTICE).

If you use this, please cite RelateAnything, DINOv3 and 3RScan / 3DSSG.
