# Architecture

```mermaid
flowchart LR
    rgb[RGB frame] --> dino[DINOv3 ViT-S+/16<br/>frozen, 672 px, 42x42x384]
    dino --> ad[adapter<br/>LayerNorm + linear, identity at start]
    masks[object masks + ids] --> reg[regions<br/>boxes, 32x32 rasters, fill]
    depth[depth + pose] --> st[floor / ceiling / wall regions]
    st --> reg
    depth --> pts[object points<br/>5 cm voxels]
    ad --> head
    reg --> head
    subgraph head[RelateAnything relation head, fine-tuned]
        samp[pair sampler] --> geo[geometry encoder<br/>2D box geometry]
        geo --> plus((+))
        plus --> rest[pair projection, relation transformer,<br/>deformable read, interaction, query experts, gate]
    end
    samp -. kept pairs .-> cues[18 3D cues per pair]
    pts --> cues
    cues --> g3[Geo3D<br/>19 -> 256 -> 512, zero-init out]
    g3 --> plus
    rest --> sc[per-frame pair scores<br/>16 3DSSG phrases]
    sc --> pool[pool over frames] --> graph[on / in / near / mounted_on edges]
```

## Backbone

RelateAnything's released model fuses several layers of its own fine-tuned DINOv3 at 448 px. RelateAnything3D runs
the head on the **last layer of Meta's pretrained DINOv3 ViT-S+/16 at 672 px** instead (`ra3d.backbone.DinoV3`,
42 x 42 patch tokens of 384 values). That map is what a DINOv3-based 3D tracker computes anyway, so relations cost
only the head. An adapter (LayerNorm + linear initialised to the identity, `ra3d.model.add_adapter`) bridges the
difference; the head is then fine-tuned on it.

## Regions

Each object mask becomes a box (centre, size), a 32 x 32 coverage raster inside the box and its fill (mask area / box
area), as RelateAnything expects. Regions under 0.2 % of the image are dropped, at most 60 are kept, largest first
(`ra3d.regions`).

3RScan labels floor, walls and ceiling as objects, and many relations point at them ("standing on floor", "attached to
wall"). Detectors usually drop them, so `ra3d.structure.Structure` adds them from depth: points with up / down
normals at the floor / ceiling height (estimated as the 2nd / 98th percentile of such points), and vertical points
no object owns, split into wall planes by axis direction and offset (Manhattan assumption; merged within 10 cm).
They get reserved ids: floor 1 000 000, ceiling 1 000 001, walls from 1 000 002.

## The 3D branch

`ra3d.geometry3d` computes 18 cues per ordered pair in a gravity frame with the floor at z = 0:

| # | cue | | # | cue |
|---|---|---|---|---|
| 0 | gap: subject bottom - object top | | 9 | share of contact at the subject's top (hanging) |
| 1 | subject bottom - object bottom | | 10 | horizontal centroid distance |
| 2 | subject top - object top | | 11 | vertical centroid offset |
| 3, 4 | footprint overlap / each footprint (5 cm cells) | | 12, 13 | log height ratio, log footprint ratio |
| 5 | share of subject points inside the object's box | | 14 | subject height above the floor |
| 6 | closest point distance | | 15 | object flatness (PCA) |
| 7 | share of subject points within 3 cm of the object | | 16, 17 | verticality of the object's / subject's thinnest axis |
| 8 | share of contact at the subject's bottom (support) | | | |

`Geo3D` maps the 18 cues plus a "both have points" flag through an MLP (19 -> 256 -> 512, LayerNorm) and a
**zero-initialised** output layer, and adds the result to the head's 2D geometry embedding. Two forward hooks attach
it without changing RelateAnything's code: one on the pair sampler records which pairs were kept, one on the geometry
encoder adds their 3D embedding. At the start of training the model is exactly the 2D one.

At training time the cues come from the 3RScan instance meshes (precomputed for every pair). At run time they come
from the points seen so far: `RelateAnything3D` back-projects each mask's depth onto a 5 cm voxel grid per object (or
takes a tracker's map via `points=`) and computes cues only for the pairs the sampler keeps, with per-object
summaries cached and refreshed when the object's points change.

## From scores to a graph

Each frame scores every kept pair against 16 3DSSG predicate phrases. Phrases are grouped into scene-graph relations
(`ra3d.vocab.GROUPS`):

| relation | phrases |
|---|---|
| on | standing on, lying on, supported by (+ "on" in the released model's vocabulary) |
| in | inside, lying in, standing in, hanging in |
| mounted_on | attached to, hanging on |
| near | close by (the released model's vocabulary has "next to" instead) |

A pair's relation score is its group's best phrase, averaged over the frames that scored the pair. `on` and
`mounted_on` keep one parent per subject (its best object above the threshold), `near` is symmetric, `in` keeps every
pair above the threshold. Thresholds are chosen per relation on 3RScan validation scans (`ra3d.eval.thresholds`).
