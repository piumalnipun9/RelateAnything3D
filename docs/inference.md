# Inference

## Streaming API

```python
import numpy as np
from ra3d.infer import RelateAnything3D

rel = RelateAnything3D(head="ra3d_stage2_3d.pt", device="cuda")
for rgb, depth, c2w, masks, ids in stream:
    out = rel.frame(rgb, masks, ids, depth=depth, K=K, c2w=c2w)
graph = rel.graph()          # {(subject id, relation, object id)}
```

`frame()` inputs:

| argument | |
|---|---|
| `rgb` | H x W x 3 uint8, RGB |
| `masks`, `ids` | [N, H, W] bool object masks and their ids. Ids must stay the same for an object across frames (use a tracker), and must be below 1 000 000. |
| `depth`, `K`, `c2w` | metric depth (H x W, 0 = none), 3 x 3 intrinsics, 4 x 4 camera-to-world. The world frame must be **gravity-aligned with z up**, as a SLAM map is after gravity alignment. Optional: without them there are no 3D cues and no floor or walls. |
| `points` | `{id: [n, 3] world points}` from your own 3D map, used instead of back-projecting the masks |
| `fmap` | a precomputed DINOv3 ViT-S+/16 map ([42, 42, 384], 672 px, last layer, `ra3d.backbone.DinoV3`) |

It returns this frame's scored pairs: `sub`, `obj` (ids), `scores` ([pairs, phrases], `rel.vocab` order) and `ids`
(the regions the head saw, including structure).

`graph()` pools every frame so far and returns edges for `on`, `in`, `near` and `mounted_on`:
- one parent per subject for `on` and `mounted_on`;
- `near` is symmetric, reported once with the smaller id first;
- floor, ceiling and wall are only ever objects of an edge (`structure_subjects=True` keeps them as subjects too).

Pass `thresholds={...}` to trade precision for recall. `rel.pooled()` gives the pooled scores themselves.
`rel.name(i, labels)` returns "floor" / "ceiling" / "wall" for structure ids, otherwise `labels[i]`.

Constructor options:
- `head=None`: RelateAnything's released model, 2D only, on its own backbone.
- `structure=False`: no floor / ceiling / wall regions.
- `floor_z`, `ceil_z`: known heights; otherwise they are estimated from depth.
- `backbone=`: share an existing `DinoV3` instance.

## Plugging into a tracker

When a 3D tracker already runs DINOv3 ViT-S+/16 at 672 px and keeps per-object points (voxels), relations cost only
the head and the cues:

```python
fmap = tracker_dino.feature_map(rgb)                 # the tracker's own map, reused
rel.frame(rgb, masks, track_ids, depth=depth, K=K, c2w=c2w,
          points={tid: obj.points() for tid, obj in tracker.objects.items()}, fmap=fmap)
```

With `fmap=` the RGB image can be `None`. Depth and pose are still needed for the floor / wall regions; pass
`structure=False` to skip them. When the tracker later merges two tracks, pass its id resolution to
`rel.graph(resolve=tracker.resolve)` (and `rel.pooled(resolve=...)`). The scores of both ids then pool into one
object.

## Speed

Median per frame on a Quadro RTX 5000:

| part | ms |
|---|---:|
| relation head (adapter, sampler, transformer, ...) | 26 |
| 3D cues for the kept pairs (CPU, cached per-object summaries) | 52 |
| floor / ceiling / wall regions and region rasters | 47 |
| DINOv3 at 672 px, 960 x 720 input (skipped with `fmap=`) | 32 |

Inside a tracker that shares its DINOv3 map, the relation step is 125 ms per frame. The standalone demo runs at 262 ms
per frame: it also back-projects every mask into object points and rasterises full-resolution regions. The cues and
the structure are NumPy / SciPy on the CPU, which is where most of the time goes.

## Weights

`ra3d.hub` finds the weights:
- RelateAnything's checkpoint: `RA3D_RELSGG`, or `maelic/relsgg-vits16plus` from the Hub.
- DINOv3: `RA3D_DINOV3`, or `facebook/dinov3-vits16plus-pretrain-lvd1689m` (gated: accept the licence and log in).

RelateAnything3D heads will be on the Hugging Face Hub. Until then, train them as in [training.md](training.md).
