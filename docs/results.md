# Results

## 3RScan / 3DSSG

Test set: 59 scans of 20 rooms. No test room, in any of its rescans, is in training. The models get the
ground-truth objects (masks ray-cast from the instance meshes) of every test frame. Scores are pooled per ordered
pair over the frames that scored it.

Models:
- **original**: RelateAnything's released model on its own backbone, with 20 phrases that include "on" and "next to"
  (`ra3d.vocab.ORIGINAL_VOCAB`).
- **stage 1**: the head fine-tuned on Meta's frozen DINOv3 with the adapter, 2D only.
- **control** and **3D**: two more epochs from stage 1, without and with the 3D branch.

### Support parent

For objects that 3DSSG says stand on, lie on or sit in something (not a wall or the ceiling): is the best-scoring
parent right?

| Model | subjects | right parent | right parent and type |
|---|---:|---:|---:|
| original | 534 | 76.6 | 68.4 |
| stage 1 | 534 | 95.3 | 94.2 |
| control | 534 | 95.9 | 94.9 |
| **3D** | 534 | **97.4** | **96.4** |

### on / near / mounted_on

The relations as groups of 3DSSG predicates (see [architecture.md](architecture.md)), measured two ways:
- **labelled pairs**: is the pair's best predicate in the right group?
- **all pairs**: R-precision of the group's ranking over every co-visible pair, with no hint of which pairs are
  related. 3DSSG labels only some true pairs and unlabelled ones count as wrong, so this is a lower bound.

| Model | on: labelled / all | near: labelled / all | mounted_on: labelled / all |
|---|---:|---:|---:|
| original | 70.9 / 59.8 | 7.6 / 20.7 | 94.8 / 24.2 |
| stage 1 | 95.6 / 78.6 | 98.5 / 55.1 | 97.4 / 73.6 |
| control | 94.6 / 78.1 | 98.7 / 56.4 | 97.1 / 72.3 |
| **3D** | **97.8 / 79.9** | **99.3 / 64.9** | 96.6 / **76.3** |

3D against the control (all pairs; 95 % bootstrap intervals over the test scans; scans better / worse):

| relation | gain | 95 % CI | scans better / worse |
|---|---:|---|---:|
| near | +8.5 | +5.0 to +12.4 | 30 / 4 |
| mounted_on | +4.0 | +1.7 to +6.2 | 16 / 3 |
| on | +1.8 | -0.2 to +3.8 (not clear) | 15 / 8 |
| support parent | +1.5 | +0.4 to +2.8 | 8 / 1 |

### Per-predicate recall (co-visible pairs)

| Model | R@1 | mR@1 | mR@3 |
|---|---:|---:|---:|
| original | 13.6 | 18.6 | 47.8 |
| stage 1 | 89.8 | 78.5 | 98.0 |
| control | 90.0 | 78.2 | 97.4 |
| **3D** | **90.8** | **80.8** | 97.2 |

mR is the mean over the predicates with at least 20 test pairs.

**Caveat.** On 3RScan the cues come from complete instance meshes. At run time they come from what the camera has
seen, which is partial. The Infinigen test below uses a tracker's partial voxel map.

## Infinigen house episodes

Three furnished Infinigen houses, each with a robot-height camera driving through and objects moved or removed
while it is away: `house_s7003_ep000`, `house_s7003_moveadd_ep000` and `house_s7003_v2_ep000`.

Setup:
- the "memory" slice of each episode (before any change), every 2nd frame;
- ground-truth depth and poses;
- **the same open-vocabulary detector for every method** (YOLOE with a cleaned label set).

Scoring:
- Edges count when both objects were matched to ground-truth objects (oriented-box overlap of at least 0.3).
- Objects changed during the slice are left out.
- Edge thresholds come from 3RScan validation scans, not from Infinigen.

Methods:
- **geometric rules**: objects fused across frames, relations from hand-written rules on oriented boxes.
- **tracker + original**: a 3D tracker (DINOv3 features, voxel object maps) with RelateAnything's released model.
- **tracker + ours**: the same tracker with the stage-2 3D head. Cues come from the tracker's voxels; floor, ceiling
  and walls come from depth.

### Accuracy (all episodes; precision / recall / F1)

| Method | on | near | mounted_on |
|---|---:|---:|---:|
| geometric rules | 42.0 / 61.7 / 50.0 | 92.9 / 17.1 / **28.9** | 78.9 / 39.5 / 52.6 |
| tracker + original | 50.5 / 61.4 / 55.4 | 34.3 / 7.4 / 12.1 | 76.2 / 52.5 / 62.1 |
| **tracker + ours** | 84.0 / 63.3 / **72.2** | 54.5 / 3.7 / 6.9 | 91.9 / 55.7 / **69.4** |

Average precision of the pair ranking, with no threshold (mean over episodes):

| Method | on | near | mounted_on |
|---|---:|---:|---:|
| tracker + original | 41.2 | 11.0 | 65.4 |
| **tracker + ours** | **76.3** | **17.9** | **89.8** |

Per episode (F1):

| Episode | Method | on | near | mounted_on |
|---|---|---:|---:|---:|
| house_s7003_ep000 | geometric rules | 48.4 | 22.2 | 40.0 |
| | tracker + original | 52.3 | 21.3 | 70.6 |
| | tracker + ours | 66.7 | 9.5 | 68.8 |
| house_s7003_moveadd_ep000 | geometric rules | 54.0 | 40.0 | 58.8 |
| | tracker + original | 57.6 | 3.0 | 54.5 |
| | tracker + ours | 73.9 | 3.3 | 72.7 |
| house_s7003_v2_ep000 | geometric rules | 48.6 | 27.9 | 56.0 |
| | tracker + original | 56.1 | 14.1 | 61.1 |
| | tracker + ours | 75.0 | 8.5 | 66.7 |

**Near.** Infinigen's ground truth calls two objects near when their centres are within 1.5 m in the same room (9 048
such edges in three episodes). 3DSSG's "close by", which the head learned, means much closer, so recall is low. A
distance rule matches Infinigen's definition better.

**In.** Infinigen's "in" edges are only room membership, which a relation head does not predict, so "in" is not
scored here.

### Speed

Median over episodes, ms per frame, on one Quadro RTX 5000:

| | geometric rules | tracker + original | tracker + ours |
|---|---:|---:|---:|
| relation step | 215 (built once at the end, divided by frames) | 101 | 125 |
| relation step FPS | 4.7 | 9.9 | 8.0 |
| end to end FPS | 0.46 | 1.89 | 1.81 |

Parts of our pipeline:
- detector 153 ms;
- tracker 279 ms;
- floor / wall / ceiling regions and rasters 47 ms;
- our head 78 ms, of which 52 ms are the 3D cues on the CPU.

There is no second backbone: the tracker's DINOv3 map is reused. The original model runs its own backbone, which
takes 32 ms of its 101 ms relation step.
