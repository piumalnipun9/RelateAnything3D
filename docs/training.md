# Training

The whole recipe, from prepared data (see [data.md](data.md)) to the test report:

```bash
DATA=/data/ra3d RUN=runs bash scripts/train_stages.sh
```

It runs the steps below. Times are for one Quadro RTX 5000 (16 GB) at batch 8 x 4 accumulation.

## What trains

The backbone is frozen and its features are cached, so only the head trains: RelateAnything's pair sampler, the
geometry and box encoders, pair projection, relation transformer, deformable read, interaction block, the two query
experts and the routing gate. On top of that come the feature adapter and, in stage 2, the 3D branch. The text
embeddings of the predicate phrases stay fixed, so the head remains open-vocabulary.

The objective is RelateAnything's own: InfoNCE over the vocabulary, a direction hinge, sigmoid and background terms,
and the sampler's BCE. Its soft-supervision tables are built for a 19K-phrase corpus. For 16 distinct 3DSSG
predicates they reduce to "each predicate is only its own positive" (`ra3d.model.prepare_for_training`).

Optimiser: AdamW (weight decay 0.05), linear warm-up over 5 % of the steps, then cosine decay, bf16 autocast.
Augmentation: horizontal flips (no 3DSSG predicate is left / right). Frames come from all training scans, every 2nd
prepared frame (every 4th of the original sequence), shuffled across scans.

## Stage 1: the head on DINOv3, 2D

```bash
python -m ra3d.train.train --root $DATA --out runs/stage1 --epochs 4 --batch 8 --accum 4 --lr 1e-4
```

This starts from RelateAnything's released head (EMA weights), adds the adapter (identity at start) and trains for 4
epochs. That took about 5 h. Validation loss is lowest after epoch 2 and rises slightly after; the head after the last
epoch is kept.

## Stage 2: the 3D branch, and its control

```bash
python -m ra3d.train.train --root $DATA --init runs/stage1/head.pt --epochs 2 --lr 5e-5 --batch 8 --accum 4 \
    --use3d --out runs/stage2_3d                 # + Geo3D (learning rate --lr3d 1e-3), cues from pair3d.npz
python -m ra3d.train.train --root $DATA --init runs/stage1/head.pt --epochs 2 --lr 5e-5 --batch 8 --accum 4 \
    --out runs/stage2_control                    # the same, without 3D
```

Two more epochs from the stage-1 head, about 2 h each. Geo3D's output layer starts at zero, so the 3D run starts
exactly at the stage-1 model. The control gets the same extra training without 3D, which separates the effect of
the 3D cues from the effect of training longer.

## Test and thresholds

```bash
python -m ra3d.eval.predict --root $DATA --feats relsgg --vocab original --tag original    # the released model
python -m ra3d.eval.predict --root $DATA --tag stage2_3d --head runs/stage2_3d/head.pt
python -m ra3d.eval.evaluate --root $DATA --tags original stage2_3d --out runs/report_test.md

python -m ra3d.eval.predict --root $DATA --split val --tag stage2_3d --head runs/stage2_3d/head.pt
python -m ra3d.eval.thresholds --root $DATA --tag stage2_3d --out runs/thresholds.json
```

`evaluate` reports:
- **A, support parent**: does the best on / in parent match 3DSSG?
- **B, per-predicate recall** over co-visible pairs.
- **C, on / near / mounted_on**: accuracy on labelled pairs, and R-precision over every co-visible pair, where
  unlabelled true pairs count as wrong (a lower bound).

`thresholds` picks, per relation, the score threshold with the best edge F1 on the validation scans.
`ra3d.infer.THRESHOLDS` holds the values for the released heads.

## Small downloads: cross-validation

With only the 59 test scans downloaded (about 3 GB), `scripts/cross_validate.sh` trains 5 heads, one per room-disjoint
fold, and scores each fold with the head that did not see it.

## Checkpoints

`head.pt` holds the head only (about 93 MB): RelateAnything's head parameters, the adapter and Geo3D. It has no
backbone and no text embeddings, which are rebuilt from the vocabulary. `history.json` holds the losses per epoch.
