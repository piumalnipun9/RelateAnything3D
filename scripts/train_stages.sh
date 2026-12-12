#!/usr/bin/env bash
# The full recipe behind the released results: cache, stage 1 (2D), stage 2 (3D) with its control, test.
#
#   DATA=/data/ra3d RUN=runs bash scripts/train_stages.sh
#
# DATA: prepared 3RScan (python -m ra3d.data.prepare_3rscan ...). One GPU with ~16 GB is enough at batch 8 x 4.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
DATA=${DATA:?prepared data folder} RUN=${RUN:-runs}
B=(--batch "${BATCH:-8}" --accum "${ACCUM:-4}")
mkdir -p "$RUN"

$PY -m ra3d.train.features --root "$DATA" --source dinov3        # regions + DINOv3 maps
$PY -m ra3d.train.features --root "$DATA" --source relsgg        # RelateAnything's own map (the original model)
$PY -m ra3d.geometry3d --root "$DATA"                            # 3D cues of every object pair

# stage 1: the head on the frozen DINOv3, 2D only
$PY -m ra3d.train.train --root "$DATA" --out "$RUN/stage1" --epochs "${EPOCHS1:-4}" "${B[@]}"
# stage 2: two more epochs from the stage-1 head, with the 3D branch and without it (control)
S2=(--root "$DATA" --init "$RUN/stage1/head.pt" --epochs "${EPOCHS2:-2}" --lr "${LR2:-5e-5}" "${B[@]}")
$PY -m ra3d.train.train "${S2[@]}" --out "$RUN/stage2_control"
$PY -m ra3d.train.train "${S2[@]}" --use3d --out "$RUN/stage2_3d"

# test: the released model, stage 1, the control and the 3D head
$PY -m ra3d.eval.predict --root "$DATA" --feats relsgg --vocab original --tag original
$PY -m ra3d.eval.predict --root "$DATA" --tag stage1 --head "$RUN/stage1/head.pt"
$PY -m ra3d.eval.predict --root "$DATA" --tag stage2_control --head "$RUN/stage2_control/head.pt"
$PY -m ra3d.eval.predict --root "$DATA" --tag stage2_3d --head "$RUN/stage2_3d/head.pt"
$PY -m ra3d.eval.evaluate --root "$DATA" --tags original stage1 stage2_control stage2_3d --out "$RUN/report_test.md"
