#!/usr/bin/env bash
# Room-disjoint cross-validation over the 59 test scans only (for small downloads): fold k is scored by a head
# trained on the other four folds.
#
#   DATA=/data/ra3d RUN=runs/cv bash scripts/cross_validate.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
DATA=${DATA:?prepared data folder} RUN=${RUN:-runs/cv} K=${K:-5}
mkdir -p "$RUN"

$PY -m ra3d.train.features --root "$DATA" --source dinov3
for k in $(seq 0 $((K - 1))); do
    $PY -m ra3d.train.train --root "$DATA" --fold "$k" --out "$RUN/fold$k" --batch "${BATCH:-32}" --accum "${ACCUM:-1}"
done
$PY -m ra3d.eval.predict --root "$DATA" --tag cv --cv "$RUN"
$PY -m ra3d.eval.evaluate --root "$DATA" --tags cv --out "$RUN/report_test.md"
