#!/usr/bin/env bash
# Run from the training folder after restoring stage one. Requires one A100.
set -euo pipefail
cd "$(dirname "$0")"
: "${CACHE:?Set CACHE to the Hugging Face model cache}"
out=${1:-runs/new}
mkdir -p "$(dirname "$out")"
mkdir "$out"
python check_updates.py
python select_examples.py
python check_mixed.py
python stage1/train.py --train --cache "$CACHE" --output "$out/first"
parent="$out/first/epoch-1/adapter"
python stage2/worker.py smoke "$parent" --fresh-parent --cache "$CACHE" --out "$out/smoke"
for arm in full oec_matched mixed; do
    python stage2/worker.py "$arm" "$parent" --fresh-parent --cache "$CACHE" --out "$out/$arm" | tee "$out/$arm.log"
    python convert.py "$out/$arm/epoch-1/adapter" "$out/mlx/$arm"
done
