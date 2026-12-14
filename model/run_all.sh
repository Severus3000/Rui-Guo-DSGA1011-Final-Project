#!/usr/bin/env bash
# Run all 1,890 main episodes, optionally adding the 270 correct starts.
set -euo pipefail
base=${1:?Provide the path to the pinned MLX base}
out=${2:?Provide an output directory}
here=$(dirname "$0")
mkdir -p "$out"
for split in dev test; do
  for arm in full oec_matched mixed; do
    for ((seed=73000; seed<=163000; seed+=10000)); do
      modes=(all)
      if [[ ${PAIRED:-0} == 1 ]]; then modes+=(correct); fi
      for mode in "${modes[@]}"; do
        target="$out/$split-$arm-$seed-$mode"
        args=(--base "$base" --arm "$arm" --seed "$seed" --split "$split" "--$mode" --out "$target")
        if [[ -n ${ADAPTERS:-} ]]; then args+=(--adapter "$ADAPTERS/$arm"); fi
        if [[ -f "$target/run.json" ]]; then args+=(--resume); fi
        python "$here/evaluate.py" "${args[@]}"
      done
    done
  done
done
