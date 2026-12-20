#!/bin/bash
# Assemble what is published on Hugging Face, in release/out (or $1):
#   model/    the released weights (safetensors, src/weights.py), model card, LICENSE, CREDITS.md
#   dataset/  data/processed's files, dataset card, CREDITS.md, Omniglot's licence
# Then:
#   hf upload forbesjon2/penstroke release/out/model . --repo-type model
#   hf upload forbesjon2/penstroke release/out/dataset . --repo-type dataset
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-release/out}
PY=${PYTHON:-.venv/bin/python}
rm -rf "$OUT"
mkdir -p "$OUT/model" "$OUT/dataset"

for name in hws-v2.3-large-final recognizer reader-broad; do
    "$PY" -m src.weights "results/checkpoints/$name.pt" "$OUT/model/$name.safetensors"
done
cp release/model-card.md "$OUT/model/README.md"
cp LICENSE CREDITS.md "$OUT/model/"

for f in dataset.npz meta.json speed_model.json manifest.json excluded.json \
         words_plucoll.npz words_plucoll.json v2_extra.npz v2_extra.json v2_derived.npz v2_derived.json \
         v2_chars-2.2.npz v2_chars-2.2.json v2_gen-2.2.npz v2_gen-2.2.json; do
    cp "data/processed/$f" "$OUT/dataset/"
done
cp release/dataset-card.md "$OUT/dataset/README.md"
cp release/LICENSE-omniglot CREDITS.md "$OUT/dataset/"
du -sh "$OUT/model" "$OUT/dataset"
