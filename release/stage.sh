#!/bin/bash
# Assemble what is published on Hugging Face, in release/out (or $1):
#   model/    the released weights (safetensors, src/weights.py; quantized copies, src/quantize.py),
#             the README animation, model card, LICENSE, CREDITS.md
#   dataset/  data/processed's files, dataset card, CREDITS.md, Omniglot's licence
#   space/    the demo: app.py, its card and requirements, a copy of src/ and the glyph bank's data
# Then:
#   hf upload forbesjon2/penstroke release/out/model . --repo-type model
#   hf upload forbesjon2/penstroke release/out/dataset . --repo-type dataset
#   hf upload forbesjon2/penstroke release/out/space . --repo-type space
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-release/out}
PY=${PYTHON:-.venv/bin/python}
CHECKPOINTS=results/checkpoints
rm -rf "$OUT"
mkdir -p "$OUT/model/media" "$OUT/dataset" "$OUT/space"

for name in hws-v2.3-large-final recognizer reader-broad; do
    "$PY" -m src.weights "$CHECKPOINTS/$name.pt" "$OUT/model/$name.safetensors"
done
cp "$CHECKPOINTS/hws-v2.3-medium-int8-final.safetensors" "$CHECKPOINTS/hws-v2.3-small-int4-final.safetensors" "$OUT/model/"
cp results/v2/penstroke-v2.3.gif "$OUT/model/media/"
cp release/model-card.md "$OUT/model/README.md"
cp LICENSE CREDITS.md "$OUT/model/"

for f in dataset.npz meta.json speed_model.json manifest.json excluded.json \
         words_plucoll.npz words_plucoll.json v2_extra.npz v2_extra.json v2_derived.npz v2_derived.json \
         v2_chars-2.2.npz v2_chars-2.2.json v2_gen-2.2.npz v2_gen-2.2.json; do
    cp "data/processed/$f" "$OUT/dataset/"
done
cp release/dataset-card.md "$OUT/dataset/README.md"
cp release/LICENSE-omniglot CREDITS.md "$OUT/dataset/"

cp release/space/app.py release/space/README.md release/space/requirements.txt LICENSE CREDITS.md "$OUT/space/"
rsync -a --exclude __pycache__ src "$OUT/space/"
mkdir -p "$OUT/space/data/processed" "$OUT/space/data/symbols"
cp data/processed/{dataset.npz,meta.json,speed_model.json,manifest.json,excluded.json} "$OUT/space/data/processed/"
cp data/symbols/hershey.json "$OUT/space/data/symbols/"
du -sh "$OUT/model" "$OUT/dataset" "$OUT/space"
