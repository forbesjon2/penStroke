# Training

How to rebuild the data, train the model (line 2.x) and score it. Run everything from the
repository root, in the virtual environment from the README's quick start, with the development
tools added:

```bash
pip install -r requirements-dev.txt     # adds pytest and ruff
python -m pytest tests -q && python -m ruff check src tests
```

The commands below use Apple Silicon's GPU (`--device mps`). Elsewhere, use `--device cuda` or
`--device cpu`. Where a command doesn't take `--device`, it picks one itself or runs on the CPU.

## Retrain v2.3-large from the released data

The Hugging Face dataset holds every file v2.3-large was trained from. Download it, along with
the released weights: the judge (`recognizer`) and the broad reader score the result.

```bash
hf download forbesjon2/penstroke --repo-type dataset --include "*.npz" --include "*.json" \
    --local-dir data/processed
hf download forbesjon2/penstroke --include "*.safetensors" --local-dir results/checkpoints

python -m src.v2.train --data data/processed/v2_chars-2.2.npz --gen data/processed/v2_gen-2.2.npz \
    --focus @results/v2/char_needs-val.csv --focus-share 0.25 --out results/checkpoints/hws-v2.3-large
python -m src.v2.evaluate --ckpt results/checkpoints/hws-v2.3-large-final.pt --split test
```

The last command scores the model on the test writers, as in `docs/MODEL_CARD.md`.

Code that names `results/checkpoints/x.pt` loads `x.safetensors` when `x.pt` is missing
(`src/weights.py`). `python -m src.weights x.pt x.safetensors` exports a checkpoint you trained.

## Rebuild everything from the original sources

### 1. Download the sources into `data/raw/`

The links are in `CREDITS.md`.

| Source | Files in `data/raw/` |
|---|---|
| UJI Pen Characters v2 | `ujipenchars2.txt` |
| Pendigits | `pendigits-orig.tra.Z`, `pendigits-orig.tes.Z` |
| PluColl | `plucoll/Plucoll-hwr-lbl/`, `plucoll/plucoll/` (the `.dat` headers) |
| Omniglot | `omniglot/x/strokes_background/` (from `python/strokes_background.zip`) |

### 2. Build the glyph bank's data

```bash
python -m src.pipeline.build_dataset            # UJI and Pendigits -> data/processed/dataset.npz
python -m src.pipeline.parse_plucoll            # PluColl words and letters
python -m src.pipeline.audit --device mps       # lists the extremely bad samples (excluded.json)
```

### 3. The recognizers

The judge scores every model; the broad reader is a second score. The broad reader's filter twin
decides which generated and derived characters are kept.

```bash
python -m src.eval.recognizer --device mps                     # the judge: recognizer.pt
python -m src.v2.reader --device mps                           # the broad reader: reader-broad.pt
python -m src.v2.reader --device mps --role filter             # its filter twin: reader-broad-filter.pt
```

To compare your scores with the published ones, use the released `recognizer.safetensors`
instead of training a new judge.

### 4. Data and training, version by version

```bash
# v2.1: UJI and Pendigits, plus PluColl letters and Omniglot's Greek and Latin
python -m src.v2.extra                          # -> v2_extra.npz
python -m src.v2.data --out data/processed/v2_chars-2.1.npz --extra data/processed/v2_extra.npz
python -m src.v2.train --d 192 --layers 4 --ref-layers 2 --steps 15000 \
    --data data/processed/v2_chars-2.1.npz --out results/checkpoints/hws-v2.1-small
python -m src.v2.ocr_check                      # what each recognizer reads: results/v2/ocr-check.png

# v2.2: characters made from pen paths (∀ = A upside down, ÷ = ":" and "-", ...)
python -m src.v2.derive --sheet                 # -> v2_derived.npz, results/v2/derived-sheet.png
python -m src.v2.data --out data/processed/v2_chars-2.2.npz --extra data/processed/v2_extra.npz \
    --derived data/processed/v2_derived.npz
# find the weakest characters on the val writers, then fine-tune on them far more often
python -m src.v2.evaluate --ckpt results/checkpoints/hws-v2.1-small-final.pt --split val
python -m src.v2.needs                          # -> results/v2/char_needs-val.csv
python -m src.v2.train --init results/checkpoints/hws-v2.1-small-final.pt \
    --data data/processed/v2_chars-2.2.npz --focus @results/v2/char_needs-val.csv --focus-share 0.5 \
    --steps 6000 --lr 2e-4 --warmup 200 --out results/checkpoints/hws-v2.2-small

# v2.3-large: the model's own writing, kept where the filter twin reads it as well as the real
# data, up to 250k training samples; then a large model on all of it
python -m src.v2.selftrain --ckpt results/checkpoints/hws-v2.2-small-final.pt \
    --data data/processed/v2_chars-2.2.npz --target 250000 --out data/processed/v2_gen-2.2.npz --device mps
python -m src.v2.train --data data/processed/v2_chars-2.2.npz --gen data/processed/v2_gen-2.2.npz \
    --focus @results/v2/char_needs-val.csv --focus-share 0.25 --out results/checkpoints/hws-v2.3-large
python -m src.v2.evaluate --ckpt results/checkpoints/hws-v2.3-large-final.pt --split test
```

## Other checks

```bash
python -m src.eval.legibility --v2 results/checkpoints/hws-v2.3-large-final.pt   # words and math
python -m src.eval.spacing --v2 results/checkpoints/hws-v2.3-large-final.pt      # letter spacing
python -m src.eval.timing       # the speed model against real recorded timing
python -m src.viewer            # browse the samples by writer and character: results/viewer.html
```
