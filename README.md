# Penstroke

Penstroke writes text and math as handwriting made of pen strokes, not pixels. Each stroke is a
list of `[x, y, t]` points, where `t` is when the pen reached the point. So the writing can be
animated as it happens, drawn by a plotter or rendered at any size. It writes in the hand of any
of 104 real writers from open datasets.

![v2.3-large writing digits, letters, Greek and math operators, stroke by stroke](results/v2/penstroke-v2.3.gif)

**Try it in your browser:** [the Penstroke demo](https://huggingface.co/spaces/forbesjon2/penstroke).
Type text or math, pick a writer and watch it written.

There are two ways to write (the `backend` argument):

- **Glyph bank** (default): each writer's own recorded characters, no ML. It builds about 880 more
  characters from that writer's strokes: superscripts, accents, math operators and Greek.
- **Model** (`backend="v2"`): v2.3-large, a small Transformer. It writes one character at a time
  in a writer's style, learned from a few of their samples. Layout places the characters and
  draws fraction bars, root bars and overlines. It takes Unicode or a LaTeX subset.

Everything is trained on openly licensed data (CC BY 4.0 and MIT), so you can use it commercially
if you credit the sources (`CREDITS.md`). The weights are on Hugging Face at
[forbesjon2/penstroke](https://huggingface.co/forbesjon2/penstroke), and the data at
[datasets/forbesjon2/penstroke](https://huggingface.co/datasets/forbesjon2/penstroke).

## Quick start

Tested with Python 3.11.

```bash
git clone https://github.com/forbesjon2/penStroke.git penstroke
cd penstroke
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Write something and save it as a picture and as an animation. Run Python from the repository's
root folder, since the code imports as `src`. The glyph bank needs no download.

```python
from src.hws import WriteOptions, write
from src.eval.render import AnimationSettings, save_gif, save_runs_image

out = write("x² + 2x = 15", WriteOptions(style="trn_UJI_W01"))
save_runs_image([out], "hello.png")  # a still picture
save_gif(out, "hello.gif")           # the pen writing it; AnimationSettings(speed=2) plays it twice as fast
```

To write with the model, download its weights once (36 MB):

```bash
pip install huggingface_hub
hf download forbesjon2/penstroke --include "*.safetensors" --local-dir results/checkpoints
```

Then pass `backend="v2"`:

```python
out = write(r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}", WriteOptions(style="trn_UJI_W01", backend="v2"))
```

## Writers

`style` names a writer. `get_bank().writers` (from `src.glyphbank.bank`) lists all 104:

- 60 [UJI Pen Characters](https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2)
  writers (`trn_UJI_W01`, `trn_UPV_W25`, `tst_UJI_W12`, ...): letters, digits and punctuation.
- 44 [Pendigits](https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits)
  writers (`PD_tra_W01`, `PD_tes_W03`, ...): digits only. The glyph bank writes only digits in
  their hand. The model writes anything in their style.

The `trn_`/`tst_` and `PD_tra`/`PD_tes` prefixes are the source datasets' own splits, not
penstroke's. penstroke splits writers 80/10/10, and the model never saw the samples of its 10
test writers in training: `trn_UJI_W09`, `trn_UPV_W25`, `trn_UPV_W31`, `trn_UPV_W41`,
`trn_UPV_W52`, `tst_UJI_W14`, `PD_tes_W03`, `PD_tes_W05`, `PD_tra_W05` and `PD_tra_W21`.

## What `write()` returns

```python
out = write(text, WriteOptions(style="trn_UJI_W01", seed=0, neatness=0.5, backend="glyphbank"))
out["strokes"]     # [[[x, y, t], ...], ...]: points in order, t in seconds from the start
out["baseline"]    # 0; y grows downwards (the SVG convention)
out["x_height"], out["cap_height"], out["advance"]    # font units; a digit is about 700 high
```

- The same text and `WriteOptions` (`style`, `seed`, `neatness`) give the same strokes for a given backend version.
- `neatness` (0 to 1) trades variety for tidiness.
- `backend`:
  - `"glyphbank"` (default);
  - `"v2"`: the model, placed by its layout;
  - `"v2-glyphbank"`: the glyph bank's characters, placed by the model's layout.
- `x_height_ratio=0.6` scales lowercase letters to that x-height over digit height. The samples
  are isolated characters written in boxes, so their lowercase is nearly digit-sized. The default,
  `None`, keeps the samples' own sizes.
- `write()` raises `ValueError` for a character it can't write.

### Characters

The glyph bank writes a writer's own samples:
- digits, a–z, A–Z and `.,-:;!?"'()$%@<>`;
- for UJI writers, also `¡¿ªº€ á é í ó ú ñ ü` and their capitals.

It builds about 880 more characters for that same writer (`src/glyphbank/symbols.py`;
`get_bank().list_writable_chars(style)` lists them):

- **Superscripts and subscripts** (`² ³ ⁿ ⁺ ₁ ₓ ᵢ ...`, every Unicode `<super>` and `<sub>`
  character): the writer's own digit or letter, shrunk, raised or lowered, plus slight smooth
  noise.
- **Accented letters** (Latin-1, Latin Extended-A, and any letter followed by a combining mark
  such as `x̄` or `v⃗`): the writer's letter, plus accents cut from their own accented samples.
  Grave, circumflex, caron and the rest are drawn from those.
- **Operators, arrows, bars, brackets and dots**: `= + − ± × ÷ ≤ ≥ ≠ ≈ ≡ → ⇒ | ‖ [ ] ⌊ ⌋ ⟨ ⟩ √ ∞ ∠ ⊥
  ° ∴ … ′`, fractions `½ ¼ ¾`, `ℝ ℕ ℤ` and `∀ ∃`. These are built from the writer's own `-`, `<`,
  `>`, `x`, `o`, `8`, `.` and `'`.
- **Greek and the rest** (`α β γ π Σ ∑ ∫ ∂ ∇ ∈ ⊂ ∪ ∩ ∝ § &`): Hershey single-stroke designs
  (`data/symbols/hershey.json`, see `CREDITS.md`). They are drawn at the writer's size and slant,
  plus smooth noise. Greek capitals that look Latin (Α Β Ε ...) and θ Θ use the writer's own
  letters.

Built characters are timed with a speed model fitted to real pen timing.

The model writes 249 characters itself (`src/v2/charset.py`). Layout composes the rest:
superscripts and subscripts, vulgar fractions, accented letters and look-alikes. It also builds ×
from the model's letter x and ÷ from its − and two dots, which come out right more often than the
model's own × and ÷. Rare Latin letters of other orthographies (ł ð þ ...) are not in its set.

Both `"v2"` backends also take a LaTeX subset: `\frac`, `\sqrt[n]{}`, `^`, `_`, `\overline`,
`\underline` and symbol commands.

## Results

Scored on the 6 letter writers of the test split, whom neither the model nor the recognizers saw
in training. A character counts as legible when a separate recognizer reads it as intended.

| | characters legible | words readable | math characters read |
|---|---|---|---|
| model, v2.3-large | 82.2% | 54.4% | 92.9% |
| glyph bank (the writers' real samples) | 87.6% | 62.8% | 92.9% |

The full results, by character group and version, are in `docs/MODEL_CARD.md`. There is a sheet of
examples at `results/v2/examples-v2.3-large.png`.

## Training

`docs/TRAINING.md` explains how to rebuild the data, train the model and run the tests.

## Repository layout

```
src/hws.py       write(): the entry point
src/glyphbank/   the glyph bank: writes from real samples; symbols.py builds superscripts,
                 accents, math symbols and Greek from the writer's strokes
src/v2/          the model (line 2.x): charset, data (+ extra sources, derive: characters made
                 from pen paths), model, train, sample, layout (accents, bars), evaluate, needs,
                 selftrain (the model's own writing, filtered), reader (the broad reader),
                 ocr_check
src/pipeline/    parsers (UJI, Pendigits, PluColl), normalisation, the speed model, the manifest,
                 audit.py (lists the extremely bad samples)
src/eval/        rendering (PNG and GIF), timing checks, recognizers, legibility, spacing
src/charset.py   the full character set in groups
src/weights.py   loads and writes the released checkpoints (safetensors, no pickle)
data/processed/  the glyph bank's data: samples, metadata, the speed model, the manifest
data/symbols/    the 55 Hershey glyphs the symbol builder starts from
docs/            the model card and the training guide
release/         the Hugging Face model and dataset cards; stage.sh assembles what is uploaded
results/         figures, animations and scores (results/v2: the model's)
tests/           pytest
```

## Licence

The code and the weights are Apache-2.0 (`LICENSE`). The data is from CC BY 4.0 and MIT sources;
`CREDITS.md` has the attribution to show wherever you use the output.
