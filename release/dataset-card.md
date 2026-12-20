---
license: cc-by-4.0
pretty_name: Penstroke handwriting pen strokes
tags:
  - handwriting
  - online-handwriting
  - pen-strokes
  - math
  - greek
size_categories:
  - 100K<n<1M
---

# Penstroke: handwriting pen-stroke data

Online handwriting (pen points in order, with pen lifts) of single characters, as used to train
the [Penstroke handwriting model](https://huggingface.co/forbesjon2/penstroke): the
digits, letters, punctuation, math symbols, Greek and accented letters it writes. Every sample
comes from openly licensed sources (CC BY 4.0, MIT) or was made from them. Code that builds and
uses these files: [github.com/forbesjon2/penStroke](https://github.com/forbesjon2/penStroke).

## Files

| File | What | Samples |
|---|---|---|
| `dataset.npz`, `meta.json` | UJI Pen Characters v2 and Pendigits, normalized, with per-point times | 22,632 (11,640 UJI, 10,992 Pendigits), 104 writers |
| `speed_model.json` | pen speed fitted to Pendigits' real timing (slow at stroke ends and corners), used to time samples that have no times | |
| `manifest.json` | provenance of `dataset.npz`: sources, file hashes, splits | |
| `excluded.json` | 105 samples of `dataset.npz` left out of everything else (half-written digits, scribbles, wrong labels), found by a recognizer that never saw the writer and checked by eye | |
| `words_plucoll.npz`, `.json` | PluColl words, normalized, with the letter of every point | 31,408 words, 43 writers |
| `v2_extra.npz`, `.json` | PluColl letters that are whole pen-down strokes, and Omniglot's Greek and Latin lower-case letters | 68,711 (67,742 PluColl, 969 Omniglot) |
| `v2_derived.npz`, `.json` | characters made from writers' real pen paths, turned, mirrored and combined (∀ = A upside down, ∃ = E mirrored, ÷ = ":" and "-"), kept where a recognizer reads them as the target | 41,963 |
| `v2_chars-2.2.npz`, `.json` | **the training set**: every writer's own characters, characters built from their strokes (3 variants each), plus the two files above | 161,867: train 133,734 / val 19,360 / test 8,773; 249 characters, 183 writers |
| `v2_gen-2.2.npz`, `.json` | characters written by the model v2.2-small in train writers' styles, kept where a recognizer reads them at least as well as the real data's lower quartile | 116,266 |

v2.3-large trained on the train split of `v2_chars-2.2` plus `v2_gen-2.2` (250,000 characters).

## Format

Units are font units: baseline at y = 0, y grows downward (as in SVG), cap (digit) height about
700 per writer. Arrays are padded; nothing needs pickle (`np.load(f, allow_pickle=False)`).

- `v2_*.npz`: `pts` (N, 256, 2) float32 points; `n` (N,) the number of real points; `sids`
  (N, 256) stroke number per point, -1 for padding; `char` and `writer` (N,) indices into the
  matching `.json`'s `chars` and `writers` lists (`v2_gen-2.2` uses `v2_chars-2.2.json`'s lists);
  `own` (N,) true for a writer's own sample, false for a built, derived or generated one. The
  `.json` maps each writer to its split (`split`) and records how the file was built
  (`manifest`). No times: time points with `speed_model.json` (the code's
  `time_stroke_with_model`).
- `dataset.npz`: `pts` (N, 392, 2), `stroke_ids` (-1 for padding), `t` (seconds from the
  sample's start; NaN for padding); `meta.json` has one entry per sample: character, writer,
  split, source, licence, point and stroke counts, whether the times are real (Pendigits) or
  modelled (UJI).
- `words_plucoll.npz`: `pts` (N, 700, 2), `char_of_point` (index into the word's text),
  `stroke_ids`, `t` (real, 100 Hz), `whole` (the point's letter is a whole pen-down stroke, not
  cut out of a joined one); `words_plucoll.json` has the word, writer, session, the writer's own
  description of their style (print, mixed, cursive) and split.

```python
import json, numpy as np
d = np.load("v2_chars-2.2.npz", allow_pickle=False)
meta = json.load(open("v2_chars-2.2.json"))
i = 0
char, writer = meta["chars"][d["char"][i]], meta["writers"][d["writer"][i]]
points, strokes = d["pts"][i, :d["n"][i]], d["sids"][i, :d["n"][i]]
print(char, writer, meta["split"][writer], len(set(strokes)), "strokes")
```

## Splits

By writer, never by sample: a writer is in train, val or test for every file. The test split
(10 writers of UJI and Pendigits) is the same in every version, so scores stay comparable.
The `trn_`/`tst_` and `PD_tra`/`PD_tes` prefixes in writer names are the source datasets' own
splits, not these: `meta["split"]` gives a writer's split here.

## How it was made

- UJI and Pendigits samples are scaled per writer to the same digit height and levelled to the
  baseline. UJI has no times, so its samples are timed with the speed model.
- Built characters are made by the glyph bank from each writer's own strokes: superscripts and
  subscripts from their digits and letters, operators from their "-", "<", ">", accents cut from
  their accented samples. Symbols nobody wrote use a Hershey font design at the writer's size and
  slant (55 designs).
- PluColl letters are kept only where the letter is a whole pen-down stroke (printed letters in
  real words). Omniglot letters were drawn with a mouse; they are placed on each letter's usual
  height and smoothed.
- A recognizer that never saw a sample's writer reads every real sample; ones it confidently reads
  as another character and that look wrong were dropped (`excluded.json`; 2,557 of the PluColl and
  Omniglot letters).
- Derived characters (`v2_derived`) and the model's own writing (`v2_gen-2.2`) are kept only when a
  recognizer separate from the one that grades the model reads them as the intended character.

## Licence and attribution

The compilation, and the characters built, derived and generated from the sources, are CC BY 4.0.
The sources' own terms apply to their samples:

| Source | Writers in these files | Licence |
|---|---|---|
| [UJI Pen Characters v2](https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2) | `trn_UJI_*`, `trn_UPV_*`, `tst_*` | CC BY 4.0 |
| [Pendigits](https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits) | `PD_*` | CC BY 4.0 |
| [PluColl](https://zenodo.org/records/7894283) | `plc_*` | CC BY 4.0 |
| [Omniglot](https://github.com/brendenlake/omniglot) | `omg_*` | MIT (notice in `LICENSE-omniglot`) |
| Hershey fonts (55 symbol designs) | built characters | free use with the acknowledgement in `CREDITS.md` |

Credit the sources where you use or ship this data; `CREDITS.md` has the full credits and
citations. The samples were changed: normalized, cleaned, cut from words, and combined as
described above.

F. Prat, M. J. Castro, D. Llorens, A. Marzal, J. M. Vilar, "UJI-PenChars: A Pen-Based Database
with More Than 11K Isolated Handwritten Characters", LREC 2008. E. Alpaydin, F. Alimoglu,
"Pen-Based Recognition of Handwritten Digits", UCI ML Repository, 1998. L. Schomaker, "PluColl -
The UNIPEN/NICI/HP data collection of Summer/Autumn 1994", Zenodo, doi:10.5281/zenodo.7894283.
B. M. Lake, R. Salakhutdinov, J. B. Tenenbaum, "Human-level concept learning through
probabilistic program induction", Science 350 (6266), 2015.
