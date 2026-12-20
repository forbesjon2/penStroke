# CREDITS

Data sources used to train the release model. Every sample in
`data/processed/` carries `source`, `license`, `writer_id` and `kind`;
the run manifest (`data/processed/manifest.json`) lists sources with
file hashes. Each source gets a tier, and only **Tier A** is used:

- **Tier A, permissive:** CC BY 4.0, MIT, BSD, Apache-2.0 or public domain,
  with attribution here.
- **Tier B, share-alike:** CC BY-SA or ODbL. It's unclear whether a trained
  model counts as an adaptation, so these are not used.
- **Tier C, excluded:** non-commercial or research-only terms.

## UJI Pen Characters v2 — Tier A, CC BY 4.0

- Source: <https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2>
- Citation: F. Prat, M. J. Castro, D. Llorens, A. Marzal and J. M. Vilar,
  "UJI-PenChars: A Pen-Based Database with More Than 11K Isolated
  Handwritten Characters", LREC 2008.
- Content used: 11,640 online pen samples, 60 writers, 97 character types.
- Licence: CC BY 4.0 — attribution "reasonable to the medium": this file
  and the model card carry the credit; products shipping the model should
  show it on a credits page.

## Pendigits (pendigits-orig) — Tier A, CC BY 4.0

- Source: <https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits>
- Citation: E. Alpaydin and F. Alimoglu, "Pen-Based Recognition of
  Handwritten Digits", UCI ML Repository, 1998.
- Content used: 10,992 online pen samples (digits 0–9), real 100 ms
  fixed-rate tablet timing. Writer ids come from each sample's `.COMMENT`
  line: 44 writers, 30 in the `.tra` file and 14 in `.tes`
  (see `src/pipeline/parse_pendigits.py`).
- Licence: CC BY 4.0.

## PluColl (UNIPEN/NICI/HP data collection, 1994) — Tier A, CC BY 4.0

- Source: <https://zenodo.org/records/7894283> (doi 10.5281/zenodo.7894283)
- Citation: L. Schomaker, "PluColl - The UNIPEN/NICI/HP data collection of
  Summer/Autumn 1994", Zenodo. Collected at NICI, University of Nijmegen,
  with support from Hewlett-Packard Bristol.
- Content: online pen data of whole words, 43 writers, 44,846 words
  (38,193 with per-letter labels). Downloaded 2026-12-18, checksums
  match the Zenodo record. Line 2.x from v2.1 uses its letters that are
  whole pen strokes (`src/pipeline/parse_plucoll.py`, `src/v2/extra.py`):
  67,742 letters from 39 writers after the recognizer check. The broad
  reader (`src/v2/reader.py`) also learns from them.
- Licence: CC BY 4.0.

## Omniglot — Tier A, MIT

- Source: <https://github.com/brendenlake/omniglot> (`python/strokes_background.zip`)
- Citation: B. M. Lake, R. Salakhutdinov and J. B. Tenenbaum, "Human-level
  concept learning through probabilistic program induction", Science 350
  (6266), 2015.
- Content used (line 2.x from v2.1): the Greek (24 lower-case letters) and
  Latin (26 lower-case letters) alphabets, each letter drawn with a mouse by
  20 people: 969 drawings after the recognizer check. The broad reader
  (`src/v2/reader.py`) also learns from drawers 1–14. Downloaded 2026-12-18.
- Licence: MIT, Copyright (c) 2015 Brenden Lake; the licence text is in
  `release/LICENSE-omniglot` and must ship with anything that includes
  substantial portions of the data.

## Hershey fonts — symbol designs (not training data)

- 55 single-stroke glyph designs (Greek lowercase, Σ Π Δ, ∫ ∂ ∇ ∈ ⊂ ⊃ ∪ ∩ ∝ ℵ,
  & { } §) in `data/symbols/hershey.json`, extracted by
  `src/pipeline/vendor_hershey.py` from the Hershey-Fonts Python package. The
  glyph bank draws them at a writer's size and slant for symbols that no
  writer wrote. Those built characters are part of line 2.x's training
  data (src/v2/data.py), so the acknowledgement below travels with the
  weights as well.
- Licence: free for any use, provided the following acknowledgements are
  distributed with the font data (and the data is not converted to the
  format distributed by the U.S. NTIS):
  - The Hershey Fonts were originally created by Dr. A. V. Hershey while
    working at the U. S. National Bureau of Standards.
  - The format of the Font data in this distribution was originally created
    by James Hurt, Cognition, Inc., 900 Technology Park Drive, Billerica, MA
    01821.

## Sources checked but NOT used in the release model

- Omniglot's other 48 alphabets (MIT), Quick, Draw! (CC BY 4.0): could pretrain
  how pens move; not used.
- QMNIST (BSD-style): derived paths only; not downloaded in this build.
- UJI Pen Characters v1 (CC BY 4.0): already contained in v2.
- Russian Handwritings Tracked (CC BY 4.0): its download sits behind a
  browser check that a script can't pass.
- HWCD (CC BY 4.0): no writer ids, so a sample has no style references.
- UCI Character Trajectories (CC BY 4.0): one writer, single-stroke letters
  only.
- HWRT and Detexify (ODbL), MNIST (CC BY-SA), MNIST stroke sequences (CC BY-SA),
  EMNIST (unconfirmed), IAM-OnDB, BRUSH, MathWriting, UNIPEN data,
  CASIA, CROHME, DeepWriting: Tier B or C, excluded.

## Samples removed from the data

`src/pipeline/audit.py` lists 105 of the 22,632 UJI and Pendigits samples
(`data/processed/excluded.json`) that a recognizer which never saw the writer
confidently reads as another character (half-written digits, scribbles,
letters labelled with the wrong case), after a check by eye. The glyph bank and
everything built from it skip them; the files themselves are unchanged.

## Data the 2.x model generates for itself

`src/v2/selftrain.py` keeps characters the 2.x model wrote, in the styles of
train-split UJI and Pendigits writers, when a recognizer reads them at least
as well as the real data's lower quartile. They derive only from the sources
above (the model and the recognizer were trained on them) and carry the
same attribution.

## Model weights and code

Licence: Apache-2.0, compatible with the attribution terms of every Tier A
source used. See `LICENSE`.
