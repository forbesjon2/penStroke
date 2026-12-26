# Model card: Penstroke, handwriting synthesis (line 2.x)

Status: **experimental**. The glyph bank is complete and usable.
The model is line 2.x (`src/v2`): a small model
writes each character in a writer's style, and layout places the characters
and draws what spans them. Best so far: v2.3-large (results below), released
on Hugging Face as `forbesjon2/penstroke` (weights, safetensors) with its
data as the dataset `forbesjon2/penstroke`.

Licence tiers: `CREDITS.md`.

## Intended use

Generate **printed** handwriting as online pen strokes with timing, for
animating writing (whiteboards, tutoring apps, plotters): digits, a–z, A–Z,
punctuation, math operators and symbols, Greek, accented Latin letters, and
through layout a LaTeX subset (fractions, roots, scripts, overlines). One
style = one writer's hand, read from a few of their own samples, consistent
across runs.

**Out of scope:** joined cursive, other scripts, math typesetting beyond
layout's LaTeX subset, rare Latin letters of other orthographies
(`src/v2/charset.REMOVED`), recognition, image output.

## Data and provenance

Trained only on **Tier A** (permissive) sources (`CREDITS.md`):

| Source | Kind | Used | Licence |
|---|---|---|---|
| UJI Pen Characters v2 | online, stylus | 11,640 characters, 60 writers | CC BY 4.0 |
| Pendigits (pendigits-orig) | online, stylus, real 100 ms timing | 10,992 digits, 44 writers | CC BY 4.0 |
| PluColl | online, stylus, whole words | 67,742 letters that are whole pen strokes, 39 writers (v2.1 on) | CC BY 4.0 |
| Omniglot, Greek and Latin alphabets | online, mouse | 969 lower-case letters, 20 drawers (v2.1 on) | MIT |
| Hershey fonts | single-stroke glyph designs, not handwriting | 55 designs the glyph bank builds symbols from | free with acknowledgement |

- Every processed sample carries `source`, `license`, `writer_id`, `kind`.
- `data/processed/manifest.json` records the UJI and Pendigits sources, file
  hashes and split sizes; each 2.x data file's `.json` records its inputs
  and counts.
- Writer-level splits: 80/10/10, never sample-level.
- Pendigits writer ids come from each sample's `.COMMENT` line (44 real
  writers, `PD_tra_W01`… and `PD_tes_W01`…).
- Built, derived and self-generated characters (below) are made only from
  the writers' own strokes and the Hershey designs, and carry the same
  attribution.
- Timing: UJI has no timestamps, so UJI samples, and every character the
  glyph bank builds or the model writes, are timed with a speed model fitted
  to Pendigits' real timing: slow at stroke ends (profile) and at corners
  (curvature_k ≈ 0.10, applied per segment). Each stroke starts a pen lift
  after the previous one ends; a dot rests 50 ms in its turn. Pendigits
  keeps real timing.
- Attribution: `CREDITS.md` + this card. Products shipping the model should
  carry a credits page.

## The model: line 2.x, one character at a time (src/v2)

- **Model** (`src/v2/model.py`): a causal Transformer over one character's
  pen points, told the character and a style vector at every position. The
  style comes from a small encoder over 3–8 of the writer's own samples of
  *other* characters (mean of their encodings), so no writer has a learned
  row, and a writer the model never saw is written from 16 of their samples.
  Outputs per point: pen state (continue / lift to a new stroke / done) and
  a 20-component Gaussian mixture for the next move, told the kind of move
  (first point, pen-down step, jump); moves are scaled per kind. No timing
  head: strokes are timed with the speed model, as the bank times UJI.
- **Length cap** (`src/v2/encoding.py`, `get_length_cap`): each character's cap is
  1.25 × the 99th percentile of its lengths, measured relative to each
  writer's point density (writers' tablets differ ~3× in points per stroke),
  times the writer's density. At the cap the character ends, whatever the
  model would do. (About 2× the character's median length for a typical hand.)
- **Data** (`src/v2/data.py`, `data/processed/v2_chars.*`): every glyph-bank
  writer's own samples (UJI, Pendigits) and, for UJI writers, 3 built
  variants of every character the bank builds; 87,353 characters, 449
  character types, 104 writers, split by writer as before (train 70,080 /
  val 8,635 / test 8,638). Superscripts, subscripts, vulgar fractions and
  ∛ ∜ are not model characters: layout makes them. The model's "√" is the
  check mark only. That is v2.0's data.
- **v2.1 data** (`data/processed/v2_chars-2.1.*`, `python -m src.v2.data
  --out data/processed/v2_chars-2.1.npz --extra data/processed/v2_extra.npz`):
  - *Cleaned* (`src/pipeline/audit.py`): each UJI and Pendigits sample is read
    by a recognizer (the judge's design) trained on the other three quarters
    of the writers. 105 of 22,632 (0.46%) that it confidently reads as another
    character and that look wrong on inspection (half-written digits,
    scribbles, letters labelled with the wrong case) are listed in
    `data/processed/excluded.json`; the glyph bank skips them, so the bank,
    the data build and the recognizers all do. 24 more that the rule flagged
    are good handwriting (cursive m and n, a tilde as a flat stroke, a small
    dot) and stay. Out of fold, the
    recognizers' top guess is right for 83.6% of the real samples.
  - *Extended* (`src/v2/extra.py`): PluColl letters that are whole pen-down
    strokes (printed letters in real words; letters cut out of joined cursive
    strokes are left out) and Omniglot's Greek and Latin lower-case letters
    (mouse drawings, placed on each letter's usual height and smoothed). Both
    go through the same recognizers and rule: 2,557 of 71,268 dropped.
    The recognizers' top guess is right for only 46% of the PluColl letters
    and 40% of Omniglot's: those are other hands than UJI's boxed letters (looser,
    with loops), so a low reading is mostly style, not damage.
  - Train 128,318 samples from 159 writers (76,391 real: letters 4,986 →
    62,865, Greek 0 → 461), val 18,971 from 14, test unchanged (8,629, the
    same 10 writers, so scores stay comparable).
- **v2.2 data** (`data/processed/v2_chars-2.2.*`, `python -m src.v2.derive`, then
  `python -m src.v2.data --out data/processed/v2_chars-2.2.npz --extra
  data/processed/v2_extra.npz --derived data/processed/v2_derived.npz`):
  - *Layout composes more* (`src/v2/charset.py`): accented letters are the
    model's base letter with the accent placed on its ink by layout (the
    writer's own accent shapes, cut from their á é ñ ü, as the glyph bank
    does), and characters drawn exactly like another (Greek Α Β Χ ..., ∑ ∏ ∆ µ)
    are written as that one. Neither is in the data any more.
  - *Characters from pen paths* (`src/v2/derive.py`): about 150 recipes turn,
    mirror and combine each writer's real pen paths into characters with no
    or few real samples: ∀ = A upside down, ∃ = E mirrored, ÷ = ":" with a "-"
    between the dots, ± = "+" (two "-") over "-", ≠, ≤, ≥, ≈ (two "S" on
    their side), ∞ (8 on its side), ∂ (6 mirrored), ε (3 mirrored), Σ ("-",
    ">", "-", or M on its side), Π, Δ, Λ, Γ, Ξ, Θ, Φ, ∈, ⊂, ∪, ∩, ∧, ∨, ⊥, ∠,
    ∅, arrows, ø, Đ, æ, ©, quotes, and M = W upside down, I and E from dashes,
    ( and ) mirrored, ! and ? turned. A writer's part keeps their point
    spacing. The broad reader's filter twin (below; an OCR apart from the
    judge and the broad reader) reads each result, as designed and moved to
    where that character usually sits, and keeps the better reading if the
    target's look-alike group has p ≥ 0.7 (or ≥ 0.1 with near-identical
    characters, e.g. Δ/△, φ/Φ, γ/y, ∫/ƒ, together ≥ 0.7): 41,963 of 61,279
    kept, 34,221 of them for train writers; ∫ 74, ∬ 107, ∮ 163, ∂ 140, ∉ 330,
    Π 360, Ψ 202, ψ 92, φ 315, μ 178, η 165, γ 37. With the fold recognizers
    as the filter (and p ≥ 0.5) ∫ ∬ ∮ Ψ φ ψ got none: they know only the
    Hershey design. Still none for δ (every recipe reads as 6). At p ≥ 0.5
    the lowest-read ones kept were S shapes as ∫ and h shapes as η, hence 0.7.
  - *The broad reader* (`src/v2/reader.py`). The judge and the audit's fold
    recognizers learned every symbol beyond the real Latin letters and digits
    from the glyph bank, which builds each from one Hershey design: they read
    the bank's ∫ ∂ φ γ μ Π at ~100% and the same symbols written another usual
    way at 0-30% (`src/v2/ocr_check.py`, `results/v2/ocr-check.png`: a φ as a
    circle and a stem, a γ with a loop, a Π whose bar overhangs its legs), and
    only about half of Omniglot's real Greek. So the derived data for those
    symbols was filtered to Hershey-like shapes, and their scores meant "looks
    like the Hershey design". The broad reader has the judge's classes, input
    and network and learns from the judge's data plus PluColl's real letters,
    Omniglot drawers 1-14 (real Greek and Latin) and 2-4 handwritten forms of
    each of 22 calculus and Greek symbols (pen paths, 300 drawings each). On
    what it never saw (judge → broad): the glyph bank's test writers 89.5% →
    88.9%, PluColl val writers 44.8% → 88.5%, Omniglot drawers 15-20 Greek
    52.8% → 97.2% (γ μ ψ ζ ι τ υ ξ 0% → 100%) and Latin 58.3% → 92.3%; separate
    drawings of the same kinds of forms 55% → 100% (generous: same kinds). It
    is a second score ("broad") next to the judge, which isn't retrained. Its
    twin (`--role filter`: the loss recognizer's design, another seed, same
    data) decides which derived and self-generated samples are kept, so no
    model trains toward the reader that grades it.
  - *Removed* (`src/v2/charset.REMOVED`): rare Latin letters of other
    orthographies (ł ð þ ĳ ŀ ı đ ħ ŋ ŧ ĸ ŉ ſ and capitals), ℵ and ¤ are not in
    the 2.x set: it doesn't write them (no glyph-bank fallback either) and
    isn't scored on them.
  - 161,867 samples, 249 characters: train 133,734 from 159 writers (75,045
    real, 58,689 built or derived), val 19,360, test 8,773 (same writers).
- **Training** (`src/v2/train.py`): batches of 16 writers × 8 characters (one
  style per writer, the same random slant/size/turn on a writer's characters
  and style samples), 0.5 font units of jitter on the points and a floor on
  the mixture's widths (tablet coordinates sit on a grid; without them the
  mixture collapsed onto grid points and gradients exploded). AdamW 4e-4,
  cosine decay, 15,000 steps. Checkpoints keep the optimizer, schedule and
  random state; `--resume` refuses a checkpoint made with other settings.
  Configs record the git commit and a hash of the uncommitted changes.
- **Layout** (`src/v2/layout.py`): the glyph bank's spacing rule (18 units
  between ink boxes, a space of 0.55 digit widths, baseline and size random
  walks). Takes plain text with Unicode math and a LaTeX subset (`\frac`,
  `\sqrt[n]{}`, `^`, `_`, `\overline`, `\underline`, symbol commands).
  Spanning strokes are drawn by layout to the measured ink of what they
  cover, with a slow wobble and slight bow (`hand_line`): the root bar goes
  on from the top of the check mark in the same pen stroke, past the
  radicand; the fraction bar is as wide as the wider of numerator and
  denominator plus 0.1 cap height each side, at the math axis; an overline
  covers its whole run (`\overline{AB}` or `A̅B̅`). The same layout takes the
  glyph bank's characters (`backend="v2-glyphbank"`), which separates what
  the model contributes from what layout does.

### 2.x results (`python -m src.v2.evaluate --split test`)

The judge (`recognizer.pt`, trained on train-split writers only) reads each
character in its own frame; "broad" is the broad reader's reading (above).
Test split: the 6 letter writers of the 10 test writers (none seen in
training), seeds 0 and 1, neatness 0.9. Words: "quiz jump five"-style lines
through layout. Every row is scored the same way (2026-12-18): what layout
composes (accents, look-alikes) goes through layout, rare Latin
(`charset.REMOVED`) isn't scored. The glyph bank's rows are scored after the
audit's exclusions.

| | chars legible | broad | core | math | supsub | Greek | Latin | stopped by itself | word letters read | words readable | math chars read |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v2.0-small (2.9M, 15k steps, v2.0 data) | 71.2% | 71.3% | 79.1% | 68.1% | 85.0% | 74.7% | 66.2% | 91.8% | 81.0% | 55.0% | 87.6% |
| v2.1-small (2.9M, 15k steps, v2.1 data) | 69.7% | 68.5% | 78.7% | 72.7% | 80.6% | 70.6% | 62.3% | 91.1% | 81.4% | 47.8% | 91.1% |
| v2.2-small (v2.1-small + 6k steps on v2.2 data, focus 0.5) | 77.7% | 77.9% | 84.9% | 77.4% | 85.9% | 72.9% | 74.8% | 96.3% | 81.7% | 50.8% | 88.6% |
| v2.3-large (7.4M, 30k steps, v2.2 data + 116k of v2.2-small's own writing = 250k train, focus 0.25) | 82.2% | 83.2% | 86.3% | 89.7% | 90.2% | 77.6% | 76.4% | 95.3% | 85.9% | 54.4% | 92.9% |
| glyph bank | 87.6% | 87.1% | 88.3% | 93.6% | 94.2% | 94.6% | 81.5% | 100% | 83.3% | 62.8% | 92.9% |
| glyph bank + v2 layout | | | | | | | | | 83.7% | 64.4% | |

Root, fraction and overline bars cover what they span and stay clear of it in
100% of cases for all. v2.2-small against v2.1-small on the calculus and Greek
symbols (judge / broad, 12 samples each): ∂ 0/8% → 83/75%, Π 0/75% → 0/100%
(the judge knows only the Hershey Π), Ψ 8/17% → 50/67%, ψ 0/0% → 58/25%,
δ 75% → 92/100%, θ 50% → 75/83%; worse: φ 100% → 17/25% and ϕ 100% → 0/8%
(written small and low), π 75% → 8/33% (its recipe draws a small Π), μ 92% →
67/25%, Σ 67/50% → 33/25%, Λ written as X. Sheets:
`results/v2/hws-v2.2-small-test-sheet.png`, `results/v2/examples-v2.2-small.png`.

v2.3-large (val loss −1.828 against v2.2-small's −1.763) reads its word letters
better than the glyph bank does (85.9% against 83.3%) and matches it on math
through layout (92.9%). Against v2.2-small (judge / broad): ∂ 100%, ∫ 100%,
λ 8/25% → 92/100%, π 8/33% → 92%, σ 8% → 100%, φ 17/25% → 58/50%, ϕ 0/8% →
50/83%, ∉ broad 58% → 100% (the judge 8%: it knows only the Hershey ∉); worse:
Ψ 50/67% → 8/25%, ψ 58/25% → 0/8%, μ 67/25% → 0%. Under 50% by both readers:
37 of 489 characters (v2.2-small 50), among them μ Λ ∇ Ψ ψ Γ τ κ Φ and a
dozen layout-composed accented letters (ó Á Í ď ľ ĺ ģ ĥ). The training was paused
at step 8,000 and resumed from its checkpoint. Sheets:
`results/v2/examples-v2.3-large.png`, `results/v2/hws-v2.3-large-test-sheet.png`.

## Glyph bank: characters beyond the samples

The glyph bank writes about 880 characters per UJI writer; the README's
"Characters" section lists how each kind is built. A writer's dash is trimmed
to its main left-to-right sweep (writers start dashes with a lead-in curl),
so long lines built from it don't retrace. Pendigits writers have digits
only, so they get digit superscripts and subscripts but no operators.

## Evaluation status

| Check | Status |
|---|---|
| Legibility (CER ≤ 3%, held-out writers) | **Not met.** The judge (`src/eval/recognizer.py`, a CNN trained on train-split writers only) reads 82.2% of v2.3-large's characters on the 6 held-out test letter writers (broad reader 83.2%), and 87.6% of the glyph bank's (2.x results above). The judge itself reads 89.0% of the test writers' own samples and built characters, so 97% is out of reach of this measure. |
| Looks human (A/B test with people) | Not run. |
| Stroke order/direction | Glyph bank: real order by construction. Model: not measured yet. |
| Timing (`python -m src.eval.timing`) | Profile correlation 0.581 between the speed model and real recorded timing (445 strokes, Pendigits writers outside the train split; the speed model itself is fitted on all of Pendigits, so this is optimistic). End-speed ratio 0.62. Shape matches at the ends; not a close per-stroke match. |
| Style consistency | Same style across seeds renders as one hand (visual, `results/style_consistency.png`); recognizer-based check pending. |
| Provenance (Tier A only) | 100% ✓ (`manifest.json`, the 2.x data files' `.json`). |

## Known limits

- Real data is small: about 22.6k UJI and Pendigits characters plus PluColl's
  and Omniglot's letters; most math and Greek characters exist only as
  characters built or derived from the writers' strokes, or as the model's
  own filtered writing.
- Weak characters: 37 of 489 are under 50% for v2.3-large by both readers,
  among them μ Λ ∇ Ψ ψ Γ τ κ Φ and a dozen accented letters layout composes.
- The judge learned every symbol beyond the real letters and digits from the
  glyph bank's one Hershey design of each, so for those it measures "looks
  like the Hershey design"; the broad reader is the check on that.
- Line-level realism is bounded by layout: spacing, baseline and
  size drift are hand-tuned, not fitted to real lines (no open line data
  exists). Cursive is a non-goal.
- No timing head: the model's characters are timed with the speed model.
- Per-writer quirks are preserved by design (e.g., one UJI writer sets
  periods high); writer-level baseline levelling only.
- Omniglot's letters were drawn with a mouse; they are placed on each
  letter's usual height and smoothed. Quick, Draw! is not used.
- Built symbols (glyph bank, `src/glyphbank/symbols.py`) are compositions of
  the writer's own strokes or Hershey designs with smooth noise, not learned:
  a Hershey Greek letter or ∫ is the writer's size and slant but not their
  letter shapes.

## Licence

Apache-2.0 (`LICENSE`) for the code and weights, compatible with the Tier A
sources' attribution terms (`CREDITS.md`). Released: v2.3-large (2026-12-19).