---
license: apache-2.0
library_name: pytorch
tags:
  - handwriting
  - handwriting-synthesis
  - online-handwriting
  - pen-strokes
  - math
datasets:
  - forbesjon2/penstroke
---

# Penstroke v2.3-large: handwriting as pen strokes

A small model that writes printed handwriting as **pen strokes with timing**: points in order,
pen lifts and per-point times, not pictures. It writes one character at a time in a given
writer's hand, read from a few of that writer's own samples, and layout code places the
characters and draws what spans them (fraction bars, root bars, overlines). Text can be plain
Unicode (`x² ≤ π`, `∀ε ∃δ`) or a LaTeX subset (`\frac`, `\sqrt[n]{}`, `^`, `_`, `\overline`).

![v2.3-large writing digits, letters, Greek and math operators, stroke by stroke](media/penstroke-v2.3.gif)

**Try it:** [the Penstroke demo](https://huggingface.co/spaces/forbesjon2/penstroke). Type text or
math, pick a writer and watch it written.

It is trained only on openly licensed data (CC BY 4.0 and MIT; see "Data" below), so the
weights can be used commercially with attribution. Code:
[github.com/forbesjon2/penStroke](https://github.com/forbesjon2/penStroke).
Data: [datasets/forbesjon2/penstroke](https://huggingface.co/datasets/forbesjon2/penstroke).

Uses: animating writing as it happens (whiteboards, tutoring apps, plotters), and anywhere ink
should look written rather than typeset in a handwriting font.

## Use

The weights need the code from GitHub: the model, the layout and the writers' style samples.
Tested with Python 3.11.

```bash
git clone https://github.com/forbesjon2/penStroke.git penstroke
cd penstroke
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt huggingface_hub
hf download forbesjon2/penstroke --include "*.safetensors" --local-dir results/checkpoints
```

From the repository's root folder:

```python
from src.hws import WriteOptions, write
from src.eval.render import save_gif

out = write(r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}", WriteOptions(style="trn_UJI_W01", backend="v2"))
save_gif(out, "quadratic.gif")
# out["strokes"]: [[[x, y, t], ...], ...]: font units (a digit is about 700 high, baseline 0,
# y down), t in seconds
```

`style` is any writer of the UJI Pen Characters or Pendigits data (`trn_UJI_W01`, `trn_UPV_W25`,
`PD_tes_W03`, ...). The `trn_`/`tst_` and `PD_tra`/`PD_tes` prefixes are the source datasets'
own splits, not penstroke's. The model never saw the samples of penstroke's 10 test writers in
training: `trn_UJI_W09`, `trn_UPV_W25`, `trn_UPV_W31`, `trn_UPV_W41`, `trn_UPV_W52`,
`tst_UJI_W14`, `PD_tes_W03`, `PD_tes_W05`, `PD_tra_W05` and `PD_tra_W21`.
`neatness` (0 to 1, default 0.5) trades variety for tidiness. The same
`(text, style, seed, neatness)` gives the same strokes.

## Files

| File | What |
|---|---|
| `hws-v2.3-large-final.safetensors` | the character model: 7.4M parameters, 249 characters; its settings, character list and length caps are in the file's metadata |
| `recognizer.safetensors` | the judge: the character recognizer the results below are scored with |
| `reader-broad.safetensors` | the broad reader: a second recognizer that knows several handwritten forms of the math and Greek symbols |

safetensors only (no pickle). `src/weights.py` in the code loads them.

## Model

- A causal Transformer (d_model 256, 6 layers, 8 heads) over one character's pen points, told the
  character and a style vector at every position. The style comes from an encoder over a few of
  the writer's own samples of other characters (3–8 in training, 16 when writing), so a new
  writer needs no training.
- Per point: a pen state (continue, lift, done) and a 20-component Gaussian mixture for the next
  move. Each character's length is capped at about twice its usual length for the writer, so a
  character always ends.
- Timing comes from a speed model fitted to real recorded pen timing (slow at stroke ends and
  corners), not from the model.
- Layout places characters with a spacing rule and draws spanning strokes to the measured width of
  what they cover, with a slight hand wobble. Superscripts, subscripts, vulgar fractions, accented
  letters and look-alikes (Greek Χ = X) are composed by layout from the model's characters. × is
  the model's own letter x on the math axis, and ÷ its − with two of its dots: the model's own ×
  and ÷ (learned only from built samples) came out wrong too often.

## Results

Scored on the 6 letter writers of the test split, whom neither the model nor the recognizers saw
in training (2 seeds, neatness 0.9). "Legible": the judge reads the intended character
(look-alikes such as o/O/0 count as right); "broad": the broad reader's reading. Groups: core =
digits, a–z, A–Z, punctuation; math = operators, arrows, symbols; sup/sub = superscripts and
subscripts; Latin ext. = accented letters and other Latin-1 characters. Words and math go
through layout.

| | chars legible | broad | core | math | sup/sub | Greek | Latin ext. | word letters read | words readable | math chars read |
|---|---|---|---|---|---|---|---|---|---|---|
| **v2.3-large** | 82.2% | 83.2% | 86.3% | 89.7% | 90.2% | 77.6% | 76.4% | 85.9% | 54.4% | 92.9% |
| real samples (glyph bank) | 87.6% | 87.1% | 88.3% | 93.6% | 94.2% | 94.6% | 81.5% | 83.3% | 62.8% | 92.9% |

The glyph bank row is the writers' own samples and characters built from their strokes: the
ceiling for this measure. The judge itself reads 89% of the test writers' own and built samples. Weakest
characters (under 50% by both readers): μ Λ ∇ Ψ ψ Γ τ κ Φ and about a dozen accented letters.
Full results and history: `docs/MODEL_CARD.md` in the code repository.

## Data

Trained on 250,000 characters (train split; writers are split 80/10/10, never samples):

| Source | Kind | Licence |
|---|---|---|
| [UJI Pen Characters v2](https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2) | online, stylus: 11,640 characters, 60 writers | CC BY 4.0 |
| [Pendigits](https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits) | online, stylus: 10,992 digits, 44 writers | CC BY 4.0 |
| [PluColl](https://zenodo.org/records/7894283) | online, stylus: 67,742 letters from whole words, 39 writers | CC BY 4.0 |
| [Omniglot](https://github.com/brendenlake/omniglot) | online, mouse: 969 Greek and Latin lower-case letters | MIT |

Plus characters built from those writers' strokes (superscripts, operators; a few Hershey font
designs for symbols nobody wrote), characters made by turning, mirroring and combining their
pen paths (∀ = A upside down, ÷ = ":" and "-"), and 116,266 characters an earlier version of this
model wrote that a separate recognizer read well. All of it is in the dataset repository.

## Limits

- Printed handwriting only: no joined cursive, no scripts other than Latin and Greek.
- Rare Latin letters of other orthographies (ł ð þ ...) are not in the character set.
- Most math and Greek characters have few or no real samples; their shapes come from built and
  derived characters, so they vary less than real handwriting does.
- Line layout (spacing, baseline and size drift) is hand-tuned, not learned from real lines.

## Licence and attribution

Weights and code: Apache-2.0. The training data is CC BY 4.0 and MIT: credit the sources above
where you ship the model (a credits page is enough); the full credits, citations and the Hershey
fonts' acknowledgement are in `CREDITS.md`.

Sources: F. Prat, M. J. Castro, D. Llorens, A. Marzal, J. M. Vilar, "UJI-PenChars: A Pen-Based
Database with More Than 11K Isolated Handwritten Characters", LREC 2008. E. Alpaydin, F. Alimoglu,
"Pen-Based Recognition of Handwritten Digits", UCI ML Repository, 1998. L. Schomaker, "PluColl -
The UNIPEN/NICI/HP data collection of Summer/Autumn 1994", Zenodo, doi:10.5281/zenodo.7894283.
B. M. Lake, R. Salakhutdinov, J. B. Tenenbaum, "Human-level concept learning through probabilistic
program induction", Science 350 (6266), 2015.
