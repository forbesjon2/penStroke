"""The broad reader: a second recognizer that knows more than one way to write each symbol.

The judge (results/checkpoints/recognizer.pt) and the audit's fold recognizers learned every
symbol beyond the real Latin letters and digits from the glyph bank, which builds it from one
Hershey design. They read the bank's ∫ ∂ φ γ μ Π ... at ~100% and the same symbols written
another usual way at 0-30% (src/v2/ocr_check.py: a φ as a circle and a stem, a γ with a loop,
a Π whose bar overhangs its legs). As a filter they keep only Hershey-like data; as a score they
measure "looks like the Hershey design", not "legible".

This reader has the judge's classes, input and network (src/eval/recognizer.Net) and learns from
more than the glyph bank:

* the judge's data: the glyph bank's train writers, real and built (recognizer.build_data);
* PluColl letters, real (src/v2/extra.py; its train writers);
* Omniglot's Greek and Latin letters, real and unfiltered, drawers 1-14 (OMNIGLOT_TRAIN),
  each drawn COPIES_REAL times with a random slant, width and size;
* FORMS: common handwritten forms of the calculus and Greek symbols, written here as pen paths,
  COPIES_FORM of each with a random slant, width, size, place, turn and wobble.

Held out, to test it: the glyph bank's val and test writers, PluColl's val writers, Omniglot
drawers 15-20 (real handwriting of all 24 Greek letters), and src/v2/ocr_check.HAND, pen paths
drawn apart from FORMS (but of the same kinds of form: a check of the drawing's variety, not of
forms it never saw). The judge isn't retrained (earlier scores stay comparable); this reader is a
second score in the legibility harness (src/eval/legibility.py: lenient_broad). A twin trained on
the same data with another design and seed (--role filter: the loss recognizer's design,
recognizer.NetLoss) decides which new samples are kept (src/v2/derive.py, src/v2/selftrain.py),
so no model is trained toward the reader that grades it.

    python -m src.v2.reader --device mps                  # -> results/checkpoints/reader-broad.pt
    python -m src.v2.reader --device mps --role filter    # -> results/checkpoints/reader-broad-filter.pt
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

from src.eval import recognizer as rz
from src.v2 import data as D
from src.v2 import extra as X

ROOT = D.ROOT
CKPT = rz.BROAD_CKPT
FILTER_CKPT = os.path.join(ROOT, "results", "checkpoints", "reader-broad-filter.pt")
REPORT = os.path.join(ROOT, "results", "v2", "reader-broad{}.json")
# Two readers from the same data: one grades (the judge's design), the other filters new data
# (derive.py, selftrain.py; the loss recognizer's design, another seed), so no model is trained
# toward the reader that grades it.
ROLES = {"grade": (CKPT, "judge", 7, ""), "filter": (FILTER_CKPT, "loss", 8, "-filter")}
CAP = 700.0
OMNIGLOT_TRAIN = range(1, 15)          # drawers 1-14 train; 15-20 held out
COPIES_REAL = 6
COPIES_FORM = 300
EPOCHS = 8


# ---- pen paths ----------------------------------------------------------------------------------
def catmull_rom(P: np.ndarray, per: int = 12) -> np.ndarray:
    """A smooth curve through the points."""
    P = np.vstack([P[0], P, P[-1]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, per, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(P[-2])
    return np.array(out)


def ellipse(cx, cy, rx, ry, start=0.25, n=9, turn=1.0):
    t = 2 * np.pi * (start + turn * np.arange(n + 1) / n)
    return [(cx + rx * np.cos(a), cy - ry * np.sin(a)) for a in t]


def pen_path(form, ext: tuple[float, float], step: float, rng, slant=0.12, width=(0.85, 1.15), turn=4.0,
             wobble=0.02, size=0.0, shift=0.0) -> list[np.ndarray]:
    """One drawing of a form (width / height, [("c" | "p", points)]): points in a unit box, x right,
    y down, (0, 0) the top left of the character's usual extent ext = (top, bottom), (1, 1) its
    bottom right; "c" a smooth curve through them, "p" straight segments. Random slant (shear),
    width, turn (degrees), wobble (of each point, box units), size and vertical shift (cap
    heights); resampled at the UJI writers' point spacing; ink left at x = 0. A form's own extent
    (a third item) overrides ext."""
    aspect, strokes = form[:2]
    top, bottom = form[2] if len(form) > 2 else ext
    h = (bottom - top) * (1 + rng.uniform(-size, size))
    mid = (top + bottom) / 2 + rng.normal(0, shift * CAP)
    top = mid - h / 2
    sh = rng.normal(0, slant)
    sx = aspect * h * rng.uniform(*width)
    a = np.deg2rad(rng.normal(0, turn))
    S = []
    for kind, pts in strokes:
        P = np.array(pts, float) + rng.normal(0, wobble, (len(pts), 2))
        if kind == "c":
            P = catmull_rom(P)
        else:
            P = np.vstack([np.linspace(P[i], P[i + 1], 12, endpoint=False) for i in range(len(P) - 1)] + [P[-1:]])
        x, y = P[:, 0] * sx, P[:, 1] * h - h / 2
        x = x - sh * y
        q = np.c_[np.cos(a) * x - np.sin(a) * y, np.sin(a) * x + np.cos(a) * y + mid]
        S.append(X.resample(q, step))
    x0 = min(s[:, 0].min() for s in S)
    return [s - [x0, 0] for s in S]


def _shift(stroke, dx=0.0, sx=1.0):
    return [(dx + x * sx, y) for x, y in stroke]


_INT = [(0.95, 0.06), (0.8, 0.0), (0.62, 0.04), (0.55, 0.2), (0.5, 0.5), (0.45, 0.8), (0.38, 0.96), (0.2, 1.0), (0.05, 0.94)]
_INT_UP = [(0.85, 0.12), (0.75, 0.0), (0.6, 0.02), (0.52, 0.15), (0.5, 0.5), (0.48, 0.85), (0.4, 0.98), (0.25, 0.98), (0.15, 0.88)]
_INT_SL = [(1.0, 0.05), (0.86, 0.0), (0.72, 0.1), (0.5, 0.5), (0.3, 0.9), (0.15, 1.0), (0.0, 0.95)]
_IN_C = [(0.9, 0.12), (0.6, 0.06), (0.3, 0.16), (0.14, 0.5), (0.3, 0.84), (0.6, 0.94), (0.9, 0.88)]
_IN_N = [(0.85, 0.1), (0.45, 0.1), (0.2, 0.25), (0.15, 0.5), (0.2, 0.75), (0.45, 0.9), (0.85, 0.9)]
_CUP_U = [(0.0, 0.1), (0.08, 0.45), (0.3, 0.62), (0.5, 0.65), (0.7, 0.62), (0.92, 0.45), (1.0, 0.1)]
_CUP_V = [(0.02, 0.05), (0.2, 0.48), (0.5, 0.62), (0.8, 0.48), (0.98, 0.05)]
_LOOPY = [(0.3, 0.25), (0.1, 0.45), (0.2, 0.68), (0.5, 0.72), (0.85, 0.6), (0.9, 0.38), (0.7, 0.25), (0.5, 0.35), (0.45, 0.6), (0.4, 1.0)]

_ASC_DESC = (-700.0, 250.0)       # from the ascender to the descender (cap 700, y down)

# Common handwritten forms (several per character), as pen paths in a unit box: see pen_path. A
# third item is the form's own extent (top, bottom), where it differs from the character's usual
# one (the built data's).
FORMS: dict[str, list] = {
    "∫": [(0.42, [("c", _INT)]), (0.38, [("c", _INT_UP)]), (0.55, [("c", _INT_SL)])],
    "∬": [(0.75, [("c", _shift(_INT, 0, 0.55)), ("c", _shift(_INT, 0.45, 0.55))]),
          (0.7, [("c", _shift(_INT_UP, 0, 0.5)), ("c", _shift(_INT_UP, 0.4, 0.5))]),
          (0.9, [("c", _shift(_INT_SL, 0, 0.6)), ("c", _shift(_INT_SL, 0.4, 0.6))])],
    "∮": [(0.6, [("c", _shift(_INT, 0.2, 0.6)), ("c", ellipse(0.5, 0.5, 0.42, 0.14))]),
          (0.5, [("c", _shift(_INT_UP, 0.1, 0.8)), ("c", ellipse(0.5, 0.5, 0.3, 0.11))]),
          (0.7, [("c", _shift(_INT_SL, 0.1, 0.8)), ("c", ellipse(0.5, 0.5, 0.36, 0.16))])],
    "∂": [(0.7, [("c", [(0.15, 0.2), (0.35, 0.03), (0.6, 0.0), (0.8, 0.12), (0.88, 0.4), (0.8, 0.72), (0.6, 0.95),
                        (0.35, 1.0), (0.15, 0.88), (0.12, 0.68), (0.3, 0.52), (0.6, 0.5), (0.85, 0.6)])]),
          (0.7, [("c", [(0.1, 0.12), (0.3, 0.0), (0.6, 0.02), (0.8, 0.25), (0.85, 0.55), (0.7, 0.88), (0.45, 1.0),
                        (0.2, 0.92), (0.12, 0.7), (0.28, 0.5), (0.55, 0.48), (0.8, 0.62)])]),
          (0.75, [("c", [(0.85, 0.58), (0.6, 0.45), (0.3, 0.5), (0.12, 0.75), (0.32, 0.98), (0.65, 0.95), (0.85, 0.72),
                         (0.9, 0.4), (0.75, 0.1), (0.5, 0.0), (0.28, 0.08)])])],
    "∈": [(0.75, [("c", _IN_C), ("p", [(0.14, 0.5), (0.8, 0.5)])]), (0.7, [("c", _IN_N), ("p", [(0.15, 0.5), (0.7, 0.5)])])],
    "∉": [(0.75, [("c", _IN_C), ("p", [(0.14, 0.5), (0.8, 0.5)]), ("p", [(0.75, -0.05), (0.3, 1.05)])]),
          (0.7, [("c", _IN_N), ("p", [(0.15, 0.5), (0.7, 0.5)]), ("p", [(0.85, 0.05), (0.15, 0.95)])]),
          (0.75, [("c", _IN_C), ("p", [(0.14, 0.5), (0.8, 0.5)]), ("p", [(0.55, -0.1), (0.45, 1.1)])])],
    "Π": [(0.8, [("p", [(0.08, 0.03), (0.92, 0.02)]), ("p", [(0.12, 0.03), (0.12, 1.0)]), ("p", [(0.88, 0.02), (0.88, 1.0)])]),
          (0.85, [("p", [(0.0, 0.05), (1.0, 0.03)]), ("p", [(0.22, 0.05), (0.2, 1.0)]), ("p", [(0.78, 0.04), (0.8, 1.0)])]),
          (0.8, [("p", [(0.12, 1.0), (0.12, 0.03), (0.88, 0.03), (0.88, 1.0)])]),
          (0.85, [("p", [(0.0, 0.04), (1.0, 0.04)]), ("c", [(0.25, 0.05), (0.24, 0.7), (0.15, 1.0)]),
                  ("c", [(0.72, 0.05), (0.74, 0.8), (0.85, 1.0)])])],
    "Ψ": [(0.85, [("c", _CUP_U), ("p", [(0.5, 0.0), (0.5, 1.0)])]),
          (0.85, [("c", _CUP_V), ("p", [(0.5, 0.0), (0.5, 1.0)])]),
          (0.75, [("c", [(0.05, 0.2), (0.12, 0.5), (0.5, 0.7), (0.88, 0.5), (0.95, 0.2)]), ("p", [(0.5, 0.05), (0.5, 1.0)])])],
    "Φ": [(0.85, [("c", ellipse(0.5, 0.5, 0.48, 0.28)), ("p", [(0.5, 0.0), (0.5, 1.0)])]),
          (0.75, [("c", ellipse(0.5, 0.5, 0.45, 0.33)), ("p", [(0.5, 0.0), (0.5, 1.0)])])],
    "ψ": [(0.8, [("c", [(0.0, 0.3), (0.08, 0.3), (0.12, 0.5), (0.2, 0.68), (0.5, 0.76), (0.8, 0.68), (0.92, 0.45), (0.95, 0.3)]),
                 ("p", [(0.5, 0.0), (0.5, 1.0)])]),
          (0.8, [("c", [(0.02, 0.3), (0.1, 0.55), (0.5, 0.72), (0.9, 0.55), (0.98, 0.3)]), ("p", [(0.5, 0.05), (0.5, 1.0)])]),
          (0.75, [("c", [(0.0, 0.32), (0.18, 0.62), (0.5, 0.7), (0.78, 0.6), (0.9, 0.3)]), ("c", [(0.6, 0.0), (0.5, 0.5), (0.4, 1.0)])])],
    "φ": [(0.8, [("c", ellipse(0.5, 0.5, 0.45, 0.22)), ("p", [(0.5, 0.0), (0.5, 1.0)])]),
          (0.65, [("c", ellipse(0.5, 0.47, 0.45, 0.26)), ("p", [(0.5, 0.0), (0.5, 1.0)])], _ASC_DESC),
          (0.75, [("c", ellipse(0.5, 0.48, 0.42, 0.25)), ("c", [(0.55, 0.0), (0.5, 0.5), (0.45, 1.0)])]),
          (0.8, [("c", _LOOPY)])],
    "ϕ": [(0.8, [("c", _LOOPY)]),
          (0.85, [("c", [(0.25, 0.3), (0.08, 0.5), (0.25, 0.7), (0.55, 0.7), (0.85, 0.55), (0.82, 0.32), (0.6, 0.3),
                         (0.52, 0.5), (0.5, 0.75), (0.48, 1.0)])]),
          (0.8, [("c", ellipse(0.5, 0.5, 0.45, 0.22)), ("p", [(0.5, 0.0), (0.5, 1.0)])]),
          (0.65, [("c", ellipse(0.5, 0.47, 0.45, 0.26)), ("p", [(0.5, 0.0), (0.5, 1.0)])], _ASC_DESC)],
    "δ": [(0.6, [("c", [(0.85, 0.08), (0.6, 0.0), (0.35, 0.05), (0.3, 0.2), (0.55, 0.38), (0.85, 0.6), (0.85, 0.85),
                        (0.55, 1.0), (0.2, 0.9), (0.12, 0.65), (0.35, 0.45), (0.55, 0.38)])]),
          (0.6, [("c", [(0.75, 0.02), (0.45, 0.0), (0.3, 0.1), (0.4, 0.28), (0.75, 0.5), (0.85, 0.75), (0.6, 1.0),
                        (0.3, 0.95), (0.15, 0.75), (0.3, 0.5), (0.6, 0.42)])])],
    "γ": [(0.7, [("c", [(0.0, 0.05), (0.15, 0.0), (0.3, 0.15), (0.5, 0.55), (0.4, 0.9), (0.5, 1.0), (0.6, 0.9),
                        (0.5, 0.55), (0.75, 0.15), (0.95, 0.0)])]),
          (0.7, [("c", [(0.0, 0.05), (0.2, 0.0), (0.35, 0.2), (0.5, 0.6), (0.45, 1.0)]), ("c", [(0.95, 0.0), (0.6, 0.4), (0.5, 0.6)])]),
          (0.7, [("p", [(0.0, 0.0), (0.5, 0.6), (1.0, 0.0)]), ("p", [(0.5, 0.6), (0.5, 1.0)])]),
          (0.7, [("c", [(0.0, 0.1), (0.12, 0.0), (0.28, 0.2), (0.45, 0.6), (0.48, 1.0), (0.42, 0.85), (0.55, 0.45),
                        (0.75, 0.12), (1.0, 0.0)])])],
    "μ": [(0.7, [("p", [(0.12, 0.0), (0.1, 1.0)]), ("c", [(0.12, 0.3), (0.3, 0.6), (0.6, 0.58), (0.85, 0.35)]),
                 ("c", [(0.85, 0.0), (0.86, 0.5), (0.97, 0.6)])]),
          (0.7, [("c", [(0.1, 1.0), (0.11, 0.5), (0.12, 0.0), (0.13, 0.4), (0.35, 0.6), (0.65, 0.55), (0.85, 0.3),
                        (0.86, 0.0), (0.87, 0.5), (0.98, 0.6)])]),
          (0.65, [("p", [(0.15, 0.0), (0.1, 1.0)]), ("c", [(0.14, 0.4), (0.3, 0.6), (0.55, 0.6), (0.82, 0.4), (0.85, 0.0)]),
                  ("p", [(0.85, 0.0), (0.88, 0.6)])])],
    "η": [(0.6, [("c", [(0.0, 0.08), (0.12, 0.0), (0.15, 0.15), (0.15, 0.6)]),
                 ("c", [(0.15, 0.2), (0.35, 0.03), (0.65, 0.0), (0.82, 0.15), (0.82, 1.0)])]),
          (0.6, [("c", [(0.12, 0.0), (0.12, 0.6), (0.13, 0.25), (0.4, 0.02), (0.75, 0.05), (0.85, 0.25), (0.85, 1.0)])]),
          (0.65, [("p", [(0.12, 0.0), (0.12, 0.6)]), ("c", [(0.12, 0.2), (0.4, 0.02), (0.8, 0.05), (0.85, 0.3), (0.8, 1.0)])])],
    "λ": [(0.7, [("c", [(0.1, 0.0), (0.3, 0.05), (0.55, 0.5), (0.9, 1.0)]), ("p", [(0.5, 0.4), (0.1, 1.0)])]),
          (0.7, [("c", [(0.05, 0.05), (0.25, 0.0), (0.45, 0.3), (0.7, 0.8), (0.95, 0.95)]), ("c", [(0.45, 0.45), (0.25, 0.75), (0.05, 1.0)])])],
    "π": [(0.9, [("c", [(0.0, 0.15), (0.2, 0.02), (1.0, 0.0)]), ("p", [(0.3, 0.03), (0.25, 1.0)]),
                 ("c", [(0.7, 0.02), (0.72, 0.8), (0.85, 1.0)])]),
          (0.85, [("p", [(0.0, 0.02), (1.0, 0.02)]), ("p", [(0.28, 0.02), (0.28, 1.0)]), ("p", [(0.72, 0.02), (0.72, 1.0)])])],
    "θ": [(0.6, [("c", ellipse(0.5, 0.5, 0.48, 0.5, n=11)), ("p", [(0.05, 0.5), (0.95, 0.5)])]),
          (0.6, [("c", ellipse(0.5, 0.5, 0.46, 0.5, n=11) + [(0.95, 0.5), (0.05, 0.5)])])],
    "Σ": [(0.8, [("p", [(0.95, 0.05), (0.0, 0.0), (0.55, 0.5), (0.0, 1.0), (1.0, 0.95)])]),
          (0.75, [("p", [(0.9, 0.0), (0.05, 0.0), (0.5, 0.5), (0.05, 1.0), (0.95, 1.0)])])],
    "Ω": [(0.9, [("c", [(0.0, 1.0), (0.3, 1.0), (0.18, 0.75), (0.1, 0.45), (0.2, 0.12), (0.5, 0.0), (0.8, 0.12), (0.9, 0.45),
                        (0.82, 0.75), (0.7, 1.0), (1.0, 1.0)])])],
    "Δ": [(0.9, [("p", [(0.5, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.0)])])],
}
# The usual extent (top, bottom; cap 700, y down) of a character the built data has none of.
FALLBACK_EXTENT = {"∂": (-720.0, 10.0), "∬": (-760.0, 180.0), "∮": (-760.0, 180.0), "∉": (-560.0, 40.0), "∈": (-520.0, 20.0)}


def extents(bank, chars) -> dict[str, tuple[float, float]]:
    ext = X.extents(bank, chars, own=False)
    return {c: ext.get(c, FALLBACK_EXTENT.get(c, (-700.0, 0.0))) for c in chars}


def form_samples(step: float, seed: int = 0, copies: int = COPIES_FORM) -> list[tuple[str, list[np.ndarray]]]:
    from src.glyphbank.bank import get_bank
    rng = np.random.default_rng(seed)
    ext = extents(get_bank(), "".join(FORMS))
    return [(c, pen_path(f, ext[c], step, rng, slant=0.18, width=(0.8, 1.2), turn=6.0, wobble=0.03, size=0.15, shift=0.05))
            for c, forms in FORMS.items() for f in forms for _ in range(copies)]


def varied(S: list[np.ndarray], rng, copies: int) -> list[list[np.ndarray]]:
    """copies drawings of a real sample with a random slant, width and size about its middle."""
    out = []
    mid = np.concatenate(S)[:, 1].mean()
    for _ in range(copies):
        sh, sx, k = rng.normal(0, 0.12), rng.uniform(0.85, 1.15), rng.uniform(0.9, 1.1)
        out.append([np.c_[(s[:, 0] - sh * (s[:, 1] - mid)) * sx * k, mid + (s[:, 1] - mid) * k] for s in S])
    return out


# ---- data ---------------------------------------------------------------------------------------
def _raster(S):
    return (rz.rasterise(S, CAP) * 255).astype(np.uint8)


def images(items, workers: int) -> np.ndarray:
    with mp.get_context("spawn").Pool(workers) as pool:
        return np.stack(pool.map(_raster, [S for _, S in items], chunksize=256))


def plucoll(split: str) -> list[tuple[str, list[np.ndarray]]]:
    with open(X.OUT_JSON) as f:
        meta = json.load(f)
    with np.load(X.OUT_NPZ) as z:
        d = {k: z[k] for k in z.files}
    out = []
    for k in range(len(d["n"])):
        w = meta["writers"][d["writer"][k]]
        if meta["source"][w] != "plucoll-1994" or meta["split"][w] != split:
            continue
        n = d["n"][k]
        p, s = d["pts"][k, :n].astype(np.float64), d["sids"][k, :n]
        out.append((meta["chars"][d["char"][k]], [p[s == j] for j in range(int(s.max()) + 1) if (s == j).any()]))
    return out


def omniglot(step: float, train: bool) -> list[tuple[str, list[np.ndarray], str]]:
    from src.glyphbank.bank import get_bank
    samples, _ = X.omniglot(get_bank(), step)
    return [(s["char"], s["strokes"], s["writer"]) for s in samples
            if (int(s["writer"][-2:]) in OMNIGLOT_TRAIN) == train]


def build(classes: list[str], workers: int, seed: int = 0):
    from src.glyphbank.bank import get_bank
    t0 = time.time()
    c2i = {c: i for i, c in enumerate(classes)}
    step = X.uji_step(get_bank())
    bank = rz.build_data(classes, copies=4, workers=workers)
    print(f"glyph bank: { {k: len(v[0]) for k, v in bank.items()} } [{time.time() - t0:.0f}s]", flush=True)
    rng = np.random.default_rng(seed)
    extra = [(c, S) for c, S in plucoll("train") if c in c2i]
    extra += [(c, V) for c, S, _ in omniglot(step, True) if c in c2i for V in varied(S, rng, COPIES_REAL)]
    forms = form_samples(step, seed)
    extra += forms
    Xe = images(extra, workers)
    ye = np.array([c2i[c] for c, _ in extra])
    print(f"PluColl + Omniglot + forms: {len(extra)} images ({len(forms)} from forms) [{time.time() - t0:.0f}s]", flush=True)
    Xtr = np.concatenate([bank["train"][0], Xe])
    ytr = np.concatenate([bank["train"][1], ye])
    return {"train": (Xtr, ytr), "val": bank["val"], "test": bank["test"]}, step


# ---- use ----------------------------------------------------------------------------------------
class Reader:
    """The broad reader: probs(images) -> (n, classes), like audit.FoldEnsemble."""

    def __init__(self, path: str = CKPT, device: str = "cpu"):
        self.r = rz.Recognizer(path, device)
        self.classes, self.device = self.r.classes, device

    def probs(self, imgs: np.ndarray) -> np.ndarray:
        from src.pipeline.audit import softmax
        return softmax(self.r.net, imgs, self.device)


def read_rates(P: np.ndarray, classes: list[str], labels: list[str]) -> tuple[float, dict]:
    """Overall and per-character share of top readings in the label's look-alike group."""
    top = [classes[k] for k in P.argmax(1)]
    ok = np.array([rz.lenient_group(t) == rz.lenient_group(c) for t, c in zip(top, labels)])
    per = {}
    for c in dict.fromkeys(labels):
        m = np.array([x == c for x in labels])
        per[c] = round(float(ok[m].mean()), 3)
    return round(float(ok.mean()), 4), per


def report(net, classes, data, step, device, workers) -> dict:
    """The broad reader and the judge on what neither trained on."""
    from src.pipeline.audit import softmax
    from src.v2 import ocr_check
    judge = rz.Recognizer(device=device)
    sets = {}
    for k in ("val", "test"):
        Xb, yb = data[k]
        sets[f"glyph bank {k} writers"] = (Xb, [classes[i] for i in yb])
    plc = plucoll("val")
    sets["PluColl val writers"] = (images(plc, workers), [c for c, _ in plc])
    for alpha in ("greek", "latin"):
        om = [(c, S) for c, S, w in omniglot(step, False) if alpha in w]
        sets[f"Omniglot {alpha}, drawers 15-20"] = (images(om, workers), [c for c, _ in om])
    from src.glyphbank.bank import get_bank
    rng = np.random.default_rng(12345)
    ext = extents(get_bank(), ocr_check.TARGETS)
    hand = [(c, pen_path(ocr_check.HAND[c], ext[c], step, rng)) for c in ocr_check.TARGETS for _ in range(ocr_check.VARIANTS)]
    sets["ocr_check.HAND pen paths"] = (images(hand, workers), [c for c, _ in hand])
    out = {}
    for name, (Xs, labels) in sets.items():
        ob, pb = read_rates(softmax(net, Xs, device), classes, labels)
        oj, pj = read_rates(softmax(judge.net, Xs, device), judge.classes, labels)
        out[name] = {"n": len(labels), "broad": ob, "judge": oj}
        if name.startswith(("Omniglot greek", "ocr_check")):
            out[name]["per_char"] = {c: {"broad": pb[c], "judge": pj[c]} for c in pb}
        print(f"{name:34s} {len(labels):6d}  broad {ob:6.1%}  judge {oj:6.1%}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--role", default="grade", choices=list(ROLES))
    args = ap.parse_args()
    import torch

    from src import charset as cs
    t0 = time.time()
    path, variant, seed, suffix = ROLES[args.role]
    classes = cs.all_chars()
    data, step = build(classes, args.workers, seed=seed)
    net = rz.train(classes, data, epochs=args.epochs, device=args.device, variant=variant, seed=seed)
    rep = report(net, classes, data, step, args.device, args.workers)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"model": net.state_dict(), "classes": classes, "img": rz.IMG, "frame": [rz.TOP, rz.BOTTOM],
                "variant": variant, "role": args.role, "report": rep, "train_images": len(data["train"][1]),
                "omniglot_train_drawers": list(OMNIGLOT_TRAIN), "forms": {c: len(f) for c, f in FORMS.items()}}, path)
    out = REPORT.format(suffix)
    with open(out, "w") as f:
        json.dump({"checkpoint": os.path.relpath(path, ROOT), "role": args.role, "design": variant,
                   "train_images": len(data["train"][1]), "forms": {c: len(f) for c, f in FORMS.items()},
                   "copies_per_form": COPIES_FORM, "held_out": rep}, f, ensure_ascii=False, indent=1)
    print(f"saved {path}, {out} [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
