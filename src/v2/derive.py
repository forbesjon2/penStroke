"""Characters made from other characters' pen paths: more data for those the model writes worst.

    python -m src.v2.derive              # -> data/processed/v2_derived.npz, v2_derived.json
    python -m src.v2.derive --sheet      # and results/v2/derived-sheet.png (kept and dropped)

A recipe takes a writer's own samples of other characters (real pen paths, as recorded, from a
2.x data file: src/v2/data.py --out), turns, mirrors or shears them, and places them in the
target's box, in writing order. ∀ is the writer's A turned upside down, ∃ their E mirrored,
÷ their ":" with their "-" between the dots, ± a "+" over a "-", Σ a "-", a ">" and a "-" (or
their M on its side), ∞ their 8 on its side, ∂ their 6 mirrored, ε their 3 mirrored, M their W
upside down. A part can come from another recipe: "+" is two of the writer's "-", one turned
upright. Each part keeps the writer's own point spacing, and parts are placed with a little
jitter, so the variants of one writer differ.

Each result is also tried scaled and moved to where that character usually sits (the median top
and bottom of the data's samples of it: the glyph bank's built ones, or else the writers' own);
the OCR reads both, and the better reading is the one kept.

Every result is read by the broad reader's filter twin (src/v2/reader.py --role filter, an OCR
kept apart from the judge and the broad reader that grade the models, which knows the usual
handwritten forms of the calculus and Greek symbols, not only the glyph bank's one design of
each) and kept only if it reads as its target: the
probability of the target's look-alike group (src/eval/recognizer.LOOKALIKES) at least KEEP_P.
Characters that differ only in size or detail get some leeway (SIMILAR: φ read as Φ, Δ as △,
ω as w): such a result is kept if the target and its similar characters together have KEEP_P
and the target alone at least MIN_OWN_P.
Writers of every split get them, as with the glyph bank's built characters (training uses the
train split's only). The results join the training data as built samples (not the writer's own:
never used as style samples): src/v2/data.py --derived.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import time

import numpy as np

from src.eval import recognizer as rz
from src.v2 import charset as cs2
from src.v2 import data as D
from src.v2.extra import resample

PROC = D.PROC
SRC = os.path.join(PROC, "v2_chars-2.1.npz")
OUT_NPZ = os.path.join(PROC, "v2_derived.npz")
OUT_JSON = os.path.join(PROC, "v2_derived.json")
SHEET = os.path.join(D.ROOT, "results", "v2", "derived-sheet.png")

CAP = 700.0
A = -0.43                 # math axis, cap heights (x right, y down, baseline 0)
W = 0.6                   # operator width
XH = -0.55                # x-height
VARIANTS = 6              # tries per writer and character
KEEP_P = 0.7              # the OCR's probability of the target's look-alike group, to keep
JITTER = 0.015            # placement jitter of a part, cap heights
SIZE_JITTER = 0.04        # and of its size (log)
MAX_DEPTH = 2             # parts made by recipes, made by recipes
MIN_OWN_P = 0.1           # with SIMILAR's leeway, the target's own group still needs this much

# near-identical characters (same shape at another size, or a detail apart): each group's
# characters count for each other in the keep rule (not in grading, src/eval/recognizer)
SIMILAR = ["φϕΦ", "ψΨ", "⊂cC", "⊃⊇", "∈€εϵ", "ωw", "ηn", "γy", "ιıi", "κₖk", "‘’´'", "“”″\"",
           "Δ△∆", "Λ∧", "Γ⌈", "ĐÐ", "¡i;", "ŁĹL", "łtl", "∂ò", "μu", "Π∏∩", "∫ƒ"]


# ---- parts --------------------------------------------------------------------------------------
def G(src: str, box, fit: str = "h", *ops):
    """The writer's `src` (own sample, or else its recipe), transformed by ops, fitted to box
    (x0, y0, x1, y1 in cap heights): fit "h" its height, "w" its width, "in" inside, "box" both."""
    return ("g", src, tuple(box), fit, ops)


def L(a, b):
    """The writer's "-" drawn from a to b (cap heights): its own sweep and wobble."""
    return ("l", tuple(a), tuple(b))


def Dot(at):
    """The writer's "." centred at a point (cap heights)."""
    return ("d", tuple(at))


def op_box(h=0.6, w=W, cy=A, x0=0.0):
    return (x0, cy - h / 2, x0 + w, cy + h / 2)


CAPB = (0.0, -1.0, 0.7, 0.0)              # a capital's box
SMALL = (0.0, XH, 0.5, 0.0)               # a lowercase letter's


def stacked(ch: str, gap: float, w: float = W):
    """Two of ch, one above the other, about the axis."""
    return [G(ch, (0, A - gap - 0.1, w, A - gap + 0.1), "box"), G(ch, (0, A + gap - 0.1, w, A + gap + 0.1), "box")]


def bars(*ys, x0=0.0, x1=W):
    return [L((x0, y), (x1, y)) for y in ys]


def double_struck(ch: str, x: float, y0: float = -0.97, y1: float = -0.03):
    return [G(ch, CAPB, "box"), L((x, y0), (x, y1))]


# target -> alternatives, each a list of parts in writing order
RECIPES: dict[str, list[list]] = {
    # operators and relations, from the writer's "-", ".", ":", "<", ">"
    "−": [bars(A)],
    "+": [[L((0, A), (W, A)), L((W / 2, A - W / 2), (W / 2, A + W / 2))],
          [G("x", op_box(0.62, 0.62), "box", ("rot", 45))]],
    "=": [bars(A - 0.135, A + 0.135)],
    "≡": [bars(A - 0.22, A, A + 0.22)],
    "±": [[G("+", (0, -0.98, W, -0.38), "h"), L((0, -0.08), (W, -0.08))]],
    "∓": [[L((0, -0.9), (W, -0.9)), G("+", (0, -0.7, W, -0.1), "h")]],
    "÷": [[L((0, A), (W, A)), G(":", (W / 2 - 0.08, A - 0.3, W / 2 + 0.08, A + 0.3), "h")],
          [Dot((W / 2, A - 0.22)), L((0, A), (W, A)), Dot((W / 2, A + 0.22))]],
    "×": [[G("x", op_box(0.5, 0.5), "h")], [G("X", op_box(0.5, 0.5), "h")],
          [G("+", op_box(0.62, 0.62), "box", ("rot", 45))]],
    "≠": [[*bars(A - 0.135, A + 0.135), L((0.46, A - 0.34), (0.14, A + 0.34))]],
    "≤": [[G("<", (0.05, A - 0.42, W - 0.05, A + 0.1), "h"), L((0.05, A + 0.28), (W - 0.05, A + 0.28))]],
    "≥": [[G(">", (0.05, A - 0.42, W - 0.05, A + 0.1), "h"), L((0.05, A + 0.28), (W - 0.05, A + 0.28))]],
    "≪": [[G("<", (0.0, A - 0.25, 0.3, A + 0.25), "h"), G("<", (0.28, A - 0.25, 0.58, A + 0.25), "h")]],
    "≫": [[G(">", (0.0, A - 0.25, 0.3, A + 0.25), "h"), G(">", (0.28, A - 0.25, 0.58, A + 0.25), "h")]],
    "~": [[G("S", op_box(0.2, W), "box", ("rot", -90), "flip")], [G("s", op_box(0.2, W), "box", ("rot", -90), "flip")]],
    "≈": [stacked("~", 0.13)],
    "≃": [[G("~", (0, A - 0.27, W, A - 0.07), "box"), L((0, A + 0.13), (W, A + 0.13))]],
    "≅": [[G("~", (0, A - 0.4, W, A - 0.2), "box"), *bars(A - 0.02, A + 0.2)]],
    "∞": [[G("8", (0, A - 0.21, 0.85, A + 0.21), "box", ("rot", 90))],
          [G("8", (0, A - 0.21, 0.85, A + 0.21), "box", ("rot", -90))]],
    "∴": [[Dot((W / 2, -0.62)), Dot((0.08, -0.08)), Dot((W - 0.08, -0.08))]],
    "∵": [[Dot((0.08, -0.62)), Dot((W - 0.08, -0.62)), Dot((W / 2, -0.08))]],
    "⋮": [[Dot((0.05, -0.8)), Dot((0.05, -0.45)), Dot((0.05, -0.1))]],
    "…": [[Dot((0.05, -0.03)), Dot((0.35, -0.03)), Dot((0.65, -0.03))]],
    "⋯": [[Dot((0.05, A)), Dot((0.35, A)), Dot((0.65, A))]],
    "·": [[Dot((0.05, A))]],
    "°": [[G("o", (0, -1.0, 0.28, -0.72), "h")], [G("0", (0, -1.0, 0.2, -0.7), "h")]],
    "∘": [[G("o", op_box(0.3, 0.3), "h")]],
    "′": [[G("'", (0, -1.0, 0.2, -0.62), "h")]],
    "″": [[G("'", (0, -1.0, 0.2, -0.62), "h"), G("'", (0.16, -1.0, 0.36, -0.62), "h")], [G('"', (0, -1.0, 0.4, -0.62), "h")]],
    "|": [[L((0.05, -1.0), (0.05, 0.15))]],
    "‖": [[L((0.05, -1.0), (0.05, 0.15)), L((0.22, -1.0), (0.22, 0.15))]],
    "/": [[L((0.48, -1.0), (0.0, 0.1))]],
    "\\": [[L((0.0, -1.0), (0.48, 0.1))]],
    "_": [[L((0, 0.12), (W, 0.12))]],
    "¬": [[L((0, A - 0.1), (W, A - 0.1)), L((W, A - 0.1), (W, A + 0.16))],
          [G("L", (0, A - 0.12, W, A + 0.18), "box", "rot180")]],
    "→": [[L((0, A), (0.8, A)), G(">", (0.6, A - 0.17, 0.82, A + 0.17), "box")]],
    "←": [[L((0.02, A), (0.82, A)), G("<", (0, A - 0.17, 0.22, A + 0.17), "box")]],
    "↔": [[L((0.02, A), (0.98, A)), G("<", (0, A - 0.17, 0.22, A + 0.17), "box"), G(">", (0.78, A - 0.17, 1.0, A + 0.17), "box")]],
    "⇒": [[*bars(A - 0.1, A + 0.1, x1=0.75), G(">", (0.58, A - 0.26, 0.88, A + 0.26), "box")]],
    "⇐": [[*bars(A - 0.1, A + 0.1, x0=0.13, x1=0.88), G("<", (0.0, A - 0.26, 0.3, A + 0.26), "box")]],
    "⇔": [[*bars(A - 0.1, A + 0.1, x0=0.1, x1=0.9), G("<", (0.0, A - 0.26, 0.3, A + 0.26), "box"),
           G(">", (0.7, A - 0.26, 1.0, A + 0.26), "box")]],
    "↑": [[L((0.17, 0.02), (0.17, -0.95)), G(">", (0.0, -1.0, 0.34, -0.72), "box", ("rot", -90))]],
    "↓": [[L((0.17, -0.98), (0.17, 0.0)), G(">", (0.0, -0.28, 0.34, 0.04), "box", ("rot", 90))]],
    # sets and logic, from letters and digits
    "∀": [[G("A", (0, -1, 0.75, 0), "h", "rot180")]],
    "∃": [[G("E", (0, -1, 0.7, 0), "h", "mirror")]],
    "∄": [[G("∃", (0, -1, 0.7, 0), "h"), L((0.62, -1.12), (0.08, 0.12))]],
    "∈": [[G("C", (0, A - 0.3, 0.45, A + 0.3), "box"), L((0.03, A), (0.4, A))],
          [G("c", (0, A - 0.3, 0.45, A + 0.3), "box"), L((0.03, A), (0.4, A))]],
    "∉": [[G("∈", (0, A - 0.3, 0.45, A + 0.3), "box"), L((0.4, A - 0.42), (0.05, A + 0.42))]],
    "∋": [[G("C", (0, A - 0.3, 0.45, A + 0.3), "box", "mirror"), L((0.05, A), (0.42, A))]],
    "⊂": [[G("C", (0, A - 0.3, 0.45, A + 0.3), "box")], [G("c", (0, A - 0.3, 0.45, A + 0.3), "box")]],
    "⊃": [[G("C", (0, A - 0.3, 0.45, A + 0.3), "box", "mirror")], [G("c", (0, A - 0.3, 0.45, A + 0.3), "box", "mirror")]],
    "⊆": [[G("C", (0, A - 0.4, 0.45, A + 0.12), "box"), L((0, A + 0.3), (0.45, A + 0.3))]],
    "⊇": [[G("C", (0, A - 0.4, 0.45, A + 0.12), "box", "mirror"), L((0, A + 0.3), (0.45, A + 0.3))]],
    "∪": [[G("U", (0, A - 0.3, 0.5, A + 0.3), "box")]],
    "∩": [[G("U", (0, A - 0.3, 0.5, A + 0.3), "box", "rot180")]],
    "∧": [[G("V", op_box(0.55, 0.5), "box", "flip")], [G("v", op_box(0.55, 0.5), "box", "flip")]],
    "∨": [[G("V", op_box(0.55, 0.5), "box")], [G("v", op_box(0.55, 0.5), "box")]],
    "⊥": [[G("T", (0, -0.8, 0.7, 0), "box", "flip")]],
    "∠": [[G("L", (0, -0.75, 0.75, 0), "box", ("shear", 0.75))]],
    "∅": [[G("0", (0.08, -0.95, 0.62, 0.03), "h"), L((0.72, -1.08), (-0.02, 0.16))],
          [G("O", (0.05, -0.95, 0.65, 0.03), "h"), L((0.75, -1.08), (-0.02, 0.16))]],
    "∂": [[G("6", (0, -1, 0.6, 0), "h", "mirror")]],
    "∇": [[L((0, -1), (0.75, -1)), G("V", (0, -1, 0.75, 0), "box")]],
    "∫": [[G("S", (0, -1.15, 0.36, 0.3), "box")], [G("s", (0, -1.15, 0.36, 0.3), "box")],
          [G("f", (0, -1.15, 0.4, 0.3), "box", "nobar")], [G("j", (0, -1.15, 0.36, 0.3), "box", "nodot")]],
    "∬": [[G("∫", (0, -1.15, 0.36, 0.3), "box"), G("∫", (0.3, -1.15, 0.66, 0.3), "box")]],
    "∮": [[G("∫", (0, -1.15, 0.36, 0.3), "box"), G("o", (0.03, -0.55, 0.33, -0.25), "h")]],
    "ℕ": [double_struck("N", 0.13)], "ℝ": [double_struck("R", 0.12)],
    "ℤ": [[G("Z", CAPB, "box"), L((0.53, -0.98), (0.03, -0.02))]],
    "ℚ": [[G("Q", CAPB, "box"), L((0.1, -0.75), (0.1, -0.25))]], "ℂ": [[G("C", CAPB, "box"), L((0.1, -0.75), (0.1, -0.25))]],
    "ℏ": [[G("h", (0, -1, 0.55, 0), "h"), L((-0.05, -0.68), (0.35, -0.86))]],
    # Greek, from letters and digits
    "Σ": [[L((0, -1), (0.7, -1)), G(">", (0.02, -1, 0.5, 0), "box"), L((0, 0), (0.7, 0))],
          [G("M", CAPB, "box", ("rot", -90), "rev")]],
    "Π": [[L((0.08, -1), (0.08, 0)), L((0, -1), (0.75, -1)), L((0.67, -1), (0.67, 0))],
          [L((0.05, -1), (0.05, 0)), L((0.05, -1), (0.7, -1)), L((0.7, -1), (0.7, 0))]],
    "Δ": [[G("V", (0, -1, 0.75, 0), "box", "flip"), L((0, 0), (0.75, 0))]],
    "Λ": [[G("V", CAPB, "box", "flip")]],
    "Γ": [[G("L", (0, -1, 0.6, 0), "box", "flip")]],
    "Ξ": [[L((0, -1), (0.7, -1)), L((0.12, -0.5), (0.58, -0.5)), L((0, 0), (0.7, 0))]],
    "Θ": [[G("O", CAPB, "h"), L((0.15, -0.5), (0.55, -0.5))]],
    "Φ": [[G("O", (0.05, -0.85, 0.65, -0.15), "box"), L((0.35, -1.05), (0.35, 0.05))]],
    "Ψ": [[G("U", (0, -1, 0.7, -0.35), "box"), L((0.35, -1.05), (0.35, 0.02))],
          [G("V", (0, -1, 0.7, -0.3), "box"), L((0.35, -1.05), (0.35, 0.02))]],
    "θ": [[G("0", (0, -1, 0.5, 0), "h"), L((0.04, -0.5), (0.46, -0.5))]],
    "φ": [[G("o", (0, XH, 0.55, 0), "box"), L((0.27, -0.85), (0.27, 0.35))],
          [G("0", (0.02, -0.62, 0.52, 0.02), "box"), L((0.27, -0.85), (0.27, 0.35))]],
    "ϕ": [[G("o", (0, XH, 0.55, 0), "box"), L((0.27, -0.85), (0.27, 0.35))],
          [G("0", (0.02, -0.62, 0.52, 0.02), "box"), L((0.27, -0.85), (0.27, 0.35))]],
    "ψ": [[G("U", (0, -0.6, 0.55, -0.1), "box"), L((0.27, -0.85), (0.27, 0.35))],
          [G("u", (0, -0.6, 0.55, -0.1), "box"), L((0.27, -0.85), (0.27, 0.35))]],
    "λ": [[G("y", (0, -1, 0.6, 0), "box", "flip")]],
    "χ": [[G("x", (0, XH, 0.5, 0.35), "box")]],
    "ε": [[G("3", SMALL, "box", "mirror")]],
    "ϵ": [[G("c", SMALL, "box"), L((0.03, -0.27), (0.35, -0.27))]],
    "π": [[L((0, XH), (0.6, XH)), L((0.15, XH), (0.12, 0)), L((0.45, XH), (0.48, 0))]],
    "μ": [[L((0.06, XH), (0.02, 0.35)), G("u", (0.05, XH, 0.55, 0), "box")]],
    "ν": [[G("v", SMALL, "h")]],
    "κ": [[G("K", SMALL, "h")]],
    "τ": [[G("T", SMALL, "h")]],
    "ι": [[G("i", (0, XH, 0.2, 0), "h", "nodot")]],
    "σ": [[G("o", (0, XH, 0.45, 0), "box"), L((0.25, XH), (0.62, XH))]],
    "η": [[G("n", SMALL, "box"), L((0.46, -0.05), (0.46, 0.35))]],
    "ω": [[G("w", SMALL, "h")]],
    "δ": [[G("6", (0, -1, 0.5, 0), "h")]],
    "γ": [[G("y", (0, XH, 0.5, 0.4), "box")]],
    # Latin-1 and the rest, from letters
    "ø": [[G("o", SMALL, "h"), L((0.55, -0.68), (-0.05, 0.12))]],
    "Ø": [[G("O", CAPB, "h"), L((0.78, -1.1), (-0.05, 0.12))]],
    "æ": [[G("a", (0, XH, 0.45, 0), "h"), G("e", (0.33, XH, 0.78, 0), "h")]],
    "Æ": [[G("A", (0, -1, 0.65, 0), "h"), G("E", (0.48, -1, 1.0, 0), "h")]],
    "œ": [[G("o", (0, XH, 0.45, 0), "h"), G("e", (0.36, XH, 0.81, 0), "h")]],
    "Œ": [[G("O", (0, -1, 0.65, 0), "h"), G("E", (0.55, -1, 1.05, 0), "h")]],
    "©": [[G("O", (0, -1.0, 1.0, 0), "h"), G("c", (0.32, -0.7, 0.68, -0.3), "h")]],
    "®": [[G("O", (0, -1.0, 1.0, 0), "h"), G("R", (0.32, -0.75, 0.68, -0.25), "h")]],
    "™": [[G("T", (0, -1, 0.35, -0.6), "h"), G("M", (0.38, -1, 0.85, -0.6), "h")]],
    "‹": [[G("<", (0, -0.5, 0.25, -0.1), "h")]], "›": [[G(">", (0, -0.5, 0.25, -0.1), "h")]],
    "«": [[G("<", (0, -0.5, 0.25, -0.1), "h"), G("<", (0.22, -0.5, 0.47, -0.1), "h")]],
    "»": [[G(">", (0, -0.5, 0.25, -0.1), "h"), G(">", (0.22, -0.5, 0.47, -0.1), "h")]],
    "‘": [[G(",", (0, -1, 0.15, -0.7), "h", "rot180")]],
    "“": [[G(",", (0, -1, 0.15, -0.7), "h", "rot180"), G(",", (0.18, -1, 0.33, -0.7), "h", "rot180")]],
    "”": [[G(",", (0, -1, 0.15, -0.7), "h"), G(",", (0.18, -1, 0.33, -0.7), "h")]],
    "„": [[G(",", (0, -0.1, 0.15, 0.2), "h"), G(",", (0.18, -0.1, 0.33, 0.2), "h")]],
    "¥": [[G("Y", CAPB, "h"), *bars(-0.42, -0.24, x0=0.12, x1=0.58)]],
    "‰": [[G("%", CAPB, "h"), G("o", (0.72, -0.3, 0.95, 0), "h")]],
    "¢": [[G("c", SMALL, "h"), L((0.25, -0.7), (0.25, 0.15))]],
    "†": [[L((0.25, -1.0), (0.25, 0.2)), L((0, -0.65), (0.5, -0.65))]],
    "‡": [[L((0.25, -1.0), (0.25, 0.2)), L((0, -0.7), (0.5, -0.7)), L((0, -0.2), (0.5, -0.2))]],
    "¦": [[L((0.05, -1.0), (0.05, -0.55)), L((0.05, -0.35), (0.05, 0.15))]],
    "¿": [[G("?", (0, -0.75, 0.5, 0.25), "h", "rot180")]],
    "¡": [[G("!", (0, -0.75, 0.2, 0.25), "h", "rot180")]],
    # the weakest of the writers' own characters, from others
    "!": [[G("¡", (0, -1, 0.2, 0), "h", "rot180")]],
    "?": [[G("¿", (0, -1, 0.5, 0), "h", "rot180")]],
    ")": [[G("(", (0, -1, 0.3, 0.18), "h", "mirror")]],
    "(": [[G(")", (0, -1, 0.3, 0.18), "h", "mirror")]],
    ":": [[Dot((0.05, -0.45)), Dot((0.05, -0.04))]],
    ";": [[Dot((0.07, -0.45)), G(",", (0, -0.1, 0.15, 0.2), "h")]],
    "%": [[G("o", (0, -1, 0.25, -0.7), "h"), L((0.62, -1.02), (0.05, 0.02)), G("o", (0.42, -0.3, 0.67, 0), "h")],
          [G("0", (0, -1, 0.2, -0.65), "h"), L((0.62, -1.02), (0.05, 0.02)), G("0", (0.45, -0.35, 0.65, 0), "h")]],
    "M": [[G("W", CAPB, "box", "rot180")]],
    "W": [[G("M", CAPB, "box", "rot180")]],
    "I": [[L((0.1, -1), (0.1, 0))], [L((0, -1), (0.4, -1)), L((0.2, -1), (0.2, 0)), L((0, 0), (0.4, 0))]],
    "E": [[L((0, -1), (0, 0)), L((0, -1), (0.55, -1)), L((0, -0.5), (0.45, -0.5)), L((0, 0), (0.55, 0))]],
    "X": [[L((0, -1), (0.65, 0)), L((0.65, -1), (0, 0))], [G("x", CAPB, "box")]],
    "x": [[G("X", SMALL, "box")], [L((0, XH), (0.45, 0)), L((0.45, XH), (0, 0))]],
    "A": [[G("V", CAPB, "box", "flip"), L((0.15, -0.4), (0.55, -0.4))]],
    "R": [[G("P", (0, -1, 0.6, 0), "box"), L((0.22, -0.48), (0.62, 0))]],
    "m": [[G("w", SMALL, "box", "rot180")], [G("n", (0, XH, 0.38, 0), "box"), G("n", (0.3, XH, 0.68, 0), "box")]],
    "a": [[G("o", (0, XH, 0.45, 0), "box"), L((0.47, XH), (0.47, 0))], [G("d", (0, XH, 0.5, 0), "box")]],
    "u": [[G("n", SMALL, "box", "rot180")]],
    "n": [[G("u", SMALL, "box", "rot180")]],
}


# ---- geometry -------------------------------------------------------------------------------------
def _rot(S, deg):
    t = math.radians(deg)
    R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    return [p @ R.T for p in S]                       # y down: positive turns clockwise


def usual_direction(S):
    """Straight strokes run the usual way after a mirror or turn: left to right, top to bottom."""
    out = []
    for p in S:
        if len(p) > 1:
            d = p[-1] - p[0]
            arc = float(np.hypot(*np.diff(p, axis=0).T).sum())
            if np.hypot(*d) > 0.8 * arc and ((abs(d[0]) > 2 * abs(d[1]) and d[0] < 0)
                                              or (abs(d[1]) > 2 * abs(d[0]) and d[1] < 0)):
                p = p[::-1]
        out.append(p)
    return out


def drop_marks(S):
    """The letter without the strokes above it (the dot of an i): the top cluster of small
    strokes with the widest clear gap below it (symbols.SymbolBuilder.split_marks' rule)."""
    if len(S) < 2:
        return S
    tops = [p[:, 1].min() for p in S]
    bottoms = [p[:, 1].max() for p in S]
    size = [np.ptp(p[:, 1]) for p in S]
    order = np.argsort(bottoms)
    best, best_gap = 0, 0.03 * CAP
    for k in range(1, len(S)):
        top, rest = order[:k], order[k:]
        if max(size[i] for i in top) > 0.4 * CAP:
            break
        gap = min(tops[i] for i in rest) - max(bottoms[i] for i in top)
        if gap > best_gap:
            best, best_gap = k, gap
    marks = set(order[:best].tolist())
    return [p for i, p in enumerate(S) if i not in marks] or S


def transform(S, ops):
    for op in ops:
        if op == "rot180":                            # turned, and each stroke drawn from its other end
            S = [-p[::-1] for p in S]
        elif op == "mirror":
            S = usual_direction([p * np.array([-1.0, 1.0]) for p in S])
        elif op == "flip":
            S = usual_direction([p * np.array([1.0, -1.0]) for p in S])
        elif op == "rev":
            S = [p[::-1] for p in S[::-1]]
        elif op == "nodot":
            S = drop_marks(S)
        elif op == "nobar":                           # an f or t without its crossbar
            S = [p for p in S if not (np.ptp(p[:, 0]) > 2 * np.ptp(p[:, 1]) and np.ptp(p[:, 0]) < 0.6 * CAP)] or S
        elif op[0] == "rot":
            S = usual_direction(_rot(S, op[1]))
        elif op[0] == "shear":                        # the top leans right by op[1] of the height
            S = [np.c_[p[:, 0] - op[1] * p[:, 1], p[:, 1]] for p in S]
        else:
            raise ValueError(op)
    return S


def spacing(S) -> float:
    d = np.concatenate([np.hypot(*np.diff(p, axis=0).T) for p in S if len(p) > 1] or [np.array([10.0])])
    d = d[d > 1e-6]
    return float(np.median(d)) if len(d) else 10.0


def fit(S, box, mode, rng):
    x0, y0, x1, y1 = (v * CAP for v in box)
    k = math.exp(rng.normal(0, SIZE_JITTER))
    cx = (x0 + x1) / 2 + rng.normal(0, JITTER * CAP)
    cy = (y0 + y1) / 2 + rng.normal(0, JITTER * CAP)
    w, h = (x1 - x0) * k, (y1 - y0) * k
    P = np.concatenate(S)
    (bx0, by0), (bx1, by1) = P.min(0), P.max(0)
    bw, bh = max(bx1 - bx0, 1.0), max(by1 - by0, 1.0)
    if mode == "box":
        kx, ky = w / bw, h / bh
        kx, ky = min(kx, 3 * ky), min(ky, 3 * kx)     # a thin part stays thin
    elif mode == "h":
        kx = ky = h / bh
    elif mode == "w":
        kx = ky = w / bw
    else:                                             # "in"
        kx = ky = min(w / bw, h / bh)
    return [np.c_[(p[:, 0] - (bx0 + bx1) / 2) * kx + cx, (p[:, 1] - (by0 + by1) / 2) * ky + cy] for p in S]


def dash_path(S):
    """A "-" sample as a path from (0, 0) to (1, 0): its main left-to-right sweep (no lead-in curl
    or end flick, which on a long line would show as hooks), at most 6% off the line."""
    s = max(S, key=lambda a: np.ptp(a[:, 0]))
    if s[-1, 0] < s[0, 0]:
        s = s[::-1]
    i1 = int(np.argmax(s[:, 0]))
    i0 = int(np.argmin(s[: i1 + 1, 0]))
    s = s[i0: i1 + 1]
    if len(s) < 2:
        return np.array([[0.0, 0.0], [1.0, 0.0]])
    v = s[-1] - s[0]
    Ln = max(float(np.hypot(*v)), 1e-6)
    a = -math.atan2(v[1], v[0])
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    n = ((s - s[0]) @ R.T) / Ln
    n[:, 0] = np.clip(np.maximum.accumulate(n[:, 0]), 0.0, 1.0)
    dev = np.abs(n[:, 1]).max()
    if dev > 0.06:
        n[:, 1] *= 0.06 / dev
    return n


# ---- making ---------------------------------------------------------------------------------------
class Maker:
    """Recipes for one writer, from their own samples {char: [strokes, ...]}."""

    def __init__(self, own: dict, rng: np.random.Generator):
        self.own, self.rng = own, rng

    def sample(self, ch):
        S = self.own[ch][self.rng.integers(len(self.own[ch]))]
        return [p.copy() for p in S]

    def can(self, ch: str, depth: int = 0) -> bool:
        if ch in self.own:
            return True
        return depth < MAX_DEPTH and ch in RECIPES and any(self.feasible(alt, depth + 1) for alt in RECIPES[ch])

    def feasible(self, parts, depth: int) -> bool:
        for p in parts:
            if (p[0] == "l" and "-" not in self.own) or (p[0] == "d" and "." not in self.own):
                return False
            if p[0] == "g" and not self.can(p[1], depth):
                return False
        return True

    def make(self, target: str, depth: int = 0, real_first: bool = False):
        """(strokes in font units, the alternative used) or None. A part's character is the
        writer's own sample where they have one; the target itself is always made."""
        if real_first and target in self.own:
            return self.sample(target), -1
        alts = [k for k, alt in enumerate(RECIPES.get(target, [])) if self.feasible(alt, depth)]
        if not alts:
            return None
        k = alts[self.rng.integers(len(alts))]
        out = []
        for part in RECIPES[target][k]:
            if part[0] == "l":
                dash = self.sample("-")
                n = dash_path(dash)
                a = np.array(part[1]) * CAP + self.rng.normal(0, 0.01 * CAP, 2)
                b = np.array(part[2]) * CAP + self.rng.normal(0, 0.01 * CAP, 2)
                v = b - a
                Ln = max(float(np.hypot(*v)), 1e-6)
                u = v / Ln
                perp = np.array([-u[1], u[0]])
                out.append(resample(a + Ln * (n[:, :1] * u + n[:, 1:2] * perp), spacing(dash)))
            elif part[0] == "d":
                S = self.sample(".")
                c = np.concatenate(S).mean(0)
                at = np.array(part[1]) * CAP + self.rng.normal(0, 0.01 * CAP, 2)
                out += [p - c + at for p in S]
            else:
                _, src, box, mode, ops = part
                r = self.make(src, depth + 1, real_first=True)
                if r is None:
                    return None
                S = r[0]
                step = spacing(S)
                S = fit(transform(S, ops), box, mode, self.rng)
                out += [resample(p, step) for p in S]
        return out, k


def extents(cd: D.CharData) -> dict[str, tuple[float, float]]:
    """Median (top, bottom) of each character's samples: the built ones where there are any
    (the glyph bank's placement), else the writers' own."""
    out = {}
    for c, ch in enumerate(cd.chars):
        sel = np.flatnonzero(cd.char[: cd.n_data] == c)
        built = sel[~cd.own[sel]]
        sel = built if len(built) else sel
        if len(sel) > 400:
            sel = sel[np.linspace(0, len(sel) - 1, 400).astype(int)]
        tb = [(cd.pts[i, : cd.n[i], 1].min(), cd.pts[i, : cd.n[i], 1].max()) for i in sel]
        if tb:
            out[ch] = tuple(float(v) for v in np.median(np.array(tb), axis=0))
    return out


def placed(S, ext: tuple[float, float] | None):
    """S scaled about its top to the character's usual height and moved to its usual top. A
    flat result (a dash, dots in a row) or a flat usual extent is only moved."""
    if ext is None:
        return S
    P = np.concatenate(S)
    top, bot = float(P[:, 1].min()), float(P[:, 1].max())
    t, b = ext
    k = (b - t) / (bot - top) if (bot - top) > 0.1 * CAP and (b - t) > 0.1 * CAP else 1.0
    if k == 1.0:                                      # centre it instead
        return [p + np.array([0.0, (t + b) / 2 - (top + bot) / 2]) for p in S]
    return [np.c_[p[:, 0] * k, (p[:, 1] - top) * k + t] for p in S]


def own_samples(cd: D.CharData, chars: set) -> dict[str, dict[str, list]]:
    """writer -> char -> [strokes] of their own samples of the characters recipes use."""
    out: dict = collections.defaultdict(dict)
    c_ok = {i for i, c in enumerate(cd.chars) if c in chars}
    for (w, c), idx in cd.by_wc.items():
        if c not in c_ok:
            continue
        S = [cd.strokes(i) for i in idx if cd.own[i]]
        if S:
            out[cd.writers[w]][cd.chars[c]] = S
    return out


def sources() -> set:
    out = {"-", "."}
    for alts in RECIPES.values():
        for alt in alts:
            out |= {p[1] for p in alt if p[0] == "g"}
    return out


def make_all(data: str = SRC, variants: int = VARIANTS, seed: int = 0) -> tuple[list[dict], D.CharData]:
    cd = D.CharData(data, data.replace(".npz", ".json"))
    own = own_samples(cd, sources() | set(RECIPES))
    ext = extents(cd)
    out = []
    for w in sorted(own):
        mk = Maker(own[w], np.random.default_rng([seed, int(hashlib.sha256(w.encode()).hexdigest()[:8], 16)]))
        for target in RECIPES:
            if cs2.removed(target):
                continue
            for _ in range(variants):
                r = mk.make(target)
                if r is None:
                    break
                S = [np.asarray(p, np.float64) for p in r[0] if len(p)]
                if not S or sum(len(p) for p in S) > D.MAX_POINTS:
                    continue
                forms = [S, placed(S, ext.get(target))]
                out.append({"writer": w, "split": cd.split[w], "char": target, "alt": r[1],
                            "forms": [[p - np.array([min(q[:, 0].min() for q in F), 0.0]) for p in F] for F in forms]})
    return out, cd


def build(data: str = SRC, out_npz: str = OUT_NPZ, out_json: str = OUT_JSON, device: str = "cpu",
          variants: int = VARIANTS, keep_p: float = KEEP_P, sheet: bool = False) -> dict:
    from src.v2.reader import FILTER_CKPT, Reader
    t0 = time.time()
    samples, cd = make_all(data, variants)
    print(f"{len(samples)} made for {len({s['char'] for s in samples})} characters, "
          f"{len({s['writer'] for s in samples})} writers [{time.time() - t0:.0f}s]", flush=True)
    ens = Reader(FILTER_CKPT, device)
    known = set(ens.classes)
    unjudged = sorted({s["char"] for s in samples if s["char"] not in known})
    samples = [s for s in samples if s["char"] in known]
    # each result as designed and placed where the character usually sits: the OCR picks
    nf = len(samples[0]["forms"])
    imgs = np.stack([(rz.rasterise(F, CAP) * 255).astype(np.uint8) for s in samples for F in s["forms"]])
    p_own, p_near, read_as = reading(ens, imgs, [s["char"] for s in samples for _ in s["forms"]])
    for k, s in enumerate(samples):
        j = max(range(nf), key=lambda f: (p_own[k * nf + f], p_near[k * nf + f]))
        i = k * nf + j
        s["strokes"], s["form"] = s.pop("forms")[j], j
        s["p"], s["p_near"], s["read_as"] = float(p_own[i]), float(p_near[i]), read_as[i]
        s["keep"] = s["p"] >= keep_p or (s["p"] >= MIN_OWN_P and s["p_near"] >= keep_p)
    per = {}
    for c in RECIPES:
        mine = [s for s in samples if s["char"] == c]
        if not mine:
            continue
        kept = [s for s in mine if s["keep"]]
        alts = collections.Counter((s["alt"], s["keep"]) for s in mine)
        per[c] = {"made": len(mine), "kept": len(kept), "kept_writers": len({s["writer"] for s in kept}),
                  "kept_train_writers": len({s["writer"] for s in kept if s["split"] == "train"}),
                  "by_recipe": {str(a): {"made": alts[(a, True)] + alts[(a, False)], "kept": alts[(a, True)]}
                                for a in sorted({a for a, _ in alts})},
                  "by_leeway": sum(s["keep"] and s["p"] < keep_p for s in mine),
                  "kept_placed": sum(s["keep"] and s["form"] == 1 for s in mine),
                  "read_as": dict(collections.Counter(s["read_as"] for s in mine if not s["keep"]).most_common(3))}
    if sheet:
        draw_sheet(samples, keep_p, SHEET)
    kept = [s for s in samples if s["keep"]]
    N = len(kept)
    P = np.zeros((N, D.MAX_POINTS, 2), np.float32)
    SI = np.full((N, D.MAX_POINTS), -1, np.int16)
    n = np.zeros(N, np.int32)
    for k, s in enumerate(kept):
        p = np.concatenate(s["strokes"])
        n[k] = len(p)
        P[k, : n[k]] = p
        SI[k, : n[k]] = np.repeat(np.arange(len(s["strokes"])), [len(q) for q in s["strokes"]])
    chars = sorted({s["char"] for s in kept})
    writers = sorted({s["writer"] for s in kept})
    c2i, w2i = {c: i for i, c in enumerate(chars)}, {w: i for i, w in enumerate(writers)}
    np.savez_compressed(out_npz, pts=P, sids=SI, n=n,
                        char=np.array([c2i[s["char"]] for s in kept], np.int32),
                        writer=np.array([w2i[s["writer"]] for s in kept], np.int32))
    with open(out_npz, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    with open(data.replace(".npz", ".json")) as f:
        src_sha = json.load(f)["manifest"]["npz_sha256"]
    by_split = collections.Counter(s["split"] for s in kept)
    meta = {"manifest": {"built": time.strftime("%Y-%m-%d"), "from": os.path.basename(data), "from_sha256": src_sha,
                         "made": len(samples), "samples": N, "npz_sha256": digest, "variants": variants,
                         "reader": "broad reader, filter twin (src/v2/reader.py --role filter)",
                         "keep_rule": f"p(target's look-alike group) >= {keep_p}, "
                                      f"or >= {MIN_OWN_P} with its SIMILAR characters' groups together >= {keep_p}",
                         "similar": SIMILAR, "kept_by_leeway": sum(s["keep"] and s["p"] < keep_p for s in kept),
                         "per_split": dict(by_split), "unjudged_dropped": unjudged},
            "chars": chars, "writers": writers, "split": {w: cd.split[w] for w in writers}, "per_char": per}
    with open(out_json, "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"kept {N} of {len(samples)} ({dict(by_split)}), {len(chars)} characters [{time.time() - t0:.0f}s]")
    return meta


def reading(ens, imgs: np.ndarray, labels: list[str]):
    """Per image: p of the label's look-alike group, p of it and its SIMILAR characters' groups
    together, and the OCR's top reading."""
    from src.pipeline.audit import group_probs
    P = ens.probs(imgs)
    G, _groups, g2i = group_probs(P, ens.classes)
    near_cols = {}
    for c in set(labels):
        cols = {g2i[rz.lenient_group(c)]}
        for grp in SIMILAR:
            if c in grp:
                cols |= {g2i[rz.lenient_group(x)] for x in grp if rz.lenient_group(x) in g2i}
        near_cols[c] = sorted(cols)
    own = np.array([G[i, g2i[rz.lenient_group(c)]] for i, c in enumerate(labels)])
    near = np.array([G[i, near_cols[c]].sum() for i, c in enumerate(labels)])
    return own, near, [ens.classes[k] for k in P.argmax(1)]


def draw_sheet(samples: list[dict], keep_p: float, path: str, per: int = 5, seed: int = 0) -> str:
    """Per character: a few kept (dark) and dropped (red) samples, with the OCR's p."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    chars = [c for c in RECIPES if any(s["char"] == c for s in samples)]
    cols = 4
    rows = math.ceil(len(chars) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 0.75 * rows))
    for ax in axes.flat:
        ax.axis("off")
    for ax, c in zip(axes.flat, chars):
        mine = [s for s in samples if s["char"] == c]
        kept = [s for s in mine if s["keep"]]
        drop = [s for s in mine if not s["keep"]]
        pick = [kept[i] for i in rng.permutation(len(kept))[:per - min(2, len(drop))]]
        pick += [drop[i] for i in rng.permutation(len(drop))[:per - len(pick)]]
        x = 0.0
        for s in pick:
            col = "#1a1a2e" if s["keep"] else "#c0392b"
            for p in s["strokes"]:
                ax.plot(p[:, 0] + x, p[:, 1], "-", color=col, lw=0.9)
            ax.text(x, 330, f"{s['p']:.2f}", fontsize=5, color=col)
            x += max(np.concatenate(s["strokes"])[:, 0].max(), 300) + 180
        ax.set_title(f"{c}  kept {len(kept)}/{len(mine)}", fontsize=7, loc="left")
        ax.set_xlim(-50, 5 * 900)
        ax.set_ylim(420, -900)
        ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor="white")
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=SRC, help="the 2.x data whose writers' own samples recipes use")
    ap.add_argument("--out", default=OUT_NPZ)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--variants", type=int, default=VARIANTS)
    ap.add_argument("--keep-p", type=float, default=KEEP_P)
    ap.add_argument("--sheet", action="store_true")
    a = ap.parse_args()
    build(a.data, a.out, a.out.replace(".npz", ".json"), a.device, a.variants, a.keep_p, a.sheet)


if __name__ == "__main__":
    main()
