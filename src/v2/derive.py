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
probability of the target's look-alike group (src/eval/recognizer.LOOKALIKES) at least
KEEP_PROBABILITY. Characters that differ only in size or detail get some leeway (SIMILAR_CHARS: φ
read as Φ, Δ as △, ω as w): such a result is kept if the target and its similar characters
together have KEEP_PROBABILITY and the target alone at least MIN_OWN_PROBABILITY.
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
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from src.eval import recognizer as rz
from src.paths import PROCESSED_DIR, V2_RESULTS_DIR, json_path_for
from src.strokes import resample_stroke, rotate_strokes
from src.v2 import charset as cs2
from src.v2.char_data import CharData, save_labelled_samples
from src.v2.encoding import MAX_POINTS

SOURCE_NPZ = os.path.join(PROCESSED_DIR, "v2_chars-2.1.npz")
OUT_NPZ = os.path.join(PROCESSED_DIR, "v2_derived.npz")
SHEET_PATH = os.path.join(V2_RESULTS_DIR, "derived-sheet.png")

CAP_HEIGHT = 700.0
MATH_AXIS = -0.43             # cap heights (x right, y down, baseline 0)
OPERATOR_WIDTH = 0.6
X_HEIGHT = -0.55
VARIANTS = 6                  # tries per writer and character
KEEP_PROBABILITY = 0.7        # the OCR's probability of the target's look-alike group, to keep
PLACEMENT_JITTER = 0.015      # placement jitter of a part, cap heights
SIZE_JITTER = 0.04            # and of its size (log)
MAX_RECIPE_DEPTH = 2          # parts made by recipes, made by recipes
MIN_OWN_PROBABILITY = 0.1     # with SIMILAR_CHARS' leeway, the target's own group still needs this much
SHEET_SAMPLES_PER_CHAR = 5

# near-identical characters (same shape at another size, or a detail apart): each group's
# characters count for each other in the keep rule (not in grading, src/eval/recognizer)
SIMILAR_CHARS = ["φϕΦ", "ψΨ", "⊂cC", "⊃⊇", "∈€εϵ", "ωw", "ηn", "γy", "ιıi", "κₖk", "‘’´'", "“”″\"",
                 "Δ△∆", "Λ∧", "Γ⌈", "ĐÐ", "¡i;", "ŁĹL", "łtl", "∂ò", "μu", "Π∏∩", "∫ƒ"]


# ---- parts --------------------------------------------------------------------------------------
class GlyphPart(NamedTuple):
    """The writer's `char` (own sample, or else its recipe), transformed, fitted to box (x0, y0,
    x1, y1 in cap heights): fit "h" its height, "w" its width, "in" inside, "box" both."""
    char: str
    box: tuple
    fit: str
    transforms: tuple


class LinePart(NamedTuple):
    """The writer's "-" drawn from start to end (cap heights): its own sweep and wobble."""
    start: tuple
    end: tuple


class DotPart(NamedTuple):
    """The writer's "." centred at a point (cap heights)."""
    at: tuple


def glyph_part(char: str, box, fit: str = "h", *transforms) -> GlyphPart:
    return GlyphPart(char, tuple(box), fit, transforms)


def operator_box(height: float = 0.6, width: float = OPERATOR_WIDTH) -> tuple:
    """A box of the size about the math axis, from x = 0."""
    return (0.0, MATH_AXIS - height / 2, width, MATH_AXIS + height / 2)


CAPITAL_BOX = (0.0, -1.0, 0.7, 0.0)
LOWERCASE_BOX = (0.0, X_HEIGHT, 0.5, 0.0)


def stack_two(char: str, gap: float) -> list[GlyphPart]:
    """Two of char, one above the other, about the axis."""
    return [glyph_part(char, (0, MATH_AXIS - gap - 0.1, OPERATOR_WIDTH, MATH_AXIS - gap + 0.1), "box"),
            glyph_part(char, (0, MATH_AXIS + gap - 0.1, OPERATOR_WIDTH, MATH_AXIS + gap + 0.1), "box")]


def list_bars(*heights, left: float = 0.0, right: float = OPERATOR_WIDTH) -> list[LinePart]:
    return [LinePart((left, height), (right, height)) for height in heights]


def double_struck(char: str, bar_x: float) -> list:
    return [glyph_part(char, CAPITAL_BOX, "box"), LinePart((bar_x, -0.97), (bar_x, -0.03))]


# target -> alternatives, each a list of parts in writing order
RECIPES: dict[str, list[list]] = {
    # operators and relations, from the writer's "-", ".", ":", "<", ">"
    "−": [list_bars(MATH_AXIS)],
    "+": [[LinePart((0, MATH_AXIS), (OPERATOR_WIDTH, MATH_AXIS)), LinePart((OPERATOR_WIDTH / 2, MATH_AXIS - OPERATOR_WIDTH / 2), (OPERATOR_WIDTH / 2, MATH_AXIS + OPERATOR_WIDTH / 2))],
          [glyph_part("x", operator_box(0.62, 0.62), "box", ("rot", 45))]],
    "=": [list_bars(MATH_AXIS - 0.135, MATH_AXIS + 0.135)],
    "≡": [list_bars(MATH_AXIS - 0.22, MATH_AXIS, MATH_AXIS + 0.22)],
    "±": [[glyph_part("+", (0, -0.98, OPERATOR_WIDTH, -0.38), "h"), LinePart((0, -0.08), (OPERATOR_WIDTH, -0.08))]],
    "∓": [[LinePart((0, -0.9), (OPERATOR_WIDTH, -0.9)), glyph_part("+", (0, -0.7, OPERATOR_WIDTH, -0.1), "h")]],
    "÷": [[LinePart((0, MATH_AXIS), (OPERATOR_WIDTH, MATH_AXIS)), glyph_part(":", (OPERATOR_WIDTH / 2 - 0.08, MATH_AXIS - 0.3, OPERATOR_WIDTH / 2 + 0.08, MATH_AXIS + 0.3), "h")],
          [DotPart((OPERATOR_WIDTH / 2, MATH_AXIS - 0.22)), LinePart((0, MATH_AXIS), (OPERATOR_WIDTH, MATH_AXIS)), DotPart((OPERATOR_WIDTH / 2, MATH_AXIS + 0.22))]],
    "×": [[glyph_part("x", operator_box(0.5, 0.5), "h")], [glyph_part("X", operator_box(0.5, 0.5), "h")],
          [glyph_part("+", operator_box(0.62, 0.62), "box", ("rot", 45))]],
    "≠": [[*list_bars(MATH_AXIS - 0.135, MATH_AXIS + 0.135), LinePart((0.46, MATH_AXIS - 0.34), (0.14, MATH_AXIS + 0.34))]],
    "≤": [[glyph_part("<", (0.05, MATH_AXIS - 0.42, OPERATOR_WIDTH - 0.05, MATH_AXIS + 0.1), "h"), LinePart((0.05, MATH_AXIS + 0.28), (OPERATOR_WIDTH - 0.05, MATH_AXIS + 0.28))]],
    "≥": [[glyph_part(">", (0.05, MATH_AXIS - 0.42, OPERATOR_WIDTH - 0.05, MATH_AXIS + 0.1), "h"), LinePart((0.05, MATH_AXIS + 0.28), (OPERATOR_WIDTH - 0.05, MATH_AXIS + 0.28))]],
    "≪": [[glyph_part("<", (0.0, MATH_AXIS - 0.25, 0.3, MATH_AXIS + 0.25), "h"), glyph_part("<", (0.28, MATH_AXIS - 0.25, 0.58, MATH_AXIS + 0.25), "h")]],
    "≫": [[glyph_part(">", (0.0, MATH_AXIS - 0.25, 0.3, MATH_AXIS + 0.25), "h"), glyph_part(">", (0.28, MATH_AXIS - 0.25, 0.58, MATH_AXIS + 0.25), "h")]],
    "~": [[glyph_part("S", operator_box(0.2, OPERATOR_WIDTH), "box", ("rot", -90), "flip")], [glyph_part("s", operator_box(0.2, OPERATOR_WIDTH), "box", ("rot", -90), "flip")]],
    "≈": [stack_two("~", 0.13)],
    "≃": [[glyph_part("~", (0, MATH_AXIS - 0.27, OPERATOR_WIDTH, MATH_AXIS - 0.07), "box"), LinePart((0, MATH_AXIS + 0.13), (OPERATOR_WIDTH, MATH_AXIS + 0.13))]],
    "≅": [[glyph_part("~", (0, MATH_AXIS - 0.4, OPERATOR_WIDTH, MATH_AXIS - 0.2), "box"), *list_bars(MATH_AXIS - 0.02, MATH_AXIS + 0.2)]],
    "∞": [[glyph_part("8", (0, MATH_AXIS - 0.21, 0.85, MATH_AXIS + 0.21), "box", ("rot", 90))],
          [glyph_part("8", (0, MATH_AXIS - 0.21, 0.85, MATH_AXIS + 0.21), "box", ("rot", -90))]],
    "∴": [[DotPart((OPERATOR_WIDTH / 2, -0.62)), DotPart((0.08, -0.08)), DotPart((OPERATOR_WIDTH - 0.08, -0.08))]],
    "∵": [[DotPart((0.08, -0.62)), DotPart((OPERATOR_WIDTH - 0.08, -0.62)), DotPart((OPERATOR_WIDTH / 2, -0.08))]],
    "⋮": [[DotPart((0.05, -0.8)), DotPart((0.05, -0.45)), DotPart((0.05, -0.1))]],
    "…": [[DotPart((0.05, -0.03)), DotPart((0.35, -0.03)), DotPart((0.65, -0.03))]],
    "⋯": [[DotPart((0.05, MATH_AXIS)), DotPart((0.35, MATH_AXIS)), DotPart((0.65, MATH_AXIS))]],
    "·": [[DotPart((0.05, MATH_AXIS))]],
    "°": [[glyph_part("o", (0, -1.0, 0.28, -0.72), "h")], [glyph_part("0", (0, -1.0, 0.2, -0.7), "h")]],
    "∘": [[glyph_part("o", operator_box(0.3, 0.3), "h")]],
    "′": [[glyph_part("'", (0, -1.0, 0.2, -0.62), "h")]],
    "″": [[glyph_part("'", (0, -1.0, 0.2, -0.62), "h"), glyph_part("'", (0.16, -1.0, 0.36, -0.62), "h")], [glyph_part('"', (0, -1.0, 0.4, -0.62), "h")]],
    "|": [[LinePart((0.05, -1.0), (0.05, 0.15))]],
    "‖": [[LinePart((0.05, -1.0), (0.05, 0.15)), LinePart((0.22, -1.0), (0.22, 0.15))]],
    "/": [[LinePart((0.48, -1.0), (0.0, 0.1))]],
    "\\": [[LinePart((0.0, -1.0), (0.48, 0.1))]],
    "_": [[LinePart((0, 0.12), (OPERATOR_WIDTH, 0.12))]],
    "¬": [[LinePart((0, MATH_AXIS - 0.1), (OPERATOR_WIDTH, MATH_AXIS - 0.1)), LinePart((OPERATOR_WIDTH, MATH_AXIS - 0.1), (OPERATOR_WIDTH, MATH_AXIS + 0.16))],
          [glyph_part("L", (0, MATH_AXIS - 0.12, OPERATOR_WIDTH, MATH_AXIS + 0.18), "box", "rot180")]],
    "→": [[LinePart((0, MATH_AXIS), (0.8, MATH_AXIS)), glyph_part(">", (0.6, MATH_AXIS - 0.17, 0.82, MATH_AXIS + 0.17), "box")]],
    "←": [[LinePart((0.02, MATH_AXIS), (0.82, MATH_AXIS)), glyph_part("<", (0, MATH_AXIS - 0.17, 0.22, MATH_AXIS + 0.17), "box")]],
    "↔": [[LinePart((0.02, MATH_AXIS), (0.98, MATH_AXIS)), glyph_part("<", (0, MATH_AXIS - 0.17, 0.22, MATH_AXIS + 0.17), "box"), glyph_part(">", (0.78, MATH_AXIS - 0.17, 1.0, MATH_AXIS + 0.17), "box")]],
    "⇒": [[*list_bars(MATH_AXIS - 0.1, MATH_AXIS + 0.1, right=0.75), glyph_part(">", (0.58, MATH_AXIS - 0.26, 0.88, MATH_AXIS + 0.26), "box")]],
    "⇐": [[*list_bars(MATH_AXIS - 0.1, MATH_AXIS + 0.1, left=0.13, right=0.88), glyph_part("<", (0.0, MATH_AXIS - 0.26, 0.3, MATH_AXIS + 0.26), "box")]],
    "⇔": [[*list_bars(MATH_AXIS - 0.1, MATH_AXIS + 0.1, left=0.1, right=0.9), glyph_part("<", (0.0, MATH_AXIS - 0.26, 0.3, MATH_AXIS + 0.26), "box"),
           glyph_part(">", (0.7, MATH_AXIS - 0.26, 1.0, MATH_AXIS + 0.26), "box")]],
    "↑": [[LinePart((0.17, 0.02), (0.17, -0.95)), glyph_part(">", (0.0, -1.0, 0.34, -0.72), "box", ("rot", -90))]],
    "↓": [[LinePart((0.17, -0.98), (0.17, 0.0)), glyph_part(">", (0.0, -0.28, 0.34, 0.04), "box", ("rot", 90))]],
    # sets and logic, from letters and digits
    "∀": [[glyph_part("A", (0, -1, 0.75, 0), "h", "rot180")]],
    "∃": [[glyph_part("E", (0, -1, 0.7, 0), "h", "mirror")]],
    "∄": [[glyph_part("∃", (0, -1, 0.7, 0), "h"), LinePart((0.62, -1.12), (0.08, 0.12))]],
    "∈": [[glyph_part("C", (0, MATH_AXIS - 0.3, 0.45, MATH_AXIS + 0.3), "box"), LinePart((0.03, MATH_AXIS), (0.4, MATH_AXIS))],
          [glyph_part("c", (0, MATH_AXIS - 0.3, 0.45, MATH_AXIS + 0.3), "box"), LinePart((0.03, MATH_AXIS), (0.4, MATH_AXIS))]],
    "∉": [[glyph_part("∈", (0, MATH_AXIS - 0.3, 0.45, MATH_AXIS + 0.3), "box"), LinePart((0.4, MATH_AXIS - 0.42), (0.05, MATH_AXIS + 0.42))]],
    "∋": [[glyph_part("C", (0, MATH_AXIS - 0.3, 0.45, MATH_AXIS + 0.3), "box", "mirror"), LinePart((0.05, MATH_AXIS), (0.42, MATH_AXIS))]],
    "⊂": [[glyph_part("C", (0, MATH_AXIS - 0.3, 0.45, MATH_AXIS + 0.3), "box")], [glyph_part("c", (0, MATH_AXIS - 0.3, 0.45, MATH_AXIS + 0.3), "box")]],
    "⊃": [[glyph_part("C", (0, MATH_AXIS - 0.3, 0.45, MATH_AXIS + 0.3), "box", "mirror")], [glyph_part("c", (0, MATH_AXIS - 0.3, 0.45, MATH_AXIS + 0.3), "box", "mirror")]],
    "⊆": [[glyph_part("C", (0, MATH_AXIS - 0.4, 0.45, MATH_AXIS + 0.12), "box"), LinePart((0, MATH_AXIS + 0.3), (0.45, MATH_AXIS + 0.3))]],
    "⊇": [[glyph_part("C", (0, MATH_AXIS - 0.4, 0.45, MATH_AXIS + 0.12), "box", "mirror"), LinePart((0, MATH_AXIS + 0.3), (0.45, MATH_AXIS + 0.3))]],
    "∪": [[glyph_part("U", (0, MATH_AXIS - 0.3, 0.5, MATH_AXIS + 0.3), "box")]],
    "∩": [[glyph_part("U", (0, MATH_AXIS - 0.3, 0.5, MATH_AXIS + 0.3), "box", "rot180")]],
    "∧": [[glyph_part("V", operator_box(0.55, 0.5), "box", "flip")], [glyph_part("v", operator_box(0.55, 0.5), "box", "flip")]],
    "∨": [[glyph_part("V", operator_box(0.55, 0.5), "box")], [glyph_part("v", operator_box(0.55, 0.5), "box")]],
    "⊥": [[glyph_part("T", (0, -0.8, 0.7, 0), "box", "flip")]],
    "∠": [[glyph_part("L", (0, -0.75, 0.75, 0), "box", ("shear", 0.75))]],
    "∅": [[glyph_part("0", (0.08, -0.95, 0.62, 0.03), "h"), LinePart((0.72, -1.08), (-0.02, 0.16))],
          [glyph_part("O", (0.05, -0.95, 0.65, 0.03), "h"), LinePart((0.75, -1.08), (-0.02, 0.16))]],
    "∂": [[glyph_part("6", (0, -1, 0.6, 0), "h", "mirror")]],
    "∇": [[LinePart((0, -1), (0.75, -1)), glyph_part("V", (0, -1, 0.75, 0), "box")]],
    "∫": [[glyph_part("S", (0, -1.15, 0.36, 0.3), "box")], [glyph_part("s", (0, -1.15, 0.36, 0.3), "box")],
          [glyph_part("f", (0, -1.15, 0.4, 0.3), "box", "nobar")], [glyph_part("j", (0, -1.15, 0.36, 0.3), "box", "nodot")]],
    "∬": [[glyph_part("∫", (0, -1.15, 0.36, 0.3), "box"), glyph_part("∫", (0.3, -1.15, 0.66, 0.3), "box")]],
    "∮": [[glyph_part("∫", (0, -1.15, 0.36, 0.3), "box"), glyph_part("o", (0.03, -0.55, 0.33, -0.25), "h")]],
    "ℕ": [double_struck("N", 0.13)], "ℝ": [double_struck("R", 0.12)],
    "ℤ": [[glyph_part("Z", CAPITAL_BOX, "box"), LinePart((0.53, -0.98), (0.03, -0.02))]],
    "ℚ": [[glyph_part("Q", CAPITAL_BOX, "box"), LinePart((0.1, -0.75), (0.1, -0.25))]], "ℂ": [[glyph_part("C", CAPITAL_BOX, "box"), LinePart((0.1, -0.75), (0.1, -0.25))]],
    "ℏ": [[glyph_part("h", (0, -1, 0.55, 0), "h"), LinePart((-0.05, -0.68), (0.35, -0.86))]],
    # Greek, from letters and digits
    "Σ": [[LinePart((0, -1), (0.7, -1)), glyph_part(">", (0.02, -1, 0.5, 0), "box"), LinePart((0, 0), (0.7, 0))],
          [glyph_part("M", CAPITAL_BOX, "box", ("rot", -90), "rev")]],
    "Π": [[LinePart((0.08, -1), (0.08, 0)), LinePart((0, -1), (0.75, -1)), LinePart((0.67, -1), (0.67, 0))],
          [LinePart((0.05, -1), (0.05, 0)), LinePart((0.05, -1), (0.7, -1)), LinePart((0.7, -1), (0.7, 0))]],
    "Δ": [[glyph_part("V", (0, -1, 0.75, 0), "box", "flip"), LinePart((0, 0), (0.75, 0))]],
    "Λ": [[glyph_part("V", CAPITAL_BOX, "box", "flip")]],
    "Γ": [[glyph_part("L", (0, -1, 0.6, 0), "box", "flip")]],
    "Ξ": [[LinePart((0, -1), (0.7, -1)), LinePart((0.12, -0.5), (0.58, -0.5)), LinePart((0, 0), (0.7, 0))]],
    "Θ": [[glyph_part("O", CAPITAL_BOX, "h"), LinePart((0.15, -0.5), (0.55, -0.5))]],
    "Φ": [[glyph_part("O", (0.05, -0.85, 0.65, -0.15), "box"), LinePart((0.35, -1.05), (0.35, 0.05))]],
    "Ψ": [[glyph_part("U", (0, -1, 0.7, -0.35), "box"), LinePart((0.35, -1.05), (0.35, 0.02))],
          [glyph_part("V", (0, -1, 0.7, -0.3), "box"), LinePart((0.35, -1.05), (0.35, 0.02))]],
    "θ": [[glyph_part("0", (0, -1, 0.5, 0), "h"), LinePart((0.04, -0.5), (0.46, -0.5))]],
    "φ": [[glyph_part("o", (0, X_HEIGHT, 0.55, 0), "box"), LinePart((0.27, -0.85), (0.27, 0.35))],
          [glyph_part("0", (0.02, -0.62, 0.52, 0.02), "box"), LinePart((0.27, -0.85), (0.27, 0.35))]],
    "ϕ": [[glyph_part("o", (0, X_HEIGHT, 0.55, 0), "box"), LinePart((0.27, -0.85), (0.27, 0.35))],
          [glyph_part("0", (0.02, -0.62, 0.52, 0.02), "box"), LinePart((0.27, -0.85), (0.27, 0.35))]],
    "ψ": [[glyph_part("U", (0, -0.6, 0.55, -0.1), "box"), LinePart((0.27, -0.85), (0.27, 0.35))],
          [glyph_part("u", (0, -0.6, 0.55, -0.1), "box"), LinePart((0.27, -0.85), (0.27, 0.35))]],
    "λ": [[glyph_part("y", (0, -1, 0.6, 0), "box", "flip")]],
    "χ": [[glyph_part("x", (0, X_HEIGHT, 0.5, 0.35), "box")]],
    "ε": [[glyph_part("3", LOWERCASE_BOX, "box", "mirror")]],
    "ϵ": [[glyph_part("c", LOWERCASE_BOX, "box"), LinePart((0.03, -0.27), (0.35, -0.27))]],
    "π": [[LinePart((0, X_HEIGHT), (0.6, X_HEIGHT)), LinePart((0.15, X_HEIGHT), (0.12, 0)), LinePart((0.45, X_HEIGHT), (0.48, 0))]],
    "μ": [[LinePart((0.06, X_HEIGHT), (0.02, 0.35)), glyph_part("u", (0.05, X_HEIGHT, 0.55, 0), "box")]],
    "ν": [[glyph_part("v", LOWERCASE_BOX, "h")]],
    "κ": [[glyph_part("K", LOWERCASE_BOX, "h")]],
    "τ": [[glyph_part("T", LOWERCASE_BOX, "h")]],
    "ι": [[glyph_part("i", (0, X_HEIGHT, 0.2, 0), "h", "nodot")]],
    "σ": [[glyph_part("o", (0, X_HEIGHT, 0.45, 0), "box"), LinePart((0.25, X_HEIGHT), (0.62, X_HEIGHT))]],
    "η": [[glyph_part("n", LOWERCASE_BOX, "box"), LinePart((0.46, -0.05), (0.46, 0.35))]],
    "ω": [[glyph_part("w", LOWERCASE_BOX, "h")]],
    "δ": [[glyph_part("6", (0, -1, 0.5, 0), "h")]],
    "γ": [[glyph_part("y", (0, X_HEIGHT, 0.5, 0.4), "box")]],
    # Latin-1 and the rest, from letters
    "ø": [[glyph_part("o", LOWERCASE_BOX, "h"), LinePart((0.55, -0.68), (-0.05, 0.12))]],
    "Ø": [[glyph_part("O", CAPITAL_BOX, "h"), LinePart((0.78, -1.1), (-0.05, 0.12))]],
    "æ": [[glyph_part("a", (0, X_HEIGHT, 0.45, 0), "h"), glyph_part("e", (0.33, X_HEIGHT, 0.78, 0), "h")]],
    "Æ": [[glyph_part("A", (0, -1, 0.65, 0), "h"), glyph_part("E", (0.48, -1, 1.0, 0), "h")]],
    "œ": [[glyph_part("o", (0, X_HEIGHT, 0.45, 0), "h"), glyph_part("e", (0.36, X_HEIGHT, 0.81, 0), "h")]],
    "Œ": [[glyph_part("O", (0, -1, 0.65, 0), "h"), glyph_part("E", (0.55, -1, 1.05, 0), "h")]],
    "©": [[glyph_part("O", (0, -1.0, 1.0, 0), "h"), glyph_part("c", (0.32, -0.7, 0.68, -0.3), "h")]],
    "®": [[glyph_part("O", (0, -1.0, 1.0, 0), "h"), glyph_part("R", (0.32, -0.75, 0.68, -0.25), "h")]],
    "™": [[glyph_part("T", (0, -1, 0.35, -0.6), "h"), glyph_part("M", (0.38, -1, 0.85, -0.6), "h")]],
    "‹": [[glyph_part("<", (0, -0.5, 0.25, -0.1), "h")]], "›": [[glyph_part(">", (0, -0.5, 0.25, -0.1), "h")]],
    "«": [[glyph_part("<", (0, -0.5, 0.25, -0.1), "h"), glyph_part("<", (0.22, -0.5, 0.47, -0.1), "h")]],
    "»": [[glyph_part(">", (0, -0.5, 0.25, -0.1), "h"), glyph_part(">", (0.22, -0.5, 0.47, -0.1), "h")]],
    "‘": [[glyph_part(",", (0, -1, 0.15, -0.7), "h", "rot180")]],
    "“": [[glyph_part(",", (0, -1, 0.15, -0.7), "h", "rot180"), glyph_part(",", (0.18, -1, 0.33, -0.7), "h", "rot180")]],
    "”": [[glyph_part(",", (0, -1, 0.15, -0.7), "h"), glyph_part(",", (0.18, -1, 0.33, -0.7), "h")]],
    "„": [[glyph_part(",", (0, -0.1, 0.15, 0.2), "h"), glyph_part(",", (0.18, -0.1, 0.33, 0.2), "h")]],
    "¥": [[glyph_part("Y", CAPITAL_BOX, "h"), *list_bars(-0.42, -0.24, left=0.12, right=0.58)]],
    "‰": [[glyph_part("%", CAPITAL_BOX, "h"), glyph_part("o", (0.72, -0.3, 0.95, 0), "h")]],
    "¢": [[glyph_part("c", LOWERCASE_BOX, "h"), LinePart((0.25, -0.7), (0.25, 0.15))]],
    "†": [[LinePart((0.25, -1.0), (0.25, 0.2)), LinePart((0, -0.65), (0.5, -0.65))]],
    "‡": [[LinePart((0.25, -1.0), (0.25, 0.2)), LinePart((0, -0.7), (0.5, -0.7)), LinePart((0, -0.2), (0.5, -0.2))]],
    "¦": [[LinePart((0.05, -1.0), (0.05, -0.55)), LinePart((0.05, -0.35), (0.05, 0.15))]],
    "¿": [[glyph_part("?", (0, -0.75, 0.5, 0.25), "h", "rot180")]],
    "¡": [[glyph_part("!", (0, -0.75, 0.2, 0.25), "h", "rot180")]],
    # the weakest of the writers' own characters, from others
    "!": [[glyph_part("¡", (0, -1, 0.2, 0), "h", "rot180")]],
    "?": [[glyph_part("¿", (0, -1, 0.5, 0), "h", "rot180")]],
    ")": [[glyph_part("(", (0, -1, 0.3, 0.18), "h", "mirror")]],
    "(": [[glyph_part(")", (0, -1, 0.3, 0.18), "h", "mirror")]],
    ":": [[DotPart((0.05, -0.45)), DotPart((0.05, -0.04))]],
    ";": [[DotPart((0.07, -0.45)), glyph_part(",", (0, -0.1, 0.15, 0.2), "h")]],
    "%": [[glyph_part("o", (0, -1, 0.25, -0.7), "h"), LinePart((0.62, -1.02), (0.05, 0.02)), glyph_part("o", (0.42, -0.3, 0.67, 0), "h")],
          [glyph_part("0", (0, -1, 0.2, -0.65), "h"), LinePart((0.62, -1.02), (0.05, 0.02)), glyph_part("0", (0.45, -0.35, 0.65, 0), "h")]],
    "M": [[glyph_part("W", CAPITAL_BOX, "box", "rot180")]],
    "W": [[glyph_part("M", CAPITAL_BOX, "box", "rot180")]],
    "I": [[LinePart((0.1, -1), (0.1, 0))], [LinePart((0, -1), (0.4, -1)), LinePart((0.2, -1), (0.2, 0)), LinePart((0, 0), (0.4, 0))]],
    "E": [[LinePart((0, -1), (0, 0)), LinePart((0, -1), (0.55, -1)), LinePart((0, -0.5), (0.45, -0.5)), LinePart((0, 0), (0.55, 0))]],
    "X": [[LinePart((0, -1), (0.65, 0)), LinePart((0.65, -1), (0, 0))], [glyph_part("x", CAPITAL_BOX, "box")]],
    "x": [[glyph_part("X", LOWERCASE_BOX, "box")], [LinePart((0, X_HEIGHT), (0.45, 0)), LinePart((0.45, X_HEIGHT), (0, 0))]],
    "A": [[glyph_part("V", CAPITAL_BOX, "box", "flip"), LinePart((0.15, -0.4), (0.55, -0.4))]],
    "R": [[glyph_part("P", (0, -1, 0.6, 0), "box"), LinePart((0.22, -0.48), (0.62, 0))]],
    "m": [[glyph_part("w", LOWERCASE_BOX, "box", "rot180")], [glyph_part("n", (0, X_HEIGHT, 0.38, 0), "box"), glyph_part("n", (0.3, X_HEIGHT, 0.68, 0), "box")]],
    "a": [[glyph_part("o", (0, X_HEIGHT, 0.45, 0), "box"), LinePart((0.47, X_HEIGHT), (0.47, 0))], [glyph_part("d", (0, X_HEIGHT, 0.5, 0), "box")]],
    "u": [[glyph_part("n", LOWERCASE_BOX, "box", "rot180")]],
    "n": [[glyph_part("u", LOWERCASE_BOX, "box", "rot180")]],
}


# ---- geometry -------------------------------------------------------------------------------------
def orient_straight_strokes(strokes):
    """Straight strokes run the usual way after a mirror or turn: left to right, top to bottom."""
    oriented = []
    for stroke in strokes:
        if len(stroke) > 1:
            direction = stroke[-1] - stroke[0]
            arc = float(np.hypot(*np.diff(stroke, axis=0).T).sum())
            if np.hypot(*direction) > 0.8 * arc and ((abs(direction[0]) > 2 * abs(direction[1]) and direction[0] < 0)
                                                     or (abs(direction[1]) > 2 * abs(direction[0]) and direction[1] < 0)):
                stroke = stroke[::-1]
        oriented.append(stroke)
    return oriented


def drop_marks_above(strokes):
    """The letter without the strokes above it (the dot of an i): the top cluster of small
    strokes with the widest clear gap below it (symbols.split_into_clusters' rule)."""
    if len(strokes) < 2:
        return strokes
    tops = [stroke[:, 1].min() for stroke in strokes]
    bottoms = [stroke[:, 1].max() for stroke in strokes]
    heights = [np.ptp(stroke[:, 1]) for stroke in strokes]
    order = np.argsort(bottoms)
    best_count, best_gap = 0, 0.03 * CAP_HEIGHT
    for count in range(1, len(strokes)):
        upper, rest = order[:count], order[count:]
        if max(heights[index] for index in upper) > 0.4 * CAP_HEIGHT:
            break
        gap = min(tops[index] for index in rest) - max(bottoms[index] for index in upper)
        if gap > best_gap:
            best_count, best_gap = count, gap
    marks = set(order[:best_count].tolist())
    return [stroke for index, stroke in enumerate(strokes) if index not in marks] or strokes


def is_crossbar(stroke) -> bool:
    """A short flat stroke: the bar of an f or t."""
    return np.ptp(stroke[:, 0]) > 2 * np.ptp(stroke[:, 1]) and np.ptp(stroke[:, 0]) < 0.6 * CAP_HEIGHT


def apply_transforms(strokes, transforms):
    """The strokes through each transform in turn: "rot180", "mirror", "flip", "rev" (strokes
    and points in reverse), "nodot", "nobar", ("rot", degrees) or ("shear", share of the height)."""
    for transform in transforms:
        if transform == "rot180":                     # turned, and each stroke drawn from its other end
            strokes = [-stroke[::-1] for stroke in strokes]
        elif transform == "mirror":
            strokes = orient_straight_strokes([stroke * np.array([-1.0, 1.0]) for stroke in strokes])
        elif transform == "flip":
            strokes = orient_straight_strokes([stroke * np.array([1.0, -1.0]) for stroke in strokes])
        elif transform == "rev":
            strokes = [stroke[::-1] for stroke in strokes[::-1]]
        elif transform == "nodot":
            strokes = drop_marks_above(strokes)
        elif transform == "nobar":                    # an f or t without its crossbar
            strokes = [stroke for stroke in strokes if not is_crossbar(stroke)] or strokes
        elif transform[0] == "rot":                   # y down: positive turns clockwise
            strokes = orient_straight_strokes(rotate_strokes(strokes, math.radians(transform[1]), (0.0, 0.0)))
        elif transform[0] == "shear":                 # the top leans right by transform[1] of the height
            strokes = [np.c_[stroke[:, 0] - transform[1] * stroke[:, 1], stroke[:, 1]] for stroke in strokes]
        else:
            raise ValueError(transform)
    return strokes


def measure_point_spacing(strokes) -> float:
    """The median distance between neighbouring points (10 for a sample with none)."""
    gaps = np.concatenate([np.hypot(*np.diff(stroke, axis=0).T) for stroke in strokes if len(stroke) > 1] or [np.array([10.0])])
    gaps = gaps[gaps > 1e-6]
    return float(np.median(gaps)) if len(gaps) else 10.0


def trace_dash_path(strokes):
    """A "-" sample as a path from (0, 0) to (1, 0): its main left-to-right sweep (no lead-in curl
    or end flick, which on a long line would show as hooks), at most 6% off the line."""
    stroke = max(strokes, key=lambda candidate: np.ptp(candidate[:, 0]))
    if stroke[-1, 0] < stroke[0, 0]:
        stroke = stroke[::-1]
    right_end = int(np.argmax(stroke[:, 0]))
    left_end = int(np.argmin(stroke[: right_end + 1, 0]))
    stroke = stroke[left_end: right_end + 1]
    if len(stroke) < 2:
        return np.array([[0.0, 0.0], [1.0, 0.0]])
    direction = stroke[-1] - stroke[0]
    length = max(float(np.hypot(*direction)), 1e-6)
    angle = -math.atan2(direction[1], direction[0])
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    path = ((stroke - stroke[0]) @ rotation.T) / length
    path[:, 0] = np.clip(np.maximum.accumulate(path[:, 0]), 0.0, 1.0)
    deviation = np.abs(path[:, 1]).max()
    if deviation > 0.06:
        path[:, 1] *= 0.06 / deviation
    return path


# ---- making ---------------------------------------------------------------------------------------
class RecipeMaker:
    """Makes characters by RECIPES for one writer, from their own samples {char: [strokes, ...]}."""

    def __init__(self, own_samples: dict, rng: np.random.Generator):
        self.own_samples, self.rng = own_samples, rng

    def pick_sample(self, char: str):
        samples = self.own_samples[char]
        return [stroke.copy() for stroke in samples[self.rng.integers(len(samples))]]

    def can_make(self, char: str, depth: int = 0) -> bool:
        if char in self.own_samples:
            return True
        return depth < MAX_RECIPE_DEPTH and char in RECIPES and any(self.can_make_parts(parts, depth + 1) for parts in RECIPES[char])

    def can_make_parts(self, parts, depth: int) -> bool:
        for part in parts:
            if (isinstance(part, LinePart) and "-" not in self.own_samples) or (isinstance(part, DotPart) and "." not in self.own_samples):
                return False
            if isinstance(part, GlyphPart) and not self.can_make(part.char, depth):
                return False
        return True

    def make(self, target: str):
        """(strokes in font units, the alternative used) or None."""
        return self._make(target, 0, is_own_first=False)

    def _make(self, target: str, depth: int, is_own_first: bool):
        """A part's character is the writer's own sample where they have one (is_own_first); the
        target itself is always made."""
        if is_own_first and target in self.own_samples:
            return self.pick_sample(target), -1
        alternatives = [index for index, parts in enumerate(RECIPES.get(target, [])) if self.can_make_parts(parts, depth)]
        if not alternatives:
            return None
        chosen = alternatives[self.rng.integers(len(alternatives))]
        strokes = []
        for part in RECIPES[target][chosen]:
            if isinstance(part, LinePart):
                strokes.append(self.draw_line(part))
            elif isinstance(part, DotPart):
                strokes += self.draw_dot(part)
            else:
                drawn = self.draw_glyph(part, depth)
                if drawn is None:
                    return None
                strokes += drawn
        return strokes, chosen

    def draw_line(self, part: LinePart) -> np.ndarray:
        dash = self.pick_sample("-")
        path = trace_dash_path(dash)
        start = np.array(part.start) * CAP_HEIGHT + self.rng.normal(0, 0.01 * CAP_HEIGHT, 2)
        end = np.array(part.end) * CAP_HEIGHT + self.rng.normal(0, 0.01 * CAP_HEIGHT, 2)
        direction = end - start
        length = max(float(np.hypot(*direction)), 1e-6)
        along = direction / length
        across = np.array([-along[1], along[0]])
        return resample_stroke(start + length * (path[:, :1] * along + path[:, 1:2] * across), measure_point_spacing(dash))

    def draw_dot(self, part: DotPart) -> list[np.ndarray]:
        dot = self.pick_sample(".")
        center = np.concatenate(dot).mean(0)
        at = np.array(part.at) * CAP_HEIGHT + self.rng.normal(0, 0.01 * CAP_HEIGHT, 2)
        return [stroke - center + at for stroke in dot]

    def draw_glyph(self, part: GlyphPart, depth: int) -> list[np.ndarray] | None:
        made = self._make(part.char, depth + 1, is_own_first=True)
        if made is None:
            return None
        strokes = made[0]
        spacing = measure_point_spacing(strokes)
        return [resample_stroke(stroke, spacing) for stroke in self.fit_to_box(apply_transforms(strokes, part.transforms), part)]

    def fit_to_box(self, strokes, part: GlyphPart):
        """The strokes fitted to the part's box, with a little jitter of place and size."""
        left, top, right, bottom = (value * CAP_HEIGHT for value in part.box)
        size = math.exp(self.rng.normal(0, SIZE_JITTER))
        center_x = (left + right) / 2 + self.rng.normal(0, PLACEMENT_JITTER * CAP_HEIGHT)
        center_y = (top + bottom) / 2 + self.rng.normal(0, PLACEMENT_JITTER * CAP_HEIGHT)
        width, height = (right - left) * size, (bottom - top) * size
        points = np.concatenate(strokes)
        (ink_left, ink_top), (ink_right, ink_bottom) = points.min(0), points.max(0)
        ink_width, ink_height = max(ink_right - ink_left, 1.0), max(ink_bottom - ink_top, 1.0)
        if part.fit == "box":
            x_scale, y_scale = width / ink_width, height / ink_height
            x_scale, y_scale = min(x_scale, 3 * y_scale), min(y_scale, 3 * x_scale)     # a thin part stays thin
        elif part.fit == "h":
            x_scale = y_scale = height / ink_height
        elif part.fit == "w":
            x_scale = y_scale = width / ink_width
        else:                                             # "in"
            x_scale = y_scale = min(width / ink_width, height / ink_height)
        return [np.c_[(stroke[:, 0] - (ink_left + ink_right) / 2) * x_scale + center_x,
                      (stroke[:, 1] - (ink_top + ink_bottom) / 2) * y_scale + center_y] for stroke in strokes]


def measure_usual_extents(char_data: CharData) -> dict[str, tuple[float, float]]:
    """Median (top, bottom) of each character's samples: the built ones where there are any
    (the glyph bank's placement), else the writers' own."""
    extents = {}
    for char_id, char in enumerate(char_data.chars):
        indices = char_data.find_samples_of_char(char_id)
        built = indices[~np.array([char_data.is_own(index) for index in indices], bool)] if len(indices) else indices
        indices = built if len(built) else indices
        if len(indices) > 400:
            indices = indices[np.linspace(0, len(indices) - 1, 400).astype(int)]
        tops_and_bottoms = [(char_data.get_points(index)[:, 1].min(), char_data.get_points(index)[:, 1].max()) for index in indices]
        if tops_and_bottoms:
            extents[char] = tuple(float(value) for value in np.median(np.array(tops_and_bottoms), axis=0))
    return extents


def place_at_usual_extent(strokes, extent: tuple[float, float] | None):
    """The strokes scaled about their top to the character's usual height and moved to its usual
    top. A flat result (a dash, dots in a row) or a flat usual extent is only moved."""
    if extent is None:
        return strokes
    points = np.concatenate(strokes)
    top, bottom = float(points[:, 1].min()), float(points[:, 1].max())
    usual_top, usual_bottom = extent
    is_tall = (bottom - top) > 0.1 * CAP_HEIGHT and (usual_bottom - usual_top) > 0.1 * CAP_HEIGHT
    scale = (usual_bottom - usual_top) / (bottom - top) if is_tall else 1.0
    if scale == 1.0:                                      # centre it instead
        return [stroke + np.array([0.0, (usual_top + usual_bottom) / 2 - (top + bottom) / 2]) for stroke in strokes]
    return [np.c_[stroke[:, 0] * scale, (stroke[:, 1] - top) * scale + usual_top] for stroke in strokes]


def collect_own_samples(char_data: CharData, chars: set) -> dict[str, dict[str, list]]:
    """writer -> char -> [strokes] of their own samples of the characters recipes use."""
    own_samples: dict = collections.defaultdict(dict)
    wanted = {char_id for char_id, char in enumerate(char_data.chars) if char in chars}
    for writer_id, char_id in char_data.list_writer_char_pairs():
        if char_id not in wanted:
            continue
        samples = [char_data.get_strokes(index) for index in char_data.get_sample_indices(writer_id, char_id)
                   if char_data.is_own(index)]
        if samples:
            own_samples[char_data.writers[writer_id]][char_data.chars[char_id]] = samples
    return own_samples


def list_recipe_ingredients() -> set:
    """Every character a recipe takes from the writer."""
    ingredients = {"-", "."}
    for alternatives in RECIPES.values():
        for parts in alternatives:
            ingredients |= {part.char for part in parts if isinstance(part, GlyphPart)}
    return ingredients


def make_writer_rng(seed: int, writer: str) -> np.random.Generator:
    return np.random.default_rng([seed, int(hashlib.sha256(writer.encode()).hexdigest()[:8], 16)])


def make_derived_samples(data_path: str = SOURCE_NPZ, variants: int = VARIANTS, seed: int = 0) -> tuple[list[dict], CharData]:
    """Every writer's tries at every recipe's target, each in two forms: as made, and placed
    where the character usually sits (both aligned left)."""
    char_data = CharData(data_path)
    own_samples = collect_own_samples(char_data, list_recipe_ingredients() | set(RECIPES))
    extents = measure_usual_extents(char_data)
    samples = []
    for writer in sorted(own_samples):
        maker = RecipeMaker(own_samples[writer], make_writer_rng(seed, writer))
        for target in RECIPES:
            if cs2.is_removed(target):
                continue
            for _ in range(variants):
                made = maker.make(target)
                if made is None:
                    break
                strokes = [np.asarray(stroke, np.float64) for stroke in made[0] if len(stroke)]
                if not strokes or sum(len(stroke) for stroke in strokes) > MAX_POINTS:
                    continue
                forms = [strokes, place_at_usual_extent(strokes, extents.get(target))]
                samples.append({"writer": writer, "split": char_data.split_of[writer], "char": target, "alt": made[1],
                                "forms": [[stroke - np.array([min(other[:, 0].min() for other in form), 0.0]) for stroke in form]
                                          for form in forms]})
    return samples, char_data


# ---- judging and saving ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DeriveSettings:
    data_path: str = SOURCE_NPZ
    out_npz: str = OUT_NPZ
    device: str = "cpu"
    variants: int = VARIANTS
    keep_probability: float = KEEP_PROBABILITY
    is_sheet_saved: bool = False


def read_with_leeway(reader, images: np.ndarray, labels: list[str]):
    """Per image: p of the label's look-alike group, p of it and its SIMILAR_CHARS' groups
    together, and the OCR's top reading."""
    probabilities = reader.read_probabilities(images)
    group_probabilities, column_of = rz.sum_by_lookalike_group(probabilities, reader.classes)
    near_columns = {}
    for char in set(labels):
        columns = {column_of[rz.get_lookalike_group(char)]}
        for similar in SIMILAR_CHARS:
            if char in similar:
                columns |= {column_of[rz.get_lookalike_group(other)] for other in similar
                            if rz.get_lookalike_group(other) in column_of}
        near_columns[char] = sorted(columns)
    own = rz.get_label_group_probabilities(group_probabilities, column_of, labels)
    near = np.array([group_probabilities[index, near_columns[char]].sum() for index, char in enumerate(labels)])
    return own, near, [reader.classes[column] for column in probabilities.argmax(1)]


def judge_samples(samples: list[dict], reader, keep_probability: float) -> None:
    """Keep each sample's better-read form, its reading, and whether it is kept."""
    form_count = len(samples[0]["forms"])
    images = np.stack([rz.draw_image(form, CAP_HEIGHT) for sample in samples for form in sample["forms"]])
    own, near, read_as = read_with_leeway(reader, images, [sample["char"] for sample in samples for _ in sample["forms"]])
    for index, sample in enumerate(samples):
        best = max(range(form_count), key=lambda form: (own[index * form_count + form], near[index * form_count + form]))
        image_index = index * form_count + best
        sample["strokes"], sample["form"] = sample.pop("forms")[best], best
        sample["p"], sample["p_near"], sample["read_as"] = float(own[image_index]), float(near[image_index]), read_as[image_index]
        sample["keep"] = sample["p"] >= keep_probability or (sample["p"] >= MIN_OWN_PROBABILITY and sample["p_near"] >= keep_probability)


def summarize_chars(samples: list[dict], keep_probability: float) -> dict:
    """Per recipe target: made, kept (by recipe, by leeway, placed) and what the dropped read as."""
    per_char = {}
    for char in RECIPES:
        made = [sample for sample in samples if sample["char"] == char]
        if not made:
            continue
        kept = [sample for sample in made if sample["keep"]]
        by_recipe = collections.Counter((sample["alt"], sample["keep"]) for sample in made)
        per_char[char] = {
            "made": len(made), "kept": len(kept), "kept_writers": len({sample["writer"] for sample in kept}),
            "kept_train_writers": len({sample["writer"] for sample in kept if sample["split"] == "train"}),
            "by_recipe": {str(recipe): {"made": by_recipe[(recipe, True)] + by_recipe[(recipe, False)], "kept": by_recipe[(recipe, True)]}
                          for recipe in sorted({recipe for recipe, _ in by_recipe})},
            "by_leeway": sum(sample["keep"] and sample["p"] < keep_probability for sample in made),
            "kept_placed": sum(sample["keep"] and sample["form"] == 1 for sample in made),
            "read_as": dict(collections.Counter(sample["read_as"] for sample in made if not sample["keep"]).most_common(3))}
    return per_char


def build(settings: DeriveSettings = DeriveSettings()) -> dict:
    """Make, read and save the derived samples (out_npz and its .json); returns the json's contents."""
    started = time.time()
    samples, char_data = make_derived_samples(settings.data_path, settings.variants)
    print(f"{len(samples)} made for {len({sample['char'] for sample in samples})} characters, "
          f"{len({sample['writer'] for sample in samples})} writers [{time.time() - started:.0f}s]", flush=True)
    from src.v2.reader import FILTER_CHECKPOINT
    reader = rz.Recognizer(FILTER_CHECKPOINT, settings.device)
    known = set(reader.classes)
    unjudged = sorted({sample["char"] for sample in samples if sample["char"] not in known})
    samples = [sample for sample in samples if sample["char"] in known]
    # each result as designed and placed where the character usually sits: the OCR picks
    judge_samples(samples, reader, settings.keep_probability)
    per_char = summarize_chars(samples, settings.keep_probability)
    if settings.is_sheet_saved:
        save_sheet(samples, SHEET_PATH)
    kept = [sample for sample in samples if sample["keep"]]
    chars, writers, digest = save_labelled_samples(kept, settings.out_npz)
    with open(json_path_for(settings.data_path)) as file:
        source_sha256 = json.load(file)["manifest"]["npz_sha256"]
    by_split = collections.Counter(sample["split"] for sample in kept)
    keep_probability = settings.keep_probability
    info = {"manifest": {"built": time.strftime("%Y-%m-%d"), "from": os.path.basename(settings.data_path),
                         "from_sha256": source_sha256, "made": len(samples), "samples": len(kept), "npz_sha256": digest,
                         "variants": settings.variants, "reader": "broad reader, filter twin (src/v2/reader.py --role filter)",
                         "keep_rule": f"p(target's look-alike group) >= {keep_probability}, "
                                      f"or >= {MIN_OWN_PROBABILITY} with its SIMILAR characters' groups together >= {keep_probability}",
                         "similar": SIMILAR_CHARS,
                         "kept_by_leeway": sum(sample["keep"] and sample["p"] < keep_probability for sample in kept),
                         "per_split": dict(by_split), "unjudged_dropped": unjudged},
            "chars": chars, "writers": writers, "split": {writer: char_data.split_of[writer] for writer in writers},
            "per_char": per_char}
    with open(json_path_for(settings.out_npz), "w") as file:
        json.dump(info, file, ensure_ascii=False, indent=1)
    print(f"kept {len(kept)} of {len(samples)} ({dict(by_split)}), {len(chars)} characters [{time.time() - started:.0f}s]")
    return info


def pick_sheet_samples(made: list[dict], rng) -> list[dict]:
    """Up to SHEET_SAMPLES_PER_CHAR, at least two dropped ones where there are."""
    kept = [sample for sample in made if sample["keep"]]
    dropped = [sample for sample in made if not sample["keep"]]
    picked = [kept[index] for index in rng.permutation(len(kept))[:SHEET_SAMPLES_PER_CHAR - min(2, len(dropped))]]
    return picked + [dropped[index] for index in rng.permutation(len(dropped))[:SHEET_SAMPLES_PER_CHAR - len(picked)]]


def save_sheet(samples: list[dict], path: str) -> str:
    """Per character: a few kept (dark) and dropped (red) samples, with the OCR's p."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    chars = [char for char in RECIPES if any(sample["char"] == char for sample in samples)]
    column_count = 4
    row_count = math.ceil(len(chars) / column_count)
    figure, axes = plt.subplots(row_count, column_count, figsize=(4.2 * column_count, 0.75 * row_count))
    for axis in axes.flat:
        axis.axis("off")
    for axis, char in zip(axes.flat, chars):
        made = [sample for sample in samples if sample["char"] == char]
        x = 0.0
        for sample in pick_sheet_samples(made, rng):
            color = "#1a1a2e" if sample["keep"] else "#c0392b"
            for stroke in sample["strokes"]:
                axis.plot(stroke[:, 0] + x, stroke[:, 1], "-", color=color, lw=0.9)
            axis.text(x, 330, f"{sample['p']:.2f}", fontsize=5, color=color)
            x += max(np.concatenate(sample["strokes"])[:, 0].max(), 300) + 180
        axis.set_title(f"{char}  kept {sum(sample['keep'] for sample in made)}/{len(made)}", fontsize=7, loc="left")
        axis.set_xlim(-50, 5 * 900)
        axis.set_ylim(420, -900)
        axis.set_aspect("equal")
    figure.tight_layout()
    figure.savefig(path, dpi=110, facecolor="white")
    plt.close(figure)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=SOURCE_NPZ, help="the 2.x data whose writers' own samples recipes use")
    parser.add_argument("--out", default=OUT_NPZ)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--variants", type=int, default=VARIANTS)
    parser.add_argument("--keep-p", type=float, default=KEEP_PROBABILITY)
    parser.add_argument("--sheet", action="store_true")
    args = parser.parse_args()
    build(DeriveSettings(args.data, args.out, args.device, args.variants, args.keep_p, args.sheet))


if __name__ == "__main__":
    main()
