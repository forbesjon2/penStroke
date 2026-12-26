"""The broad reader: a second recognizer that knows more than one way to write each symbol.

The judge (results/checkpoints/recognizer.pt) and the audit's fold recognizers learned every
symbol beyond the real Latin letters and digits from the glyph bank, which builds it from one
Hershey design. They read the bank's ∫ ∂ φ γ μ Π ... at ~100% and the same symbols written
another usual way at 0-30% (src/v2/ocr_check.py: a φ as a circle and a stem, a γ with a loop,
a Π whose bar overhangs its legs). As a filter they keep only Hershey-like data; as a score they
measure "looks like the Hershey design", not "legible".

This reader has the judge's classes, input and network (src/eval/recognizer.JudgeNet) and learns from
more than the glyph bank:

* the judge's data: the glyph bank's train writers, real and built (recognizer.build_image_sets);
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
recognizer.FilterNet) decides which new samples are kept (src/v2/derive.py, src/v2/selftrain.py),
so no model is trained toward the reader that grades it.

    python -m src.v2.reader --device mps                  # -> results/checkpoints/reader-broad.pt
    python -m src.v2.reader --device mps --role filter    # -> results/checkpoints/reader-broad-filter.pt
"""
from __future__ import annotations

import argparse
import functools
import json
import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from src.eval import recognizer as rz
from src.paths import CHECKPOINT_DIR, PROJECT_ROOT, V2_RESULTS_DIR
from src.strokes import resample_stroke
from src.v2 import extra

FILTER_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "reader-broad-filter.pt")
REPORT_PATH = os.path.join(V2_RESULTS_DIR, "reader-broad{}.json")


class ReaderRole(NamedTuple):
    checkpoint: str
    variant: str          # a recognizer.NETWORKS key
    seed: int
    report_suffix: str


# Two readers from the same data: one grades (the judge's design), the other filters new data
# (derive.py, selftrain.py; the loss recognizer's design, another seed), so no model is trained
# toward the reader that grades it.
ROLES = {"grade": ReaderRole(rz.BROAD_READER_CHECKPOINT, "judge", 7, ""),
         "filter": ReaderRole(FILTER_CHECKPOINT, "loss", 8, "-filter")}
CAP_HEIGHT = 700.0
OMNIGLOT_TRAIN_DRAWERS = range(1, 15)          # drawers 1-14 train; 15-20 held out
COPIES_REAL = 6
COPIES_FORM = 300
EPOCHS = 8
HELD_OUT_SEED = 12345


# ---- pen paths ----------------------------------------------------------------------------------
def draw_smooth_curve(points: np.ndarray, steps_per_point: int = 12) -> np.ndarray:
    """A Catmull-Rom curve through the points."""
    points = np.vstack([points[0], points, points[-1]])
    curve = []
    for index in range(1, len(points) - 2):
        before, start, end, after = points[index - 1], points[index], points[index + 1], points[index + 2]
        for t in np.linspace(0, 1, steps_per_point, endpoint=False):
            t2, t3 = t * t, t * t * t
            curve.append(0.5 * (2 * start + (-before + end) * t + (2 * before - 5 * start + 4 * end - after) * t2
                                + (-before + 3 * start - 3 * end + after) * t3))
    curve.append(points[-2])
    return np.array(curve)


def draw_polyline(points: np.ndarray, steps_per_segment: int = 12) -> np.ndarray:
    """Straight segments through the points, each split into steps."""
    return np.vstack([np.linspace(points[index], points[index + 1], steps_per_segment, endpoint=False)
                      for index in range(len(points) - 1)] + [points[-1:]])


def list_ellipse_points(center, radii, start: float = 0.25, count: int = 9) -> list[tuple[float, float]]:
    """count + 1 points once round an ellipse, from `start` turns (y down: counter-clockwise)."""
    angles = 2 * np.pi * (start + np.arange(count + 1) / count)
    return [(center[0] + radii[0] * np.cos(angle), center[1] - radii[1] * np.sin(angle)) for angle in angles]


def shift_points(points, dx: float = 0.0, x_scale: float = 1.0) -> list[tuple[float, float]]:
    return [(dx + x * x_scale, y) for x, y in points]


@dataclass(frozen=True)
class FormVariation:
    """How much each drawing of a form varies, as standard deviations unless said: slant (shear),
    width (range of width factors), turn (degrees), wobble (of each point, box units), size (a
    +- share of the height) and vertical shift (cap heights)."""
    slant: float = 0.12
    width_range: tuple[float, float] = (0.85, 1.15)
    turn_degrees: float = 4.0
    wobble: float = 0.02
    size: float = 0.0
    shift: float = 0.0


TRAINING_VARIATION = FormVariation(slant=0.18, width_range=(0.8, 1.2), turn_degrees=6.0, wobble=0.03, size=0.15, shift=0.05)


class FormDrawer:
    """Draws forms as pen paths. A form is (width / height, [("c" | "p", points)]): points in a
    unit box, x right, y down, (0, 0) the top left of the character's usual extent (top, bottom),
    (1, 1) its bottom right; "c" a smooth curve through them, "p" straight segments. A form's own
    extent (a third item) overrides the character's."""

    def __init__(self, point_spacing: float, rng: np.random.Generator, variation: FormVariation = FormVariation()):
        self.point_spacing, self.rng, self.variation = point_spacing, rng, variation

    def draw(self, form, extent: tuple[float, float]) -> list[np.ndarray]:
        """One drawing, randomly varied, resampled at the point spacing; ink left at x = 0."""
        rng, variation = self.rng, self.variation
        aspect, strokes = form[:2]
        top, bottom = form[2] if len(form) > 2 else extent
        height = (bottom - top) * (1 + rng.uniform(-variation.size, variation.size))
        middle = (top + bottom) / 2 + rng.normal(0, variation.shift * CAP_HEIGHT)
        shear = rng.normal(0, variation.slant)
        width = aspect * height * rng.uniform(*variation.width_range)
        angle = np.deg2rad(rng.normal(0, variation.turn_degrees))
        drawn = []
        for kind, points in strokes:
            points = np.array(points, float) + rng.normal(0, variation.wobble, (len(points), 2))
            points = draw_smooth_curve(points) if kind == "c" else draw_polyline(points)
            x, y = points[:, 0] * width, points[:, 1] * height - height / 2
            x = x - shear * y
            turned = np.c_[np.cos(angle) * x - np.sin(angle) * y, np.sin(angle) * x + np.cos(angle) * y + middle]
            drawn.append(resample_stroke(turned, self.point_spacing))
        left = min(stroke[:, 0].min() for stroke in drawn)
        return [stroke - [left, 0] for stroke in drawn]


INTEGRAL = [(0.95, 0.06), (0.8, 0.0), (0.62, 0.04), (0.55, 0.2), (0.5, 0.5), (0.45, 0.8), (0.38, 0.96), (0.2, 1.0), (0.05, 0.94)]
INTEGRAL_UPRIGHT = [(0.85, 0.12), (0.75, 0.0), (0.6, 0.02), (0.52, 0.15), (0.5, 0.5), (0.48, 0.85), (0.4, 0.98), (0.25, 0.98), (0.15, 0.88)]
INTEGRAL_SLANTED = [(1.0, 0.05), (0.86, 0.0), (0.72, 0.1), (0.5, 0.5), (0.3, 0.9), (0.15, 1.0), (0.0, 0.95)]
ELEMENT_OF_ROUND = [(0.9, 0.12), (0.6, 0.06), (0.3, 0.16), (0.14, 0.5), (0.3, 0.84), (0.6, 0.94), (0.9, 0.88)]
ELEMENT_OF_FLAT = [(0.85, 0.1), (0.45, 0.1), (0.2, 0.25), (0.15, 0.5), (0.2, 0.75), (0.45, 0.9), (0.85, 0.9)]
CUP_ROUND = [(0.0, 0.1), (0.08, 0.45), (0.3, 0.62), (0.5, 0.65), (0.7, 0.62), (0.92, 0.45), (1.0, 0.1)]
CUP_POINTED = [(0.02, 0.05), (0.2, 0.48), (0.5, 0.62), (0.8, 0.48), (0.98, 0.05)]
PHI_LOOPED = [(0.3, 0.25), (0.1, 0.45), (0.2, 0.68), (0.5, 0.72), (0.85, 0.6), (0.9, 0.38), (0.7, 0.25), (0.5, 0.35), (0.45, 0.6), (0.4, 1.0)]

ASCENDER_TO_DESCENDER = (-700.0, 250.0)       # from the ascender to the descender (cap 700, y down)

# Common handwritten forms (several per character), as pen paths in a unit box: see FormDrawer.draw. A
# third item is the form's own extent (top, bottom), where it differs from the character's usual
# one (the built data's).
FORMS: dict[str, list] = {
    "∫": [(0.42, [("c", INTEGRAL)]), (0.38, [("c", INTEGRAL_UPRIGHT)]), (0.55, [("c", INTEGRAL_SLANTED)])],
    "∬": [(0.75, [("c", shift_points(INTEGRAL, 0, 0.55)), ("c", shift_points(INTEGRAL, 0.45, 0.55))]),
          (0.7, [("c", shift_points(INTEGRAL_UPRIGHT, 0, 0.5)), ("c", shift_points(INTEGRAL_UPRIGHT, 0.4, 0.5))]),
          (0.9, [("c", shift_points(INTEGRAL_SLANTED, 0, 0.6)), ("c", shift_points(INTEGRAL_SLANTED, 0.4, 0.6))])],
    "∮": [(0.6, [("c", shift_points(INTEGRAL, 0.2, 0.6)), ("c", list_ellipse_points((0.5, 0.5), (0.42, 0.14)))]),
          (0.5, [("c", shift_points(INTEGRAL_UPRIGHT, 0.1, 0.8)), ("c", list_ellipse_points((0.5, 0.5), (0.3, 0.11)))]),
          (0.7, [("c", shift_points(INTEGRAL_SLANTED, 0.1, 0.8)), ("c", list_ellipse_points((0.5, 0.5), (0.36, 0.16)))])],
    "∂": [(0.7, [("c", [(0.15, 0.2), (0.35, 0.03), (0.6, 0.0), (0.8, 0.12), (0.88, 0.4), (0.8, 0.72), (0.6, 0.95),
                        (0.35, 1.0), (0.15, 0.88), (0.12, 0.68), (0.3, 0.52), (0.6, 0.5), (0.85, 0.6)])]),
          (0.7, [("c", [(0.1, 0.12), (0.3, 0.0), (0.6, 0.02), (0.8, 0.25), (0.85, 0.55), (0.7, 0.88), (0.45, 1.0),
                        (0.2, 0.92), (0.12, 0.7), (0.28, 0.5), (0.55, 0.48), (0.8, 0.62)])]),
          (0.75, [("c", [(0.85, 0.58), (0.6, 0.45), (0.3, 0.5), (0.12, 0.75), (0.32, 0.98), (0.65, 0.95), (0.85, 0.72),
                         (0.9, 0.4), (0.75, 0.1), (0.5, 0.0), (0.28, 0.08)])])],
    "∈": [(0.75, [("c", ELEMENT_OF_ROUND), ("p", [(0.14, 0.5), (0.8, 0.5)])]), (0.7, [("c", ELEMENT_OF_FLAT), ("p", [(0.15, 0.5), (0.7, 0.5)])])],
    "∉": [(0.75, [("c", ELEMENT_OF_ROUND), ("p", [(0.14, 0.5), (0.8, 0.5)]), ("p", [(0.75, -0.05), (0.3, 1.05)])]),
          (0.7, [("c", ELEMENT_OF_FLAT), ("p", [(0.15, 0.5), (0.7, 0.5)]), ("p", [(0.85, 0.05), (0.15, 0.95)])]),
          (0.75, [("c", ELEMENT_OF_ROUND), ("p", [(0.14, 0.5), (0.8, 0.5)]), ("p", [(0.55, -0.1), (0.45, 1.1)])])],
    "Π": [(0.8, [("p", [(0.08, 0.03), (0.92, 0.02)]), ("p", [(0.12, 0.03), (0.12, 1.0)]), ("p", [(0.88, 0.02), (0.88, 1.0)])]),
          (0.85, [("p", [(0.0, 0.05), (1.0, 0.03)]), ("p", [(0.22, 0.05), (0.2, 1.0)]), ("p", [(0.78, 0.04), (0.8, 1.0)])]),
          (0.8, [("p", [(0.12, 1.0), (0.12, 0.03), (0.88, 0.03), (0.88, 1.0)])]),
          (0.85, [("p", [(0.0, 0.04), (1.0, 0.04)]), ("c", [(0.25, 0.05), (0.24, 0.7), (0.15, 1.0)]),
                  ("c", [(0.72, 0.05), (0.74, 0.8), (0.85, 1.0)])])],
    "Ψ": [(0.85, [("c", CUP_ROUND), ("p", [(0.5, 0.0), (0.5, 1.0)])]),
          (0.85, [("c", CUP_POINTED), ("p", [(0.5, 0.0), (0.5, 1.0)])]),
          (0.75, [("c", [(0.05, 0.2), (0.12, 0.5), (0.5, 0.7), (0.88, 0.5), (0.95, 0.2)]), ("p", [(0.5, 0.05), (0.5, 1.0)])])],
    "Φ": [(0.85, [("c", list_ellipse_points((0.5, 0.5), (0.48, 0.28))), ("p", [(0.5, 0.0), (0.5, 1.0)])]),
          (0.75, [("c", list_ellipse_points((0.5, 0.5), (0.45, 0.33))), ("p", [(0.5, 0.0), (0.5, 1.0)])])],
    "ψ": [(0.8, [("c", [(0.0, 0.3), (0.08, 0.3), (0.12, 0.5), (0.2, 0.68), (0.5, 0.76), (0.8, 0.68), (0.92, 0.45), (0.95, 0.3)]),
                 ("p", [(0.5, 0.0), (0.5, 1.0)])]),
          (0.8, [("c", [(0.02, 0.3), (0.1, 0.55), (0.5, 0.72), (0.9, 0.55), (0.98, 0.3)]), ("p", [(0.5, 0.05), (0.5, 1.0)])]),
          (0.75, [("c", [(0.0, 0.32), (0.18, 0.62), (0.5, 0.7), (0.78, 0.6), (0.9, 0.3)]), ("c", [(0.6, 0.0), (0.5, 0.5), (0.4, 1.0)])])],
    "φ": [(0.8, [("c", list_ellipse_points((0.5, 0.5), (0.45, 0.22))), ("p", [(0.5, 0.0), (0.5, 1.0)])]),
          (0.65, [("c", list_ellipse_points((0.5, 0.47), (0.45, 0.26))), ("p", [(0.5, 0.0), (0.5, 1.0)])], ASCENDER_TO_DESCENDER),
          (0.75, [("c", list_ellipse_points((0.5, 0.48), (0.42, 0.25))), ("c", [(0.55, 0.0), (0.5, 0.5), (0.45, 1.0)])]),
          (0.8, [("c", PHI_LOOPED)])],
    "ϕ": [(0.8, [("c", PHI_LOOPED)]),
          (0.85, [("c", [(0.25, 0.3), (0.08, 0.5), (0.25, 0.7), (0.55, 0.7), (0.85, 0.55), (0.82, 0.32), (0.6, 0.3),
                         (0.52, 0.5), (0.5, 0.75), (0.48, 1.0)])]),
          (0.8, [("c", list_ellipse_points((0.5, 0.5), (0.45, 0.22))), ("p", [(0.5, 0.0), (0.5, 1.0)])]),
          (0.65, [("c", list_ellipse_points((0.5, 0.47), (0.45, 0.26))), ("p", [(0.5, 0.0), (0.5, 1.0)])], ASCENDER_TO_DESCENDER)],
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
    "θ": [(0.6, [("c", list_ellipse_points((0.5, 0.5), (0.48, 0.5), count=11)), ("p", [(0.05, 0.5), (0.95, 0.5)])]),
          (0.6, [("c", list_ellipse_points((0.5, 0.5), (0.46, 0.5), count=11) + [(0.95, 0.5), (0.05, 0.5)])])],
    "Σ": [(0.8, [("p", [(0.95, 0.05), (0.0, 0.0), (0.55, 0.5), (0.0, 1.0), (1.0, 0.95)])]),
          (0.75, [("p", [(0.9, 0.0), (0.05, 0.0), (0.5, 0.5), (0.05, 1.0), (0.95, 1.0)])])],
    "Ω": [(0.9, [("c", [(0.0, 1.0), (0.3, 1.0), (0.18, 0.75), (0.1, 0.45), (0.2, 0.12), (0.5, 0.0), (0.8, 0.12), (0.9, 0.45),
                        (0.82, 0.75), (0.7, 1.0), (1.0, 1.0)])])],
    "Δ": [(0.9, [("p", [(0.5, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.0)])])],
}
# The usual extent (top, bottom; cap 700, y down) of a character the built data has none of.
FALLBACK_EXTENT = {"∂": (-720.0, 10.0), "∬": (-760.0, 180.0), "∮": (-760.0, 180.0), "∉": (-560.0, 40.0), "∈": (-520.0, 20.0)}


def measure_form_extents(bank, chars) -> dict[str, tuple[float, float]]:
    """Each character's usual (top, bottom): the built data's, else FALLBACK_EXTENT's."""
    extents = extra.measure_built_extents(bank, chars)
    return {char: extents.get(char, FALLBACK_EXTENT.get(char, (-700.0, 0.0))) for char in chars}


def draw_form_samples(point_spacing: float, seed: int = 0, copies: int = COPIES_FORM) -> list[tuple[str, list[np.ndarray]]]:
    """(char, strokes): `copies` varied drawings of every form of FORMS."""
    from src.glyphbank.bank import get_bank
    drawer = FormDrawer(point_spacing, np.random.default_rng(seed), TRAINING_VARIATION)
    extents = measure_form_extents(get_bank(), "".join(FORMS))
    return [(char, drawer.draw(form, extents[char])) for char, forms in FORMS.items() for form in forms for _ in range(copies)]


def draw_varied_copies(strokes: list[np.ndarray], rng, copies: int) -> list[list[np.ndarray]]:
    """`copies` drawings of a real sample with a random slant, width and size about its middle."""
    varied = []
    middle = np.concatenate(strokes)[:, 1].mean()
    for _ in range(copies):
        shear, width, size = rng.normal(0, 0.12), rng.uniform(0.85, 1.15), rng.uniform(0.9, 1.1)
        varied.append([np.c_[(stroke[:, 0] - shear * (stroke[:, 1] - middle)) * width * size,
                             middle + (stroke[:, 1] - middle) * size] for stroke in strokes])
    return varied


# ---- data ---------------------------------------------------------------------------------------
def draw_images_in_pool(items, worker_count: int) -> np.ndarray:
    """Images of [(label, strokes)], drawn by `worker_count` processes."""
    with mp.get_context("spawn").Pool(worker_count) as pool:
        return np.stack(pool.map(functools.partial(rz.draw_image, cap_height=CAP_HEIGHT),
                                 [strokes for _, strokes in items], chunksize=256))


def load_plucoll_letters(split: str) -> list[tuple[str, list[np.ndarray]]]:
    """(char, strokes) of the PluColl letters of src/v2/extra.py whose writers are in the split."""
    with open(extra.OUT_JSON) as file:
        info = json.load(file)
    with np.load(extra.OUT_NPZ) as stored:
        arrays = {key: stored[key] for key in stored.files}
    letters = []
    for index in range(len(arrays["n"])):
        writer = info["writers"][arrays["writer"][index]]
        if info["source"][writer] != "plucoll-1994" or info["split"][writer] != split:
            continue
        count = arrays["n"][index]
        points, stroke_ids = arrays["pts"][index, :count].astype(np.float64), arrays["sids"][index, :count]
        letters.append((info["chars"][arrays["char"][index]],
                        [points[stroke_ids == stroke] for stroke in range(int(stroke_ids.max()) + 1) if (stroke_ids == stroke).any()]))
    return letters


def load_omniglot_by_role(point_spacing: float) -> tuple[list, list]:
    """(training, held out) Omniglot letters as (char, strokes, writer), by drawer."""
    from src.glyphbank.bank import get_bank
    samples, _ = extra.load_omniglot_letters(get_bank(), point_spacing)
    letters = [(sample["char"], sample["strokes"], sample["writer"]) for sample in samples]
    is_training = [int(writer[-2:]) in OMNIGLOT_TRAIN_DRAWERS for _, _, writer in letters]
    return ([letter for letter, training in zip(letters, is_training) if training],
            [letter for letter, training in zip(letters, is_training) if not training])


def measure_read_rates(probabilities: np.ndarray, classes: list[str], labels: list[str]) -> tuple[float, dict]:
    """Overall and per-character share of top readings in the label's look-alike group."""
    top_readings = [classes[column] for column in probabilities.argmax(1)]
    is_read = np.array([rz.is_read_as_same(reading, label) for reading, label in zip(top_readings, labels)])
    per_char = {}
    for char in dict.fromkeys(labels):
        is_char = np.array([label == char for label in labels])
        per_char[char] = round(float(is_read[is_char].mean()), 3)
    return round(float(is_read.mean()), 4), per_char


# ---- training -------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ReaderSettings:
    role: str = "grade"            # a ROLES key
    device: str = "cpu"
    worker_count: int = 6
    epochs: int = EPOCHS


class ReaderTraining:
    """Trains one broad reader: builds its images, trains it, reads what it never saw, saves it."""

    def __init__(self, settings: ReaderSettings):
        from src import charset as cs
        from src.glyphbank.bank import get_bank
        self.settings, self.role = settings, ROLES[settings.role]
        self.classes = cs.list_all_chars()
        self.point_spacing = extra.measure_uji_point_spacing(get_bank())
        self.omniglot_training, self.omniglot_held_out = load_omniglot_by_role(self.point_spacing)
        self.image_sets: dict = {}

    def build_images(self) -> dict:
        """{"train" | "val" | "test": (images, class indices)}: the judge's glyph bank images plus,
        for training, PluColl's train writers, Omniglot's training drawers and FORMS."""
        started = time.time()
        class_index = {char: index for index, char in enumerate(self.classes)}
        bank_sets = rz.build_image_sets(self.classes, copies=4, worker_count=self.settings.worker_count)
        print(f"glyph bank: { {split: len(images) for split, (images, _) in bank_sets.items()} } "
              f"[{time.time() - started:.0f}s]", flush=True)
        rng = np.random.default_rng(self.role.seed)
        more = [(char, strokes) for char, strokes in load_plucoll_letters("train") if char in class_index]
        more += [(char, copy) for char, strokes, _ in self.omniglot_training if char in class_index
                 for copy in draw_varied_copies(strokes, rng, COPIES_REAL)]
        forms = draw_form_samples(self.point_spacing, self.role.seed)
        more += forms
        more_images = draw_images_in_pool(more, self.settings.worker_count)
        more_labels = np.array([class_index[char] for char, _ in more])
        print(f"PluColl + Omniglot + forms: {len(more)} images ({len(forms)} from forms) "
              f"[{time.time() - started:.0f}s]", flush=True)
        train_images, train_labels = bank_sets["train"]
        self.image_sets = {"train": (np.concatenate([train_images, more_images]), np.concatenate([train_labels, more_labels])),
                           "val": bank_sets["val"], "test": bank_sets["test"]}
        return self.image_sets

    def train(self):
        settings = rz.TrainingSettings(epochs=self.settings.epochs, device=self.settings.device,
                                       variant=self.role.variant, seed=self.role.seed)
        return rz.train_recognizer(self.classes, self.image_sets, settings)

    def list_held_out_sets(self) -> dict[str, tuple[np.ndarray, list[str]]]:
        """name -> (images, labels) of what no reader trained on."""
        from src.glyphbank.bank import get_bank
        from src.v2 import ocr_check
        worker_count = self.settings.worker_count
        held_out = {}
        for split in ("val", "test"):
            images, labels = self.image_sets[split]
            held_out[f"glyph bank {split} writers"] = (images, [self.classes[label] for label in labels])
        plucoll = load_plucoll_letters("val")
        held_out["PluColl val writers"] = (draw_images_in_pool(plucoll, worker_count), [char for char, _ in plucoll])
        for alphabet in ("greek", "latin"):
            letters = [(char, strokes) for char, strokes, writer in self.omniglot_held_out if alphabet in writer]
            held_out[f"Omniglot {alphabet}, drawers 15-20"] = (draw_images_in_pool(letters, worker_count),
                                                                [char for char, _ in letters])
        drawer = FormDrawer(self.point_spacing, np.random.default_rng(HELD_OUT_SEED))
        extents = measure_form_extents(get_bank(), ocr_check.TARGETS)
        hand = [(char, drawer.draw(ocr_check.HAND[char], extents[char]))
                for char in ocr_check.TARGETS for _ in range(ocr_check.VARIANTS)]
        held_out["ocr_check.HAND pen paths"] = (draw_images_in_pool(hand, worker_count), [char for char, _ in hand])
        return held_out

    def report(self, net) -> dict:
        """The broad reader and the judge on what neither trained on."""
        device = self.settings.device
        judge = rz.Recognizer(device=device)
        report = {}
        for name, (images, labels) in self.list_held_out_sets().items():
            broad_rate, broad_per_char = measure_read_rates(rz.predict_probabilities(net, images, device), self.classes, labels)
            judge_rate, judge_per_char = measure_read_rates(judge.read_probabilities(images), judge.classes, labels)
            report[name] = {"n": len(labels), "broad": broad_rate, "judge": judge_rate}
            if name.startswith(("Omniglot greek", "ocr_check")):
                report[name]["per_char"] = {char: {"broad": broad_per_char[char], "judge": judge_per_char[char]}
                                            for char in broad_per_char}
            print(f"{name:34s} {len(labels):6d}  broad {broad_rate:6.1%}  judge {judge_rate:6.1%}", flush=True)
        return report

    def save(self, net, report: dict) -> str:
        """Save the reader's checkpoint and its report; the report's path."""
        import torch
        role = self.role
        form_counts = {char: len(forms) for char, forms in FORMS.items()}
        train_image_count = len(self.image_sets["train"][1])
        os.makedirs(os.path.dirname(role.checkpoint), exist_ok=True)
        torch.save({"model": net.state_dict(), "classes": self.classes, "img": rz.IMAGE_SIZE,
                    "frame": [rz.FRAME_TOP, rz.FRAME_BOTTOM], "variant": role.variant, "role": self.settings.role,
                    "report": report, "train_images": train_image_count,
                    "omniglot_train_drawers": list(OMNIGLOT_TRAIN_DRAWERS), "forms": form_counts}, role.checkpoint)
        report_path = REPORT_PATH.format(role.report_suffix)
        with open(report_path, "w") as file:
            json.dump({"checkpoint": os.path.relpath(role.checkpoint, PROJECT_ROOT), "role": self.settings.role,
                       "design": role.variant, "train_images": train_image_count, "forms": form_counts,
                       "copies_per_form": COPIES_FORM, "held_out": report}, file, ensure_ascii=False, indent=1)
        return report_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--role", default="grade", choices=list(ROLES))
    args = parser.parse_args()
    started = time.time()
    training = ReaderTraining(ReaderSettings(args.role, args.device, args.workers, args.epochs))
    training.build_images()
    net = training.train()
    report_path = training.save(net, training.report(net))
    print(f"saved {training.role.checkpoint}, {report_path} [{time.time() - started:.0f}s]")


if __name__ == "__main__":
    main()
