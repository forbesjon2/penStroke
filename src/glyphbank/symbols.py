"""Characters no writer wrote: superscripts, subscripts, accented letters, math
operators and symbols, Greek, Latin-1 and Windows-1252 punctuation.

Each glyph is built for one writer, in that writer's own hand wherever the data allows:

* superscripts and subscripts (² ₓ ⁿ ⁺ ...): the writer's own digit or letter path, shrunk,
  raised or lowered, plus slight smooth noise;
* accented letters (à ê ö ç ā ...): the writer's letter plus accents cut from their own
  accented samples (UJI has á é í ó ú ñ ü and capitals); other accents are drawn from those;
* operators, arrows, bars, brackets, dots (= + − ± ≤ → | [ ∴ ...): built from the writer's own
  "-", "<", ">", "x", "o", "8", "." and "'" strokes, so the pen wobble is theirs;
* the rest (Greek lowercase, Σ ∫ ∂ ∇ ∈ ⊂ ∪ ...): a Hershey single-stroke design
  (data/symbols/hershey.json) at the writer's size and slant, plus smooth noise.

Everything is in font units: y down, baseline 0, the writer's digit height is `cap_height`.
Recipe coordinates below are in cap heights (x right, y down).
"""
from __future__ import annotations

import itertools
import json
import math
import os
import unicodedata
from dataclasses import dataclass

import numpy as np

from src.paths import SYMBOLS_DIR
from src.seeds import make_rng
from src.strokes import (
    arc_lengths,
    augment_points,
    center_strokes_at,
    fit_strokes_to_box,
    flip_strokes,
    ink_box,
    is_dot,
    mirror_strokes,
    move_strokes,
    respace_unevenly,
    rotate_strokes,
    scale_strokes,
    split_strokes,
    subdivide_stroke,
)

HERSHEY_JSON = os.path.join(SYMBOLS_DIR, "hershey.json")

AXIS = 0.43                # math axis (centre of - = +), cap heights above the baseline
AXIS_Y = -AXIS             # the same, as a y coordinate (y down)
OPERATOR_WIDTH = 0.6
EQUALS_GAP = 0.27          # distance between the lines of =
SCRIPT_SCALE = 0.62        # superscript / subscript size
SUPERSCRIPT_RAISE = 0.45   # superscript baseline above the baseline
SUBSCRIPT_DROP = 0.22      # subscript baseline below the baseline
ACCENT_GAP = 0.09          # accent above the letter, when the writer's own samples don't say
WOBBLE_AMPLITUDE = 0.011   # smooth wobble amplitude, cap heights, at neatness 0.5

_hershey_designs: dict | None = None


def load_hershey_designs() -> dict:
    global _hershey_designs
    if _hershey_designs is None:
        with open(HERSHEY_JSON) as handle:
            _hershey_designs = json.load(handle)["glyphs"]
    return _hershey_designs


class UnbuildableCharacterError(KeyError):
    """The writer lacks what this character is built from, or there is no recipe."""


# ---- combining marks -------------------------------------------------------------------------
MARKS_ABOVE = {"̀": "grave", "́": "acute", "̂": "circumflex", "̃": "tilde",
               "̄": "macron", "̅": "overline", "̆": "breve", "̇": "dot",
               "̈": "diaeresis", "̊": "ring", "̋": "double_acute", "̌": "caron",
               "̑": "inverted_breve", "⃗": "vector", "⃖": "vector_left",
               "⃡": "vector_both", "͂": "tilde"}
MARKS_BELOW = {"̧": "cedilla", "̨": "ogonek", "̣": "dot", "̱": "macron",
               "̲": "underline", "̤": "diaeresis", "̰": "tilde", "̭": "circumflex"}
MARKS_OVERLAID = {"̸": "long_slash", "̷": "short_slash", "̶": "long_bar", "̵": "short_bar"}
# where the writer's own accents are: kind -> (lowercase samples, uppercase samples)
OWN_ACCENT_SOURCES = {"acute": ("áéíóú", "ÁÉÍÓÚ"), "tilde": ("ñ", "Ñ"), "diaeresis": ("ü", "Ü")}
# spacing accents in Latin-1 / Windows-1252 and modifier letters: drawn on their own, above x-height
SPACING_ACCENTS = {"`": "grave", "´": "acute", "¨": "diaeresis", "¯": "macron", "¸": "cedilla",
                   "˘": "breve", "˙": "dot", "˚": "ring", "˛": "ogonek", "˜": "tilde", "˝": "double_acute",
                   "ˆ": "circumflex", "ˇ": "caron", "ˉ": "macron", "ˊ": "acute", "ˋ": "grave"}

# Greek and other letters that look like a Latin one: written with the writer's Latin letter.
DRAWN_AS = {"Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M",
            "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X", "ο": "o", "ℓ": "l",
            "‐": "-", "‑": "-", "­": "-", "‚": ",", "’": "'", "ʼ": "'", "＋": "+", "－": "−"}

DASH_WIDTHS = {"−": OPERATOR_WIDTH, "‒": 0.55, "–": 0.5, "—": 1.0, "―": 1.0, "⁃": 0.3}


@dataclass(frozen=True)
class GlyphRequest:
    """Who a character is written for and how: variation comes from the position in the run and
    the seed; lowercase letters are scaled by lowercase_scale about the baseline."""
    writer: str
    position: int = 0
    seed: int = 0
    neatness: float = 0.5
    lowercase_scale: float = 1.0


@dataclass(frozen=True)
class Placement:
    """A glyph scaled to a height or a width (cap heights) and centred at (center_x, center_y);
    without center_x it starts at x = 0, without center_y it sits on the math axis."""
    height: float | None = None
    width: float | None = None
    center_x: float | None = None
    center_y: float | None = None


@dataclass(frozen=True)
class ArrowStyle:
    has_both_heads: bool = False
    is_double: bool = False
    variant: int = 0


@dataclass(frozen=True)
class Accent:
    kind: str
    is_upper: bool


class SymbolBuilder:
    """Builds glyphs for one writer at one position, from their own strokes and designs."""

    def __init__(self, bank, request: GlyphRequest, rng: np.random.Generator):
        self.bank, self.request, self.rng = bank, request, rng
        self.writer = request.writer
        self.neatness, self.lowercase_scale = request.neatness, request.lowercase_scale
        metrics = bank.measure_style(request.writer)
        self.cap_height = metrics.cap_height
        self.x_height = metrics.x_height * request.lowercase_scale / metrics.cap_height    # in cap heights
        self.slant = bank.measure_slant(request.writer)
        self.accents = AccentPlacer(self)
        self._paren_extent = None

    # ---- the writer's own samples -----------------------------------------------------------
    def has_sample(self, char: str) -> bool:
        return self.bank.has_sample(self.writer, char)

    def get_own_strokes(self, char: str, variant: int = 0, is_augmented: bool = True):
        """The writer's sample of `char` (one of their repetitions), augmented, about the baseline."""
        indices = self.bank.get_sample_indices(self.writer, char)
        if not indices:
            raise UnbuildableCharacterError(f"style {self.writer!r} has no sample for {char!r}")
        index = indices[(self.request.position + self.request.seed + variant) % len(indices)]
        points = self.bank.get_sample_points(index) * (self.lowercase_scale if char.islower() else 1.0)
        if is_augmented:
            points = augment_points(points, self.rng, self.neatness)
        return split_strokes(points, self.bank.get_sample_stroke_ids(index))

    # ---- primitives built from the writer's strokes -------------------------------------------
    def to_font_units(self, x, y):
        """A point given in cap heights, upright design -> font units in the writer's slant."""
        return np.array([(x - self.slant * y) * self.cap_height, y * self.cap_height])

    def get_dash_profile(self, variant: int = 0):
        """The writer's "-" as a path from (0, 0) to (1, 0) (their own wobble, at most 6% off)."""
        stroke = max(self.get_own_strokes("-", variant), key=lambda candidate: np.ptp(candidate[:, 0]))
        if stroke[-1, 0] < stroke[0, 0]:
            stroke = stroke[::-1]
        # only the main left-to-right sweep: writers start a dash with a lead-in curl and end it
        # with a flick back, which on a long line would show as a retraced hook
        rightmost = int(np.argmax(stroke[:, 0]))
        leftmost = int(np.argmin(stroke[: rightmost + 1, 0]))
        stroke = stroke[leftmost: rightmost + 1]
        stroke = stroke[np.r_[True, np.linalg.norm(np.diff(stroke, axis=0), axis=1) > 1e-6]]
        if len(stroke) < 2:
            return np.array([[0.0, 0.0], [1.0, 0.0]])
        travel = stroke[-1] - stroke[0]
        length = max(np.linalg.norm(travel), 1e-6)
        angle = math.atan2(travel[1], travel[0])
        cosine, sine = math.cos(-angle), math.sin(-angle)
        profile = ((stroke - stroke[0]) @ np.array([[cosine, -sine], [sine, cosine]]).T) / length
        profile[:, 0] = np.clip(np.maximum.accumulate(profile[:, 0]), 0.0, 1.0)
        deviation = np.abs(profile[:, 1]).max()
        if deviation > 0.06:
            profile[:, 1] *= 0.06 / deviation
        return profile

    def draw_line(self, start, end, variant: int = 0):
        """A straight stroke between two points in cap heights, drawn with the writer's dash."""
        return self.draw_line_in_font_units(self.to_font_units(*start), self.to_font_units(*end), variant)

    def draw_line_in_font_units(self, start, end, variant: int = 0):
        start, end = np.asarray(start, float), np.asarray(end, float)
        profile = self.get_dash_profile(variant)
        travel = end - start
        length = np.linalg.norm(travel)
        along = travel / max(length, 1e-6)
        across = np.array([-along[1], along[0]])
        return start + length * (profile[:, :1] * along + profile[:, 1:2] * across)

    def draw_polyline(self, points, variant: int = 0, is_closed: bool = False):
        """One stroke through the points (cap heights), each leg a writer's dash."""
        points = list(points) + ([points[0]] if is_closed else [])
        legs = [self.draw_line(start, end, variant + leg) for leg, (start, end) in enumerate(itertools.pairwise(points))]
        return np.concatenate([legs[0]] + [leg[1:] for leg in legs[1:]])

    def draw_curve(self, points):
        """A smooth stroke through the points (cap heights): for small marks with no writer source."""
        path = np.array([self.to_font_units(*point) for point in points])
        distance = arc_lengths(path)
        at = np.linspace(0, distance[-1], max(8, 4 * len(points)))
        return np.stack([np.interp(at, distance, path[:, 0]), np.interp(at, distance, path[:, 1])], axis=1)

    def draw_dot(self, center, variant: int = 0):
        """The writer's "." centred at `center` (cap heights)."""
        strokes = self.get_own_strokes(".", variant) if self.has_sample(".") \
            else [np.array([[0.0, 0.0], [0.01, 0.0]]) * self.cap_height]
        center_point = self.to_font_units(*center)
        return center_strokes_at(strokes, center_point[0], center_point[1])

    def draw_sized(self, char, placement: Placement, variant: int = 0):
        """The writer's `char` (or any buildable glyph) scaled to a height or width and centred."""
        strokes = self.build_glyph(char, variant)
        left, top, right, bottom = ink_box(strokes)
        if placement.height:
            scale = placement.height * self.cap_height / max(bottom - top, 1e-6)
        else:
            scale = placement.width * self.cap_height / max(right - left, 1e-6)
        strokes = scale_strokes(strokes, scale)
        center = self.to_font_units(placement.center_x if placement.center_x is not None else 0.0,
                                    placement.center_y if placement.center_y is not None else AXIS_Y)
        if placement.center_x is None:
            strokes = move_strokes(strokes, -ink_box(strokes)[0], 0)
            center[0] = (ink_box(strokes)[2]) / 2
        return center_strokes_at(strokes, center[0], center[1])

    def draw_arrowhead(self, tip, direction, style: ArrowStyle):
        """The writer's ">" turned to point along `direction`, its tip at `tip` (font units)."""
        size = 0.38 if style.is_double else 0.3
        strokes = self.get_own_strokes(">", style.variant)
        _, top, right, bottom = ink_box(strokes)
        strokes = scale_strokes(move_strokes(strokes, -right, -(top + bottom) / 2), size * self.cap_height / max(bottom - top, 1e-6))
        if style.is_double:
            strokes = scale_strokes(strokes, 1.25, 1.35)
        angle = math.atan2(direction[1], direction[0])
        return move_strokes(rotate_strokes(strokes, angle, (0.0, 0.0)), tip[0], tip[1])

    def draw_arrow(self, start, end, style: ArrowStyle = ArrowStyle()):
        start, end = self.to_font_units(*start), self.to_font_units(*end)
        along = (end - start) / max(np.linalg.norm(end - start), 1e-6)
        variant = style.variant
        if style.is_double:
            beside = np.array([-along[1], along[0]]) * 0.09 * self.cap_height
            head_room = along * 0.12 * self.cap_height
            strokes = [self.draw_line_in_font_units(start + beside, end + beside - head_room * (1 + style.has_both_heads), variant),
                       self.draw_line_in_font_units(start - beside - (head_room if style.has_both_heads else 0),
                                                    end - beside - head_room, variant + 1)]
            if style.has_both_heads:
                strokes = [self.draw_line_in_font_units(start + beside + head_room, end + beside - head_room, variant),
                           self.draw_line_in_font_units(start - beside + head_room, end - beside - head_room, variant + 1)]
        else:
            strokes = [self.draw_line_in_font_units(start, end, variant)]
        strokes += self.draw_arrowhead(end, along, style)
        if style.has_both_heads:
            strokes += self.draw_arrowhead(start, -along, ArrowStyle(True, style.is_double, variant + 1))
        return strokes

    def draw_hershey_design(self, char: str):
        """A Hershey single-stroke design at the writer's size and slant."""
        design = load_hershey_designs().get(char)
        if design is None:
            raise UnbuildableCharacterError(f"no Hershey design for {char!r}")
        strokes = [np.asarray(stroke, float) for stroke in design["strokes"]]
        ys = np.concatenate(strokes)[:, 1]
        is_x_height_glyph = char.islower() and ys.min() > -0.75
        scale = (self.x_height / 0.6667) if is_x_height_glyph else 1.0
        return [np.array([self.to_font_units(x * scale, y * scale) for x, y in stroke]) for stroke in strokes]

    def measure_paren_extent(self):
        """Top and bottom of the writer's "(" in cap heights (brackets and bars match it)."""
        if self._paren_extent is None:
            if self.has_sample("("):
                _, top, _, bottom = ink_box(self.get_own_strokes("(", 0))
                self._paren_extent = (top / self.cap_height, bottom / self.cap_height)
            else:
                self._paren_extent = (-1.0, 0.18)
        return self._paren_extent

    def measure_box_in_cap_heights(self, strokes):
        return tuple(edge / self.cap_height for edge in ink_box(strokes))

    def draw_tilde(self, center_y, width, variant: int = 0):
        """A tilde operator from the writer's own ñ tilde, stretched to `width` and centred at center_y."""
        try:
            strokes, _, _ = self.accents.cut_own_accent(Accent("tilde", False), variant)
        except UnbuildableCharacterError:
            strokes = [self.draw_curve([(0, 0.04), (0.12, -0.05), (0.3, 0.03), (0.48, 0.05), (0.6, -0.04)])]
        box = {"left": 0, "right": width * self.cap_height, "top": (center_y - 0.07) * self.cap_height,
               "bottom": (center_y + 0.07) * self.cap_height}
        return fit_strokes_to_box(strokes, box, keeps_aspect=False)

    # ---- glyphs ---------------------------------------------------------------------------------
    def build_glyph(self, char: str, variant: int = 0):
        """Strokes for one character (or a base plus combining marks)."""
        if len(char) > 1:
            base, marks = char[0], list(char[1:])
            if base in ("i", "j") and any(mark in MARKS_ABOVE for mark in marks):
                base_strokes = self.build_dotless(base)
            else:
                base_strokes = self.build_glyph(base, variant)
            return self.accents.add_accents(base_strokes, marks, base)
        if self.has_sample(char):
            return self.get_own_strokes(char, variant)
        if char in DRAWN_AS:
            return self.build_glyph(DRAWN_AS[char], variant)
        if char in RECIPES:
            return RECIPES[char](self, char, variant)
        if char in load_hershey_designs():
            return self.draw_hershey_design(char)
        return self.build_from_decomposition(char, variant)

    def build_dotless(self, char):
        body, marks = self.accents.split_off_marks(self.get_own_strokes(char))
        return body if marks else self.get_own_strokes(char)

    def build_from_decomposition(self, char: str, variant: int = 0):
        decomposition = unicodedata.decomposition(char)
        if not decomposition:
            raise UnbuildableCharacterError(f"no recipe for {char!r} (U+{ord(char):04X})")
        tag = None
        if decomposition.startswith("<"):
            tag, _, decomposition = decomposition.partition(" ")
        parts = [chr(int(code, 16)) for code in decomposition.split()]
        if tag is None:                                            # canonical: base + combining marks
            return self.build_glyph("".join(parts), variant)
        if tag in ("<super>", "<sub>") and len(parts) == 1:
            strokes = scale_strokes(self.build_glyph(parts[0], variant), SCRIPT_SCALE)
            return move_strokes(strokes, 0, (-SUPERSCRIPT_RAISE if tag == "<super>" else SUBSCRIPT_DROP) * self.cap_height)
        if tag == "<fraction>":
            return self.build_vulgar_fraction(parts, variant)
        if tag == "<font>" and len(parts) == 1:
            if "DOUBLE-STRUCK" in unicodedata.name(char, ""):
                return self.build_double_struck(parts[0], variant)
            return self.build_glyph(parts[0], variant)
        if tag == "<circle>":
            return self.build_circled(parts, variant)
        if tag == "<compat>" and len(parts) == 2 and parts[0] == " " and unicodedata.combining(parts[1]):
            return self.build_spacing_accent(parts[1])
        if tag in ("<compat>", "<noBreak>", "<narrow>", "<wide>", "<small>") and " " not in parts:
            return self.build_row(parts, variant) if len(parts) > 1 else self.build_glyph(parts[0], variant)
        raise UnbuildableCharacterError(f"no recipe for {char!r} ({tag})")

    def build_circled(self, parts, variant: int = 0):
        inner = self.build_row(parts, variant)
        ring = self.draw_sized("O", Placement(height=1.05, center_x=0.0, center_y=-0.5), variant)
        ring_left, ring_top, ring_right, ring_bottom = ink_box(ring)
        ring_height = ring_bottom - ring_top
        inner = fit_strokes_to_box(inner, {"top": ring_top + 0.3 * ring_height, "bottom": ring_bottom - 0.3 * ring_height})
        inner_left, _, inner_right, _ = ink_box(inner)
        return ring + move_strokes(inner, (ring_left + ring_right) / 2 - (inner_left + inner_right) / 2, 0)

    def build_row(self, chars, variant: int = 0, gap: float = 0.1):
        strokes, x = [], 0.0
        for offset, char in enumerate(chars):
            glyph = self.build_glyph(char, variant + offset)
            left, _, right, _ = ink_box(glyph)
            strokes += move_strokes(glyph, x - left, 0)
            x += right - left + gap * self.cap_height
        return strokes

    def build_vulgar_fraction(self, parts, variant: int = 0):
        slash = parts.index("⁄") if "⁄" in parts else 1
        numerator = scale_strokes(self.build_row(parts[:slash], variant, 0.06), 0.55)
        denominator = scale_strokes(self.build_row(parts[slash + 1:], variant + 3, 0.06), 0.55)
        numerator_left, _, numerator_right, _ = ink_box(numerator)
        numerator = move_strokes(numerator, -numerator_left, -0.5 * self.cap_height)
        numerator_width = (numerator_right - numerator_left) / self.cap_height
        slash_stroke = self.draw_line((numerator_width + 0.3, -1.0), (numerator_width - 0.02, 0.05), variant)
        denominator = move_strokes(denominator, (numerator_width + 0.16) * self.cap_height - ink_box(denominator)[0], 0)
        return numerator + [slash_stroke] + denominator

    def build_double_struck(self, char: str, variant: int = 0):
        strokes = self.build_glyph(char, variant)
        left, top, right, bottom = self.measure_box_in_cap_heights(strokes)
        width, height = right - left, bottom - top
        if char in "CGOQ":
            extra = self.draw_line((left + 0.12 * width, top + 0.25 * height), (left + 0.12 * width, bottom - 0.25 * height), variant)
        elif char == "Z":
            extra = self.draw_line((right - 0.2 * width, top + 0.02), (left + 0.05 * width, bottom - 0.02), variant)
        else:
            extra = self.draw_line((left + 0.16 * width, top + 0.02 * height), (left + 0.16 * width, bottom - 0.02 * height), variant)
        return strokes + [extra]

    def build_spacing_accent(self, mark: str):
        """An accent on its own (´ ¨ ¯ ¸ ...), placed as it would sit over a lowercase letter."""
        letter_box = [np.array([[0.0, -self.x_height * self.cap_height], [0.22 * self.cap_height, 0.0]])]
        return self.accents.add_accents(letter_box, [mark], "x")[1:]

    def add_accents(self, base_strokes, marks: list[str], base_char: str = ""):
        return self.accents.add_accents(base_strokes, marks, base_char)

    def split_off_marks(self, strokes):
        return self.accents.split_off_marks(strokes)

    # ---- finishing --------------------------------------------------------------------------------
    def finish_glyph(self, strokes):
        """Slight smooth noise on a built glyph: a low-frequency wobble along each stroke, plus a
        small turn and size change; the points spaced like the writer's own. Dots stay dots."""
        sloppiness = 1.0 - self.neatness
        amplitude = WOBBLE_AMPLITUDE * self.cap_height * (0.5 + sloppiness)
        spacing = self.bank.measure_point_spacing(self.writer)
        finished = []
        for stroke in strokes:
            stroke = np.asarray(stroke, float)
            if is_dot(stroke, self.cap_height):
                finished.append(stroke.copy())
                continue
            # wobble on a fine copy, then space the points like the writer's own samples
            stroke = subdivide_stroke(stroke, self.cap_height / 45.0)
            arc = arc_lengths(stroke) / self.cap_height
            displacement = np.zeros_like(stroke)
            for axis in (0, 1):
                for frequency in (0.55, 1.3):
                    displacement[:, axis] += amplitude * self.rng.normal(0, 0.7) * np.sin(
                        2 * np.pi * frequency * arc + self.rng.uniform(0, 2 * np.pi))
            finished.append(respace_unevenly(stroke + displacement, spacing, self.rng))
        left, top, right, bottom = ink_box(finished)
        center = ((left + right) / 2, (top + bottom) / 2)
        finished = rotate_strokes(finished, self.rng.normal(0, 1.2) * (0.5 + sloppiness) * np.pi / 180, center)
        return scale_strokes(finished, 1.0 + self.rng.normal(0, 0.02) * (0.5 + sloppiness), about=(center[0], 0.0))


class AccentPlacer:
    """Accents for one writer's glyphs: cut from their own accented samples, or drawn, and placed."""

    def __init__(self, builder: SymbolBuilder):
        self.builder = builder
        self.cap_height = builder.cap_height

    def split_off_marks(self, strokes):
        """(body, marks): the strokes above the letter (an accent, the dot of an i) and the rest.
        The marks are the top cluster with the widest clear gap below it."""
        if len(strokes) < 2:
            return strokes, []
        tops = [stroke[:, 1].min() for stroke in strokes]
        bottoms = [stroke[:, 1].max() for stroke in strokes]
        heights = [np.ptp(stroke[:, 1]) for stroke in strokes]          # accents are flat; a tilde can be wide
        top_first = np.argsort(bottoms)
        best_count, best_gap = 0, 0.03 * self.cap_height
        for count in range(1, len(strokes)):
            upper, rest = top_first[:count], top_first[count:]
            if max(heights[i] for i in upper) > 0.4 * self.cap_height:
                break
            gap = min(tops[i] for i in rest) - max(bottoms[i] for i in upper)
            if gap > best_gap:
                best_count, best_gap = count, gap
        marks = set(top_first[:best_count].tolist())
        return ([stroke for i, stroke in enumerate(strokes) if i not in marks],
                [stroke for i, stroke in enumerate(strokes) if i in marks])

    def cut_own_accent(self, accent: Accent, variant: int = 0):
        """An accent cut from the writer's own accented sample: (strokes, gap below, dx over
        width). Falls back to the other case's, then to a template."""
        cut = self._cut_accent_of_case(accent, variant)
        if cut is not None:
            return cut
        other_case = Accent(accent.kind, not accent.is_upper)
        cut = self._cut_accent_of_case(other_case, variant)
        if cut is None:
            strokes, gap, dx = self.draw_template_accent(other_case)
        else:
            strokes, gap, dx = cut
        factor = 1.0 / max(self.builder.lowercase_scale, 0.5) if accent.is_upper else max(self.builder.lowercase_scale, 0.5)
        return scale_strokes(strokes, factor), gap * factor, dx

    def _cut_accent_of_case(self, accent: Accent, variant: int):
        """The accent of one case, cut from the writer's samples; None if no sample gives one."""
        sources = OWN_ACCENT_SOURCES[accent.kind][1 if accent.is_upper else 0]
        available = [char for char in sources if self.builder.has_sample(char)]
        if not available:
            raise UnbuildableCharacterError(f"style {self.builder.writer!r} has no {accent.kind} sample")
        # this position's pick first, then every other sample of the writer's, then the same again one variant on
        position = self.builder.request.position + self.builder.request.seed
        tries = [(available[(position + variant + offset) % len(available)], variant + repeat)
                 for repeat in range(2) for offset in range(len(available))]
        for char, sample_variant in tries:
            body, marks = self.split_off_marks(self.builder.get_own_strokes(char, sample_variant, is_augmented=False))
            if marks and body:
                body_left, body_top, body_right, _ = ink_box(body)
                mark_left, _, mark_right, mark_bottom = ink_box(marks)
                dx = ((mark_left + mark_right) / 2 - (body_left + body_right) / 2) / max(body_right - body_left, 1e-6)
                return marks, body_top - mark_bottom, dx
        return None

    def draw_template_accent(self, accent: Accent):
        """An accent drawn from a template, for a writer whose own accents can't be cut out."""
        size = 1.0 if accent.is_upper else max(self.builder.lowercase_scale, 0.7)
        if accent.kind == "acute":
            strokes = [self.builder.draw_curve([(0.04 * size, 0.0), (0.13 * size, -0.17 * size)])]
        elif accent.kind == "tilde":
            strokes = [self.builder.draw_curve([(0, 0), (0.05 * size, -0.06 * size), (0.12 * size, -0.02 * size),
                                                (0.19 * size, -0.01 * size), (0.25 * size, -0.08 * size)])]
        else:   # diaeresis
            strokes = self.builder.draw_dot((0.0, 0.0)) + self.builder.draw_dot((0.16 * size, 0.0), 1)
        return strokes, ACCENT_GAP * self.cap_height, 0.0

    def draw_accent(self, accent: Accent, base_width: float, variant: int = 0):
        """(strokes with bottom-centre at (0, 0), gap) for an accent above a letter `base_width` wide."""
        cap_height = self.cap_height
        gap = ACCENT_GAP * cap_height
        kind = accent.kind
        if kind in OWN_ACCENT_SOURCES or kind in ("grave", "double_acute"):
            source = Accent("acute" if kind in ("grave", "double_acute") else kind, accent.is_upper)
            strokes, gap, _ = self.cut_own_accent(source, variant)
            if kind == "grave":
                strokes = mirror_strokes(strokes)
            if kind == "double_acute":
                width = ink_box(strokes)[2] - ink_box(strokes)[0]
                strokes = move_strokes(strokes, -0.45 * width, 0) + move_strokes(self.cut_own_accent(source, variant + 1)[0], 0.45 * width, 0)
            gap = max(gap, 0.04 * cap_height)
        else:
            strokes = self._draw_drawn_accent(accent, base_width, variant)
        left, _, right, bottom = ink_box(strokes)
        return move_strokes(strokes, -(left + right) / 2, -bottom), gap

    def _draw_drawn_accent(self, accent: Accent, base_width: float, variant: int):
        builder, kind = self.builder, accent.kind
        size = 1.0 if accent.is_upper else max(builder.lowercase_scale, 0.7)
        if kind == "circumflex":
            return [builder.draw_polyline([(0, 0), (0.11 * size, -0.14 * size), (0.22 * size, 0)], variant)]
        if kind == "caron":
            return [builder.draw_polyline([(0, -0.14 * size), (0.11 * size, 0), (0.22 * size, -0.14 * size)], variant)]
        if kind in ("macron", "overline", "underline"):
            width = max(base_width / self.cap_height * (1.05 if kind != "macron" else 0.8), 0.22)
            return [builder.draw_line((0, 0), (width, 0), variant)]
        if kind == "breve":
            return [builder.draw_curve([(0, -0.12 * size), (0.04 * size, -0.03 * size), (0.11 * size, 0),
                                        (0.18 * size, -0.03 * size), (0.22 * size, -0.12 * size)])]
        if kind == "inverted_breve":
            return [builder.draw_curve([(0, 0), (0.04 * size, -0.09 * size), (0.11 * size, -0.12 * size),
                                        (0.18 * size, -0.09 * size), (0.22 * size, 0)])]
        if kind == "dot":
            return builder.draw_dot((0, 0), variant)
        if kind == "ring":
            return builder.draw_sized("o", Placement(height=0.17 * size, center_x=0, center_y=0), variant)
        if kind == "cedilla":
            return [builder.draw_curve([(0, 0), (0.0, 0.07), (0.07, 0.1), (0.09, 0.15), (0.04, 0.2), (-0.05, 0.19)])]
        if kind == "ogonek":
            return [builder.draw_curve([(0.03, 0), (-0.05, 0.08), (-0.03, 0.17), (0.06, 0.2)])]
        if kind in ("vector", "vector_left", "vector_both"):
            width = max(base_width / self.cap_height, 0.32)
            strokes = builder.draw_arrow((0, 0), (width, 0), ArrowStyle(has_both_heads=kind == "vector_both", variant=variant))
            strokes = [scale_strokes([stroke], 1.0, 0.75, about=(0, 0))[0] for stroke in strokes]
            return mirror_strokes(strokes) if kind == "vector_left" else strokes
        raise UnbuildableCharacterError(f"no recipe for mark {kind!r}")

    def add_accents(self, base_strokes, marks: list[str], base_char: str = ""):
        """Place combining marks on a base glyph, in order (stacked above, below or over)."""
        strokes = list(base_strokes)
        left, top, right, bottom = ink_box(strokes)
        is_upper = (bottom - top) > 0.8 * self.cap_height or base_char.isupper() or base_char.isdigit()
        stack_top, stack_bottom = top, bottom
        for variant, mark in enumerate(marks):
            if mark in MARKS_ABOVE:
                accent, gap = self.draw_accent(Accent(MARKS_ABOVE[mark], is_upper), right - left, variant)
                center_x = (left + right) / 2 - self.builder.slant * (stack_top - (top + bottom) / 2) * 0.3
                accent = move_strokes(accent, center_x, stack_top - gap)
                stack_top = ink_box(accent)[1]
            elif mark in MARKS_BELOW:
                accent = self._place_below(Accent(MARKS_BELOW[mark], is_upper), (left, right, stack_bottom), variant)
                stack_bottom = ink_box(accent)[3]
            elif mark in MARKS_OVERLAID:
                accent = self._draw_overlay(MARKS_OVERLAID[mark], (left, top, right, bottom), variant)
            else:
                raise UnbuildableCharacterError(f"no recipe for combining mark U+{ord(mark):04X}")
            strokes += accent
        return strokes

    def _place_below(self, accent: Accent, span: tuple[float, float, float], variant: int):
        left, right, stack_bottom = span
        strokes, _ = self.draw_accent(accent, right - left, variant)
        if accent.kind == "cedilla":
            strokes = move_strokes(strokes, (left + right) / 2, stack_bottom)
            return move_strokes(strokes, -(ink_box(strokes)[0] - ((left + right) / 2)), 0)
        if accent.kind == "ogonek":
            return move_strokes(strokes, right - 0.15 * (right - left) - ink_box(strokes)[2], stack_bottom - ink_box(strokes)[1])
        height = ink_box(strokes)[3] - ink_box(strokes)[1]
        return move_strokes(strokes, (left + right) / 2, stack_bottom + 0.08 * self.cap_height + height)

    def _draw_overlay(self, kind: str, box, variant: int):
        left, top, right, bottom = (edge / self.cap_height for edge in box)
        if kind.endswith("slash"):
            extension = 0.12 if kind == "long_slash" else 0.0
            start, end = (left - 0.05, bottom + extension), (right + 0.05, top - extension)
            if bottom - top < 0.5:   # a short operator (=, ~): a slash of operator height
                middle = (top + bottom) / 2
                start = ((left + right) / 2 - 0.15, middle + 0.32)
                end = ((left + right) / 2 + 0.15, middle - 0.32)
            return [self.builder.draw_line(start, end, variant)]
        middle = (top + bottom) / 2
        bar_left, bar_right = (left - 0.06, right + 0.06) if kind == "long_bar" else (left + 0.1, right - 0.1)
        return [self.builder.draw_line((bar_left, middle), (bar_right, middle), variant)]


# ---- the recipes: hand-written constructions from the writer's strokes ------------------------------
RECIPES: dict = {}


def recipe(chars: str):
    """Register a recipe for each of `chars`: recipe(builder, char, variant) -> strokes."""
    def register(function):
        for char in chars:
            RECIPES[char] = function
        return function
    return register


def _spacing_mark_for(char: str) -> str:
    kind = SPACING_ACCENTS[char]
    combining = {name: mark for mark, name in {**MARKS_ABOVE, **MARKS_BELOW}.items()
                 if mark not in MARKS_BELOW or name in ("cedilla", "ogonek")}
    return {"cedilla": "̧", "ogonek": "̨"}.get(kind) or combining[kind]


@recipe("".join(SPACING_ACCENTS))
def draw_spacing_accent(builder, char, variant):
    return builder.build_spacing_accent(_spacing_mark_for(char))


@recipe("".join(DASH_WIDTHS))
def draw_dash(builder, char, variant):
    return [builder.draw_line((0, AXIS_Y), (DASH_WIDTHS[char], AXIS_Y), variant)]


@recipe("+")
def draw_plus(builder, char, variant):
    half = OPERATOR_WIDTH / 2
    return [builder.draw_line((0, AXIS_Y), (OPERATOR_WIDTH, AXIS_Y), variant),
            builder.draw_line((half, AXIS_Y - half), (half, AXIS_Y + half), variant + 1)]


def _draw_bars(builder, heights, variants):
    return [builder.draw_line((0, height), (OPERATOR_WIDTH, height), variant) for height, variant in zip(heights, variants)]


@recipe("=")
def draw_equals(builder, char, variant):
    return _draw_bars(builder, (AXIS_Y - EQUALS_GAP / 2, AXIS_Y + EQUALS_GAP / 2), (variant, variant + 1))


@recipe("≡")
def draw_identical(builder, char, variant):
    return _draw_bars(builder, (AXIS_Y - 0.22, AXIS_Y, AXIS_Y + 0.22), (variant, variant + 1, variant))


@recipe("±")
def draw_plus_minus(builder, char, variant):
    half = OPERATOR_WIDTH / 2
    return [builder.draw_line((0, -0.62), (OPERATOR_WIDTH, -0.62), variant),
            builder.draw_line((half, -0.92), (half, -0.32), variant + 1),
            builder.draw_line((0, -0.1), (OPERATOR_WIDTH, -0.1), variant)]


@recipe("∓")
def draw_minus_plus(builder, char, variant):
    half = OPERATOR_WIDTH / 2
    return [builder.draw_line((0, -0.86), (OPERATOR_WIDTH, -0.86), variant),
            builder.draw_line((0, -0.38), (OPERATOR_WIDTH, -0.38), variant + 1),
            builder.draw_line((half, -0.66), (half, -0.1), variant)]


@recipe("×✕⨯")
def draw_times(builder, char, variant):
    return builder.draw_sized("x", Placement(height=0.44, center_y=AXIS_Y), variant)


@recipe("÷")
def draw_divide(builder, char, variant):
    half = OPERATOR_WIDTH / 2
    return ([builder.draw_line((0, AXIS_Y), (OPERATOR_WIDTH, AXIS_Y), variant)]
            + builder.draw_dot((half, AXIS_Y - 0.22), variant) + builder.draw_dot((half, AXIS_Y + 0.22), variant + 1))


@recipe("·⋅∙")
def draw_middle_dot(builder, char, variant):
    return builder.draw_dot((0.0, AXIS_Y), variant)


@recipe("•")
def draw_bullet(builder, char, variant):
    return [builder.draw_curve([(0.04, -0.47), (0.07, -0.44), (0.04, -0.4), (0.01, -0.44), (0.04, -0.46),
                                (0.05, -0.44), (0.04, -0.43)])]


def _draw_inequality(builder, char, variant, angle_char):
    angle = builder.draw_sized(angle_char, Placement(height=0.56, center_y=-0.62), variant)
    left, _, right, _ = builder.measure_box_in_cap_heights(angle)
    if char in "≦≧":
        lines = [builder.draw_line((left, -0.22), (right, -0.22), variant),
                 builder.draw_line((left, -0.06), (right, -0.06), variant + 1)]
    else:
        lines = [builder.draw_line((left, -0.1), (right, -0.1), variant)]
    return angle + lines


@recipe("≤≦⩽")
def draw_less_equal(builder, char, variant):
    return _draw_inequality(builder, char, variant, "<")


@recipe("≥≧⩾")
def draw_greater_equal(builder, char, variant):
    return _draw_inequality(builder, char, variant, ">")


@recipe("≪≫")
def draw_much_less_or_greater(builder, char, variant):
    angle_char = "<" if char == "≪" else ">"
    first = builder.draw_sized(angle_char, Placement(height=0.5, center_y=AXIS_Y), variant)
    width = (ink_box(first)[2] - ink_box(first)[0])
    return first + move_strokes(builder.draw_sized(angle_char, Placement(height=0.5, center_y=AXIS_Y), variant + 1), 0.55 * width, 0)


@recipe("~∼")
def draw_tilde_operator(builder, char, variant):
    return builder.draw_tilde(AXIS_Y, OPERATOR_WIDTH, variant)


@recipe("≈")
def draw_approximately(builder, char, variant):
    return builder.draw_tilde(AXIS_Y - 0.12, OPERATOR_WIDTH, variant) + builder.draw_tilde(AXIS_Y + 0.12, OPERATOR_WIDTH, variant + 1)


@recipe("≃")
def draw_asymptotically_equal(builder, char, variant):
    return builder.draw_tilde(AXIS_Y - 0.1, OPERATOR_WIDTH, variant) + [
        builder.draw_line((0, AXIS_Y + 0.13), (OPERATOR_WIDTH, AXIS_Y + 0.13), variant)]


@recipe("≅")
def draw_congruent(builder, char, variant):
    return builder.draw_tilde(AXIS_Y - 0.22, OPERATOR_WIDTH, variant) + _draw_bars(
        builder, (AXIS_Y, AXIS_Y + 0.2), (variant, variant + 1))


ARROWS = {  # char -> (start, end, has both heads, is double)
    "→": ((0, AXIS_Y), (0.85, AXIS_Y), False, False), "⟶": ((0, AXIS_Y), (0.85, AXIS_Y), False, False),
    "←": ((0.85, AXIS_Y), (0, AXIS_Y), False, False), "⟵": ((0.85, AXIS_Y), (0, AXIS_Y), False, False),
    "↔": ((0, AXIS_Y), (0.95, AXIS_Y), True, False), "⟷": ((0, AXIS_Y), (0.95, AXIS_Y), True, False),
    "↑": ((0.2, 0.05), (0.2, -1.0), False, False), "↓": ((0.2, -1.0), (0.2, 0.05), False, False),
    "⇒": ((0, AXIS_Y), (0.9, AXIS_Y), False, True), "⟹": ((0, AXIS_Y), (0.9, AXIS_Y), False, True),
    "⇐": ((0.9, AXIS_Y), (0, AXIS_Y), False, True), "⟸": ((0.9, AXIS_Y), (0, AXIS_Y), False, True),
    "⇔": ((0, AXIS_Y), (1.0, AXIS_Y), True, True), "⟺": ((0, AXIS_Y), (1.0, AXIS_Y), True, True),
}


@recipe("".join(ARROWS))
def draw_arrow_symbol(builder, char, variant):
    start, end, has_both_heads, is_double = ARROWS[char]
    return builder.draw_arrow(start, end, ArrowStyle(has_both_heads, is_double, variant))


@recipe("↦")
def draw_maps_to(builder, char, variant):
    return [builder.draw_line((0, AXIS_Y - 0.18), (0, AXIS_Y + 0.18), variant)] + builder.draw_arrow(
        (0, AXIS_Y), (0.85, AXIS_Y), ArrowStyle(variant=variant + 1))


@recipe("/∕⁄")
def draw_slash(builder, char, variant):
    top, bottom = builder.measure_paren_extent()
    return [builder.draw_line((0.5, top), (0.0, bottom - 0.06), variant)]


@recipe("\\∖")
def draw_backslash(builder, char, variant):
    top, bottom = builder.measure_paren_extent()
    return [builder.draw_line((0.0, top), (0.5, bottom - 0.06), variant)]


@recipe("|∣")
def draw_bar(builder, char, variant):
    top, bottom = builder.measure_paren_extent()
    return [builder.draw_line((0, top), (0, bottom), variant)]


@recipe("‖∥")
def draw_double_bar(builder, char, variant):
    top, bottom = builder.measure_paren_extent()
    return [builder.draw_line((0, top), (0, bottom), variant), builder.draw_line((0.17, top), (0.17, bottom), variant + 1)]


@recipe("¦")
def draw_broken_bar(builder, char, variant):
    top, bottom = builder.measure_paren_extent()
    middle = (top + bottom) / 2
    return [builder.draw_line((0, top), (0, middle - 0.08), variant), builder.draw_line((0, middle + 0.08), (0, bottom), variant + 1)]


@recipe("_")
def draw_underscore(builder, char, variant):
    return [builder.draw_line((0, 0.1), (0.6, 0.1), variant)]


@recipe("^")
def draw_caret(builder, char, variant):
    strokes = builder.get_own_strokes("<", variant)
    return fit_strokes_to_box(rotate_strokes(strokes, math.pi / 2, (0, 0)),
                              {"top": -1.02 * builder.cap_height, "bottom": -0.72 * builder.cap_height})


@recipe("*∗")
def draw_asterisk(builder, char, variant):
    center_x, center_y, radius = 0.2, -0.75, 0.19
    return [builder.draw_line((center_x, center_y - radius), (center_x, center_y + radius), variant),
            builder.draw_line((center_x - radius * 0.87, center_y - radius * 0.5), (center_x + radius * 0.87, center_y + radius * 0.5), variant + 1),
            builder.draw_line((center_x + radius * 0.87, center_y - radius * 0.5), (center_x - radius * 0.87, center_y + radius * 0.5), variant)]


@recipe("#")
def draw_hash(builder, char, variant):
    return [builder.draw_line((0.32, -0.92), (0.18, 0.02), variant), builder.draw_line((0.6, -0.92), (0.46, 0.02), variant + 1),
            builder.draw_line((0.04, -0.62), (0.74, -0.62), variant), builder.draw_line((0.0, -0.3), (0.7, -0.3), variant + 1)]


@recipe("[]⌈⌉⌊⌋")
def draw_bracket(builder, char, variant):
    top, bottom = builder.measure_paren_extent()
    width = 0.22
    corners = {"[": [(width, top), (0, top), (0, bottom), (width, bottom)], "]": [(0, top), (width, top), (width, bottom), (0, bottom)],
               "⌈": [(width, top), (0, top), (0, bottom)], "⌉": [(0, top), (width, top), (width, bottom)],
               "⌊": [(0, top), (0, bottom), (width, bottom)], "⌋": [(width, top), (width, bottom), (0, bottom)]}[char]
    return [builder.draw_polyline(corners, variant)]


@recipe("⟨〈⟩〉")
def draw_angle_bracket(builder, char, variant):
    top, bottom = builder.measure_paren_extent()
    strokes = builder.get_own_strokes("<" if char in "⟨〈" else ">", variant)
    box = {"left": 0, "right": 0.3 * builder.cap_height, "top": top * builder.cap_height, "bottom": bottom * builder.cap_height}
    return fit_strokes_to_box(strokes, box, keeps_aspect=False)


RINGS = {"°": Placement(height=0.27, center_x=0.15, center_y=-0.88), "∘": Placement(height=0.25, center_x=0.15, center_y=AXIS_Y),
         "○": Placement(height=0.75, center_x=0.4, center_y=-0.42), "◯": Placement(height=0.75, center_x=0.4, center_y=-0.42)}


@recipe("".join(RINGS))
def draw_ring(builder, char, variant):
    return builder.draw_sized("o", RINGS[char], variant)


@recipe("⊕⊖⊗⊙")
def draw_circled_operator(builder, char, variant):
    ring = builder.draw_sized("O", Placement(height=0.66, center_x=0.34, center_y=AXIS_Y), variant)
    left, top, right, bottom = builder.measure_box_in_cap_heights(ring)
    center_x, center_y, radius = (left + right) / 2, (top + bottom) / 2, (bottom - top) / 2
    reach = 0.7 * radius
    # All four insides are drawn, in this order, as when the released data was built: each draw
    # takes random numbers, so drawing only the one needed would change the glyph.
    insides = {"⊕": [builder.draw_line((left, center_y), (right, center_y), variant),
                     builder.draw_line((center_x, top), (center_x, bottom), variant + 1)],
               "⊖": [builder.draw_line((left, center_y), (right, center_y), variant)],
               "⊗": [builder.draw_line((center_x - reach, center_y - reach), (center_x + reach, center_y + reach), variant),
                     builder.draw_line((center_x + reach, center_y - reach), (center_x - reach, center_y + reach), variant + 1)],
               "⊙": builder.draw_dot((center_x, center_y), variant)}
    return ring + insides[char]


@recipe("∅⌀")
def draw_empty_set(builder, char, variant):
    zero = builder.build_glyph("0", variant)
    left, top, right, bottom = builder.measure_box_in_cap_heights(zero)
    return zero + [builder.draw_line((left - 0.1, bottom + 0.1), (right + 0.1, top - 0.1), variant)]


@recipe("⊥")
def draw_up_tack(builder, char, variant):
    return [builder.draw_line((0.3, -0.85), (0.3, 0), variant), builder.draw_line((0, 0), (0.6, 0), variant + 1)]


@recipe("⊤")
def draw_down_tack(builder, char, variant):
    return [builder.draw_line((0, -0.85), (0.6, -0.85), variant), builder.draw_line((0.3, -0.85), (0.3, 0), variant + 1)]


POLYGONS = {  # char -> (corners, is closed)
    "∠": ([(0.6, -0.8), (0, 0), (0.75, 0)], False), "∟": ([(0, -0.75), (0, 0), (0.7, 0)], False),
    "△": ([(0.38, -0.8), (0, 0), (0.76, 0)], True), "▵": ([(0.38, -0.8), (0, 0), (0.76, 0)], True),
    "□": ([(0, -0.72), (0, 0), (0.72, 0), (0.72, -0.72)], True), "◻": ([(0, -0.72), (0, 0), (0.72, 0), (0.72, -0.72)], True),
    "◇": ([(0.3, -0.85), (0, -0.42), (0.3, 0), (0.6, -0.42)], True), "⋄": ([(0.3, -0.85), (0, -0.42), (0.3, 0), (0.6, -0.42)], True),
}


@recipe("".join(POLYGONS))
def draw_polygon(builder, char, variant):
    corners, is_closed = POLYGONS[char]
    return [builder.draw_polyline(corners, variant, is_closed=is_closed)]


DOT_PATTERNS = {"∴": [(0.22, -0.62), (0.0, -0.1), (0.44, -0.1)], "∵": [(0.0, -0.62), (0.44, -0.62), (0.22, -0.1)],
                "…": [(0.0, -0.02), (0.24, -0.02), (0.48, -0.02)], "⋯": [(0.0, AXIS_Y), (0.24, AXIS_Y), (0.48, AXIS_Y)],
                "⋮": [(0.0, -0.8), (0.0, -0.45), (0.0, -0.1)], "⋱": [(0.0, -0.8), (0.22, -0.45), (0.44, -0.1)]}


@recipe("".join(DOT_PATTERNS))
def draw_dot_pattern(builder, char, variant):
    first, second, third = DOT_PATTERNS[char]
    return builder.draw_dot(first, variant) + builder.draw_dot(second, variant + 1) + builder.draw_dot(third, variant)


@recipe("′″‴")
def draw_primes(builder, char, variant):
    strokes, x = [], 0.0
    for offset in range(" ′″‴".index(char)):
        tick = builder.build_glyph("'", variant + offset)
        left = ink_box(tick)[0]
        strokes += move_strokes(tick, x - left, 0)
        x += (ink_box(tick)[2] - left) + 0.06 * builder.cap_height
    return strokes


@recipe("∞")
def draw_infinity(builder, char, variant):
    strokes = rotate_strokes(builder.get_own_strokes("8", variant), -math.pi / 2, (0, 0))
    box = {"left": 0, "right": 0.85 * builder.cap_height, "top": (AXIS_Y - 0.21) * builder.cap_height,
           "bottom": (AXIS_Y + 0.21) * builder.cap_height}
    return fit_strokes_to_box(strokes, box, keeps_aspect=False)


@recipe("√")
def draw_root(builder, char, variant):
    return [builder.draw_polyline([(0, -0.42), (0.1, -0.5), (0.3, 0.05), (0.55, -1.05), (1.05, -1.05)], variant)]


@recipe("∛∜")
def draw_indexed_root(builder, char, variant):
    root = draw_root(builder, "√", variant)
    index = builder.build_glyph("3" if char == "∛" else "4", variant)
    return root + fit_strokes_to_box(
        index, {"left": 0.0, "top": -0.85 * builder.cap_height, "bottom": -0.55 * builder.cap_height})


@recipe("∬∭")
def draw_multiple_integral(builder, char, variant):
    one = builder.draw_hershey_design("∫")
    width = ink_box(one)[2] - ink_box(one)[0]
    return [stroke for copy in range(2 if char == "∬" else 3)
            for stroke in move_strokes(builder.draw_hershey_design("∫"), copy * 0.45 * width, 0)]


@recipe("∮")
def draw_contour_integral(builder, char, variant):
    strokes = builder.draw_hershey_design("∫")
    left, top, right, bottom = ink_box(strokes)
    return strokes + builder.draw_sized("o", Placement(height=0.3, center_x=(left + right) / 2 / builder.cap_height,
                                                       center_y=(top + bottom) / 2 / builder.cap_height), variant)


@recipe("∋")
def draw_contains(builder, char, variant):
    return mirror_strokes(builder.draw_hershey_design("∈"))


@recipe("⊆⊇")
def draw_subset_equal(builder, char, variant):
    strokes = builder.draw_hershey_design("⊂" if char == "⊆" else "⊃")
    strokes = fit_strokes_to_box(strokes, {"top": -0.92 * builder.cap_height, "bottom": -0.3 * builder.cap_height})
    left, _, right, _ = builder.measure_box_in_cap_heights(strokes)
    return strokes + [builder.draw_line((left, -0.1), (right, -0.1), variant)]


@recipe("∧⋀∨⋁")
def draw_wedge(builder, char, variant):
    is_small = char in "∧∨"
    vee = builder.draw_sized("v", Placement(height=0.55 if is_small else 0.95, center_y=AXIS_Y if is_small else -0.5), variant)
    return flip_strokes(vee) if char in "∧⋀" else vee


@recipe("⋂⋃")
def draw_big_cap_or_cup(builder, char, variant):
    return fit_strokes_to_box(builder.draw_hershey_design("∩" if char == "⋂" else "∪"), {"top": -1.0 * builder.cap_height, "bottom": 0.0})


@recipe("¬")
def draw_not(builder, char, variant):
    return [builder.draw_polyline([(0, AXIS_Y - 0.1), (0.6, AXIS_Y - 0.1), (0.6, AXIS_Y + 0.16)], variant)]


@recipe("∀")
def draw_for_all(builder, char, variant):
    return flip_strokes(builder.get_own_strokes("A", variant))


@recipe("∃")
def draw_exists(builder, char, variant):
    return mirror_strokes(builder.get_own_strokes("E", variant))


@recipe("Θθ")
def draw_theta(builder, char, variant):
    ring = builder.build_glyph("O" if char == "Θ" else "0", variant)
    left, top, right, bottom = builder.measure_box_in_cap_heights(ring)
    inset = 0.28 if char == "Θ" else 0.08
    middle = (top + bottom) / 2
    return ring + [builder.draw_line((left + inset * (right - left), middle), (right - inset * (right - left), middle), variant)]


@recipe("ℏ")
def draw_h_bar(builder, char, variant):
    letter = builder.build_glyph("h", variant)
    left, top, _, _ = builder.measure_box_in_cap_heights(letter)
    return letter + [builder.draw_line((left - 0.08, top + 0.3), (left + 0.25, top + 0.2), variant)]


@recipe("‰")
def draw_per_mille(builder, char, variant):
    strokes = builder.build_glyph("%", variant)
    right = ink_box(strokes)[2] / builder.cap_height
    return strokes + move_strokes(builder.draw_sized("o", Placement(height=0.28, center_x=0, center_y=-0.14), variant),
                                  (right + 0.08) * builder.cap_height, 0)


@recipe("‘‛")
def draw_left_quote(builder, char, variant):
    strokes = builder.build_glyph("'", variant)
    left, top, right, bottom = ink_box(strokes)
    return rotate_strokes(strokes, math.pi, ((left + right) / 2, (top + bottom) / 2))


@recipe("“")
def draw_left_double_quote(builder, char, variant):
    return builder.build_row(["‘", "‘"], variant, 0.05)


@recipe("”")
def draw_right_double_quote(builder, char, variant):
    return builder.build_glyph('"', variant)


@recipe("„")
def draw_low_double_quote(builder, char, variant):
    return builder.build_row([",", ","], variant, 0.05)


@recipe("‹›")
def draw_single_guillemet(builder, char, variant):
    return builder.draw_sized("<" if char == "‹" else ">", Placement(height=0.32, center_y=-0.36), variant)


@recipe("«»")
def draw_guillemet(builder, char, variant):
    angle_char = "<" if char == "«" else ">"
    first = builder.draw_sized(angle_char, Placement(height=0.34, center_y=-0.36), variant)
    width = ink_box(first)[2] - ink_box(first)[0]
    return first + move_strokes(builder.draw_sized(angle_char, Placement(height=0.34, center_y=-0.36), variant + 1), 0.7 * width, 0)


@recipe("†‡")
def draw_dagger(builder, char, variant):
    strokes = [builder.draw_line((0.25, -1.0), (0.25, 0.15), variant), builder.draw_line((0.0, -0.66), (0.5, -0.66), variant + 1)]
    return strokes + ([builder.draw_line((0.0, -0.2), (0.5, -0.2), variant)] if char == "‡" else [])


@recipe("¢")
def draw_cent(builder, char, variant):
    letter = builder.build_glyph("c", variant)
    left, top, right, bottom = builder.measure_box_in_cap_heights(letter)
    return letter + [builder.draw_line(((left + right) / 2 + 0.02, top - 0.14), ((left + right) / 2 - 0.02, bottom + 0.14), variant)]


@recipe("£")
def draw_pound(builder, char, variant):
    return [builder.draw_curve([(0.58, -0.82), (0.5, -0.97), (0.36, -1.0), (0.24, -0.9), (0.2, -0.65),
                                (0.2, -0.3), (0.12, -0.08), (0.0, 0.0), (0.2, -0.04), (0.42, 0.0), (0.62, -0.02)]),
            builder.draw_line((0.04, -0.48), (0.42, -0.48), variant)]


@recipe("¥")
def draw_yen(builder, char, variant):
    letter = builder.build_glyph("Y", variant)
    left, _, right, _ = builder.measure_box_in_cap_heights(letter)
    center_x = (left + right) / 2
    return letter + [builder.draw_line((center_x - 0.22, -0.4), (center_x + 0.22, -0.4), variant),
                     builder.draw_line((center_x - 0.22, -0.22), (center_x + 0.22, -0.22), variant + 1)]


@recipe("¤")
def draw_currency(builder, char, variant):
    ring = builder.draw_sized("o", Placement(height=0.4, center_x=0.3, center_y=-0.45), variant)
    return ring + [builder.draw_line((0.08, -0.69), (0.14, -0.63), variant), builder.draw_line((0.52, -0.69), (0.46, -0.63), variant),
                   builder.draw_line((0.08, -0.21), (0.14, -0.27), variant), builder.draw_line((0.52, -0.21), (0.46, -0.27), variant)]


@recipe("©®")
def draw_circled_letter(builder, char, variant):
    ring = builder.draw_sized("O", Placement(height=1.0, center_x=0.5, center_y=-0.5), variant)
    inner = builder.draw_sized("c" if char == "©" else "R", Placement(height=0.4 if char == "©" else 0.45, center_x=0.5, center_y=-0.48), variant)
    return ring + inner


@recipe("™")
def draw_trade_mark(builder, char, variant):
    letter_t = scale_strokes(builder.build_glyph("T", variant), 0.45)
    letter_m = scale_strokes(builder.build_glyph("M", variant), 0.45)
    strokes = move_strokes(letter_t, -ink_box(letter_t)[0], -0.55 * builder.cap_height)
    return strokes + move_strokes(letter_m, ink_box(strokes)[2] - ink_box(letter_m)[0] + 0.05 * builder.cap_height, -0.55 * builder.cap_height)


@recipe("¶")
def draw_pilcrow(builder, char, variant):
    return [builder.draw_curve([(0.45, -1.0), (0.2, -1.0), (0.05, -0.9), (0.03, -0.75), (0.12, -0.6), (0.3, -0.55)]),
            builder.draw_line((0.3, -1.0), (0.3, 0.12), variant), builder.draw_line((0.45, -1.0), (0.45, 0.12), variant + 1)]


@recipe("ÆæŒœ")
def draw_ligature(builder, char, variant):
    first_char, second_char = {"Æ": "AE", "æ": "ae", "Œ": "OE", "œ": "oe"}[char]
    first, second = builder.build_glyph(first_char, variant), builder.build_glyph(second_char, variant)
    first_left, _, first_right, _ = ink_box(first)
    overlap = 0.2 if char.isupper() else 0.12
    return first + move_strokes(second, first_right - overlap * (first_right - first_left) - ink_box(second)[0], 0)


@recipe("ÐđĐ")
def draw_barred_d(builder, char, variant):
    letter = builder.build_glyph("D" if char != "đ" else "d", variant)
    left, top, right, bottom = builder.measure_box_in_cap_heights(letter)
    if char == "đ":
        return letter + [builder.draw_line((right - 0.25, top + 0.15), (right + 0.08, top + 0.15), variant)]
    return letter + [builder.draw_line((left - 0.1, (top + bottom) / 2), (left + 0.25, (top + bottom) / 2), variant)]


@recipe("ð")
def draw_eth(builder, char, variant):
    strokes = builder.draw_hershey_design("δ")
    left, top, right, _ = builder.measure_box_in_cap_heights(strokes)
    return strokes + [builder.draw_line((left + 0.15 * (right - left), top + 0.2), (right, top + 0.08), variant)]


@recipe("Øø")
def draw_slashed_o(builder, char, variant):
    ring = builder.build_glyph("O" if char == "Ø" else "o", variant)
    left, top, right, bottom = builder.measure_box_in_cap_heights(ring)
    return ring + [builder.draw_line((left - 0.05, bottom + 0.06), (right + 0.05, top - 0.06), variant)]


@recipe("Þ")
def draw_capital_thorn(builder, char, variant):
    bowl = fit_strokes_to_box(builder.build_glyph("D", variant), {"top": -0.78 * builder.cap_height, "bottom": -0.22 * builder.cap_height})
    bowl = move_strokes(bowl, -ink_box(bowl)[0], 0)
    return [builder.draw_line((0, -1.0), (0, 0), variant)] + bowl


@recipe("þ")
def draw_thorn(builder, char, variant):
    letter = builder.build_glyph("p", variant)
    left, top, _, _ = builder.measure_box_in_cap_heights(letter)
    return [builder.draw_line((left + 0.02, -1.0), (left + 0.02, top + 0.05), variant)] + letter


@recipe("ıȷ")
def draw_dotless(builder, char, variant):
    return builder.build_dotless("i" if char == "ı" else "j")


@recipe("ƒ")
def draw_florin(builder, char, variant):
    return builder.build_glyph("f", variant)


# ---- building -----------------------------------------------------------------------------------
def make_symbol_rng(request: GlyphRequest, label: str) -> np.random.Generator:
    """The random generator a built glyph labelled `label` draws from at the request's position."""
    return make_rng(request.seed, request.writer, "sym", label, request.position)


def build_symbol(bank, request: GlyphRequest, char: str) -> list[np.ndarray]:
    """`char` built from the request's writer's strokes and designs, finished (font units, y down,
    baseline 0). Raises UnbuildableCharacterError (a KeyError) if the writer lacks a part."""
    builder = SymbolBuilder(bank, request, make_symbol_rng(request, char))
    return builder.finish_glyph(builder.build_glyph(char))


# ---- text ---------------------------------------------------------------------------------------
def split_into_clusters(text: str) -> list[str]:
    """Split text into characters, each with the combining marks that follow it (NFC first)."""
    clusters: list[str] = []
    for char in unicodedata.normalize("NFC", text):
        if clusters and unicodedata.combining(char) and clusters[-1] != " ":
            clusters[-1] += char
        else:
            clusters.append(char)
    return clusters


def is_space(char: str) -> bool:
    return char == " " or (len(char) == 1 and unicodedata.category(char) == "Zs")


# Characters worth checking when listing what a writer can write (see GlyphBank.list_writable_chars).
CANDIDATE_RANGES = [(0x21, 0x7E), (0xA1, 0xFF), (0x100, 0x17F), (0x2B0, 0x2FF), (0x391, 0x3C9),
                    (0x3D0, 0x3F6), (0x1D2C, 0x1DBF), (0x2010, 0x205E), (0x2070, 0x209C),
                    (0x2100, 0x214F), (0x2150, 0x218B), (0x2190, 0x21FF), (0x2200, 0x22FF),
                    (0x2308, 0x230B), (0x2460, 0x24FF), (0x25A0, 0x25FF), (0x27E8, 0x27E9),
                    (0x27F5, 0x27FA), (0x2C7C, 0x2C7D)]
EXTRA_CANDIDATES = "€ƒ"


def list_candidate_chars() -> list[str]:
    candidates = [chr(code) for first, last in CANDIDATE_RANGES for code in range(first, last + 1)]
    candidates += list(EXTRA_CANDIDATES)
    return [char for char in candidates if unicodedata.category(char) not in ("Cn", "Cc", "Cf", "Zs", "Mn", "Me")]
