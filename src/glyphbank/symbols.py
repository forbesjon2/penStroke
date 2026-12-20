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

Everything is in font units: y down, baseline 0, the writer's digit height is `cap`.
Recipe coordinates below are in cap heights (x right, y down).
"""
from __future__ import annotations

import itertools
import json
import math
import os
import unicodedata

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERSHEY_JSON = os.path.join(ROOT, "data", "symbols", "hershey.json")

AXIS = 0.43        # math axis (centre of - = +), cap heights above the baseline
OPW = 0.6          # operator width
EQ_GAP = 0.27      # distance between the lines of =
SUP_SCALE = 0.62   # superscript / subscript size
SUP_RAISE = 0.45   # superscript baseline above the baseline
SUB_DROP = 0.22    # subscript baseline below the baseline
MARK_GAP = 0.09    # accent above the letter, when the writer's own samples don't say
NOISE = 0.011      # smooth wobble amplitude, cap heights, at neatness 0.5

_HERSHEY: dict | None = None


def hershey() -> dict:
    global _HERSHEY
    if _HERSHEY is None:
        with open(HERSHEY_JSON) as f:
            _HERSHEY = json.load(f)["glyphs"]
    return _HERSHEY


class CannotBuild(KeyError):
    """The writer lacks what this character is built from, or there is no recipe."""


# ---- geometry on lists of strokes (each an (n, 2) array) ------------------------------------
def bbox(S):
    a = np.concatenate(S)
    return a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()


def moved(S, dx, dy):
    return [s + np.array([dx, dy]) for s in S]


def scaled(S, kx, ky=None, about=(0.0, 0.0)):
    ky = kx if ky is None else ky
    o = np.asarray(about, dtype=float)
    return [(s - o) * np.array([kx, ky]) + o for s in S]


def rotated(S, ang, about):
    c, s_ = math.cos(ang), math.sin(ang)
    R = np.array([[c, -s_], [s_, c]])
    o = np.asarray(about, dtype=float)
    return [(s - o) @ R.T + o for s in S]


def resample(s: np.ndarray, step: float) -> np.ndarray:
    """Points no further apart than `step` (straight segments split, corners kept)."""
    if len(s) < 2:
        return s.copy()
    out = [s[:1]]
    for a, b in itertools.pairwise(s):
        n = max(1, math.ceil(np.linalg.norm(b - a) / step))
        out.append(a + (b - a) * (np.arange(1, n + 1)[:, None] / n))
    return np.concatenate(out)


def is_dot(s: np.ndarray, cap: float) -> bool:
    return len(s) < 3 or np.ptp(s, axis=0).max() < 0.04 * cap


def fit_box(S, x0=None, y0=None, x1=None, y1=None, keep_aspect=True):
    """Scale and move S so its box matches the given edges (missing ones follow the aspect)."""
    bx0, by0, bx1, by1 = bbox(S)
    w, h = max(bx1 - bx0, 1e-6), max(by1 - by0, 1e-6)
    kx = (x1 - x0) / w if x0 is not None and x1 is not None else None
    ky = (y1 - y0) / h if y0 is not None and y1 is not None else None
    if keep_aspect:
        k = ky if ky is not None else kx
        kx = ky = k
    kx = 1.0 if kx is None else kx
    ky = 1.0 if ky is None else ky
    S = [(s - np.array([bx0, by0])) * np.array([kx, ky]) for s in S]
    nx0 = x0 if x0 is not None else (x1 - w * kx if x1 is not None else bx0)
    ny0 = y0 if y0 is not None else (y1 - h * ky if y1 is not None else by0)
    return moved(S, nx0, ny0)


def centre_at(S, cx, cy):
    bx0, by0, bx1, by1 = bbox(S)
    return moved(S, cx - (bx0 + bx1) / 2, cy - (by0 + by1) / 2)


def mirror_x(S):
    """Mirror left-right; straight strokes are turned back to run left to right."""
    bx0, _, bx1, _ = bbox(S)
    out = []
    for s in S:
        m = s.copy()
        m[:, 0] = bx0 + bx1 - m[:, 0]
        d = m[-1] - m[0]
        if abs(d[0]) > 2 * abs(d[1]) and d[0] < 0:
            m = m[::-1]
        out.append(m)
    return out


def flip_y(S):
    """Turn upside down about the box's middle; strokes still start at their top."""
    _, by0, _, by1 = bbox(S)
    out = []
    for s in S:
        m = s.copy()
        m[:, 1] = by0 + by1 - m[:, 1]
        d = m[-1] - m[0]
        if abs(d[1]) > 2 * abs(d[0]) and d[1] < 0:
            m = m[::-1]
        out.append(m)
    return out


# ---- combining marks -------------------------------------------------------------------------
ABOVE = {"̀": "grave", "́": "acute", "̂": "circumflex", "̃": "tilde",
         "̄": "macron", "̅": "overline", "̆": "breve", "̇": "dot",
         "̈": "diaeresis", "̊": "ring", "̋": "double_acute", "̌": "caron",
         "̑": "inverted_breve", "⃗": "vector", "⃖": "vector_left",
         "⃡": "vector_both", "͂": "tilde"}
BELOW = {"̧": "cedilla", "̨": "ogonek", "̣": "dot", "̱": "macron",
         "̲": "underline", "̤": "diaeresis", "̰": "tilde", "̭": "circumflex"}
OVERLAY = {"̸": "long_slash", "̷": "short_slash", "̶": "long_bar", "̵": "short_bar"}
# where the writer's own accents are: mark -> (lowercase samples, uppercase samples)
MARK_SOURCES = {"acute": ("áéíóú", "ÁÉÍÓÚ"), "tilde": ("ñ", "Ñ"), "diaeresis": ("ü", "Ü")}
# spacing accents in Latin-1 / Windows-1252 and modifier letters: drawn on their own, above x-height
SPACING_MARKS = {"`": "grave", "´": "acute", "¨": "diaeresis", "¯": "macron", "¸": "cedilla",
                 "˘": "breve", "˙": "dot", "˚": "ring", "˛": "ogonek", "˜": "tilde", "˝": "double_acute",
                 "ˆ": "circumflex", "ˇ": "caron", "ˉ": "macron", "ˊ": "acute", "ˋ": "grave"}

# Greek and other letters that look like a Latin one: written with the writer's Latin letter.
SAME_AS = {"Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M",
           "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X", "ο": "o", "ℓ": "l",
           "‐": "-", "‑": "-", "­": "-", "‚": ",", "’": "'", "ʼ": "'", "＋": "+", "－": "−"}

DASHES = {"−": OPW, "‒": 0.55, "–": 0.5, "—": 1.0, "―": 1.0, "⁃": 0.3}


class SymbolBuilder:
    """Builds glyphs for one writer at one position (variation comes from pos and seed)."""

    def __init__(self, bank, writer: str, pos: int, seed: int, neatness: float, lower: float, rng):
        self.bank, self.writer, self.pos, self.seed = bank, writer, pos, seed
        self.neatness, self.lower, self.rng = neatness, lower, rng
        m = bank.style_metrics(writer)
        self.cap = m.cap_height
        self.xh = m.x_height * lower / m.cap_height           # x-height, cap heights
        self.slant = bank.writer_slant(writer)
        self._paren = None

    # ---- the writer's own samples -----------------------------------------------------------
    def has(self, ch: str) -> bool:
        return (self.writer, ch) in self.bank.index

    def piece(self, ch: str, k: int = 0, augment: bool = True):
        """The writer's sample of `ch` (one of their repetitions), augmented, about the baseline."""
        idxs = self.bank.index.get((self.writer, ch))
        if not idxs:
            raise CannotBuild(f"style {self.writer!r} has no sample for {ch!r}")
        idxs = sorted(idxs)
        i = idxs[(self.pos + self.seed + k) % len(idxs)]
        n = self.bank.meta[i]["n_points"]
        p = self.bank.pts[i, :n] * (self.lower if ch.islower() else 1.0)
        if augment:
            p = self.bank._augment(p, self.rng, self.neatness)
        sids = self.bank.stroke_ids[i, :n]
        return [p[sids == s] for s in range(int(sids.max()) + 1) if (sids == s).any()]

    def split_marks(self, S):
        """(body, marks): the strokes above the letter (an accent, the dot of an i) and the rest.
        The marks are the top cluster with the widest clear gap below it."""
        if len(S) < 2:
            return S, []
        tops = [s[:, 1].min() for s in S]
        bottoms = [s[:, 1].max() for s in S]
        size = [np.ptp(s[:, 1]) for s in S]          # accents are flat; a tilde can be wide
        order = np.argsort(bottoms)
        best, best_gap = 0, 0.03 * self.cap
        for k in range(1, len(S)):
            top_set, rest = order[:k], order[k:]
            if max(size[i] for i in top_set) > 0.4 * self.cap:
                break
            gap = min(tops[i] for i in rest) - max(bottoms[i] for i in top_set)
            if gap > best_gap:
                best, best_gap = k, gap
        marks = set(order[:best].tolist())
        return [s for i, s in enumerate(S) if i not in marks], [s for i, s in enumerate(S) if i in marks]

    def writer_mark(self, kind: str, upper: bool, k: int = 0, upper_fallback: bool = True):
        """An accent cut from the writer's own accented sample: (strokes, gap below, dx over width)."""
        src = MARK_SOURCES[kind][1 if upper else 0]
        avail = [c for c in src if self.has(c)]
        if not avail:
            raise CannotBuild(f"style {self.writer!r} has no {kind} sample")
        # this position's pick first, then every other sample of the writer's, then the other case
        tries = [(avail[(self.pos + self.seed + k + j) % len(avail)], k + r) for r in range(2) for j in range(len(avail))]
        for ch, kk in tries:
            body, marks = self.split_marks(self.piece(ch, kk, augment=False))
            if marks and body:
                break
        else:
            if not upper_fallback:
                return self.template_mark(kind, upper)
            S, gap, dx = self.writer_mark(kind, not upper, k, upper_fallback=False)
            f = 1.0 / max(self.lower, 0.5) if upper else max(self.lower, 0.5)
            return scaled(S, f), gap * f, dx
        bx0, by0, bx1, _ = bbox(body)
        mx0, _, mx1, my1 = bbox(marks)
        gap = by0 - my1
        dx = ((mx0 + mx1) / 2 - (bx0 + bx1) / 2) / max(bx1 - bx0, 1e-6)
        return marks, gap, dx

    def template_mark(self, kind: str, upper: bool):
        """An accent drawn from a template, for a writer whose own accents can't be cut out."""
        s = 1.0 if upper else max(self.lower, 0.7)
        if kind == "acute":
            S = [self.curve([(0.04 * s, 0.0), (0.13 * s, -0.17 * s)])]
        elif kind == "tilde":
            S = [self.curve([(0, 0), (0.05 * s, -0.06 * s), (0.12 * s, -0.02 * s), (0.19 * s, -0.01 * s), (0.25 * s, -0.08 * s)])]
        else:   # diaeresis
            S = self.dot(0.0, 0.0) + self.dot(0.16 * s, 0.0, 1)
        return S, MARK_GAP * self.cap, 0.0

    # ---- primitives built from the writer's strokes -------------------------------------------
    def P(self, x, y):
        """A point given in cap heights, upright design -> font units in the writer's slant."""
        return np.array([(x - self.slant * y) * self.cap, y * self.cap])

    def dash_profile(self, k: int = 0):
        """The writer's "-" as a path from (0, 0) to (1, 0) (their own wobble, at most 6% off)."""
        S = self.piece("-", k)
        s = max(S, key=lambda a: np.ptp(a[:, 0]))
        if s[-1, 0] < s[0, 0]:
            s = s[::-1]
        # only the main left-to-right sweep: writers start a dash with a lead-in curl and end it
        # with a flick back, which on a long line would show as a retraced hook
        i1 = int(np.argmax(s[:, 0]))
        i0 = int(np.argmin(s[: i1 + 1, 0]))
        s = s[i0: i1 + 1]
        s = s[np.r_[True, np.linalg.norm(np.diff(s, axis=0), axis=1) > 1e-6]]
        if len(s) < 2:
            return np.array([[0.0, 0.0], [1.0, 0.0]])
        v = s[-1] - s[0]
        L = max(np.linalg.norm(v), 1e-6)
        ang = math.atan2(v[1], v[0])
        c, s_ = math.cos(-ang), math.sin(-ang)
        n = ((s - s[0]) @ np.array([[c, -s_], [s_, c]]).T) / L
        n[:, 0] = np.clip(np.maximum.accumulate(n[:, 0]), 0.0, 1.0)
        dev = np.abs(n[:, 1]).max()
        if dev > 0.06:
            n[:, 1] *= 0.06 / dev
        return n

    def line(self, a, b, k: int = 0, raw: bool = False):
        """A straight stroke from a to b (cap heights, or font units if raw) drawn with the writer's dash."""
        pa, pb = (np.asarray(a, float), np.asarray(b, float)) if raw else (self.P(*a), self.P(*b))
        n = self.dash_profile(k)
        v = pb - pa
        L = np.linalg.norm(v)
        u = v / max(L, 1e-6)
        perp = np.array([-u[1], u[0]])
        return pa + L * (n[:, :1] * u + n[:, 1:2] * perp)

    def polyline(self, pts, k: int = 0, close: bool = False):
        """One stroke through the points (cap heights), each leg a writer's dash."""
        pts = list(pts) + ([pts[0]] if close else [])
        legs = [self.line(a, b, k + i) for i, (a, b) in enumerate(itertools.pairwise(pts))]
        return np.concatenate([legs[0]] + [g[1:] for g in legs[1:]])

    def curve(self, pts):
        """A smooth stroke through the points (cap heights): for small marks with no writer source."""
        p = np.array([self.P(*q) for q in pts])
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        u = np.linspace(0, t[-1], max(8, 4 * len(pts)))
        return np.stack([np.interp(u, t, p[:, 0]), np.interp(u, t, p[:, 1])], axis=1)

    def dot(self, x, y, k: int = 0):
        """The writer's "." centred at (x, y) cap heights."""
        S = self.piece(".", k) if self.has(".") else [np.array([[0.0, 0.0], [0.01, 0.0]]) * self.cap]
        c = self.P(x, y)
        return centre_at(S, c[0], c[1])

    def sized(self, ch, height=None, width=None, cx=None, cy=None, k: int = 0):
        """The writer's `ch` (or any buildable glyph) scaled to a height or width and centred."""
        S = self.glyph(ch, k)
        bx0, by0, bx1, by1 = bbox(S)
        sc = (height * self.cap / max(by1 - by0, 1e-6)) if height else (width * self.cap / max(bx1 - bx0, 1e-6))
        S = scaled(S, sc)
        c = self.P(cx if cx is not None else 0.0, cy if cy is not None else -AXIS)
        if cx is None:
            bx0 = bbox(S)[0]
            S = moved(S, -bx0, 0)
            c[0] = (bbox(S)[2]) / 2
        return centre_at(S, c[0], c[1])

    def head(self, tip, direction, size=0.3, k: int = 0, double=False):
        """An arrowhead: the writer's ">" turned to point along `direction`, its tip at `tip` (font units)."""
        S = self.piece(">", k)
        _bx0, by0, bx1, by1 = bbox(S)
        S = scaled(moved(S, -bx1, -(by0 + by1) / 2), size * self.cap / max(by1 - by0, 1e-6))
        if double:
            S = scaled(S, 1.25, 1.35)
        ang = math.atan2(direction[1], direction[0])
        return moved(rotated(S, ang, (0.0, 0.0)), tip[0], tip[1])

    def arrow(self, a, b, both=False, double=False, k: int = 0):
        pa, pb = self.P(*a), self.P(*b)
        v = (pb - pa) / max(np.linalg.norm(pb - pa), 1e-6)
        if double:
            perp = np.array([-v[1], v[0]]) * 0.09 * self.cap
            S = [self.line(pa + perp, pb + perp - v * 0.12 * self.cap * (1 + both), k, raw=True),
                 self.line(pa - perp - (v * 0.12 * self.cap if both else 0), pb - perp - v * 0.12 * self.cap, k + 1, raw=True)]
            if both:
                S = [self.line(pa + perp + v * 0.12 * self.cap, pb + perp - v * 0.12 * self.cap, k, raw=True),
                     self.line(pa - perp + v * 0.12 * self.cap, pb - perp - v * 0.12 * self.cap, k + 1, raw=True)]
        else:
            S = [self.line(pa, pb, k, raw=True)]
        S += self.head(pb, v, 0.38 if double else 0.3, k, double)
        if both:
            S += self.head(pa, -v, 0.38 if double else 0.3, k + 1, double)
        return S

    def hershey(self, ch: str):
        """A Hershey single-stroke design at the writer's size and slant."""
        g = hershey().get(ch)
        if g is None:
            raise CannotBuild(f"no Hershey design for {ch!r}")
        S = [np.asarray(s, float) for s in g["strokes"]]
        ys = np.concatenate(S)[:, 1]
        small = ch.islower() and ys.min() > -0.75                 # x-height glyph: the writer's x-height
        k = (self.xh / 0.6667) if small else 1.0
        return [np.array([self.P(x * k, y * k) for x, y in s]) for s in S]

    def paren(self):
        """Top and bottom of the writer's "(" in cap heights (brackets and bars match it)."""
        if self._paren is None:
            if self.has("("):
                _, y0, _, y1 = bbox(self.piece("(", 0))
                self._paren = (y0 / self.cap, y1 / self.cap)
            else:
                self._paren = (-1.0, 0.18)
        return self._paren

    # ---- marks on a base glyph ---------------------------------------------------------------------
    def mark_shape(self, kind: str, upper: bool, width: float, k: int = 0):
        """(strokes with bottom-centre at (0, 0), gap) for an accent above a letter `width` wide."""
        c = self.cap
        gap = MARK_GAP * c
        if kind in MARK_SOURCES or kind in ("grave", "double_acute"):
            src = "acute" if kind in ("grave", "double_acute") else kind
            S, gap, _ = self.writer_mark(src, upper, k)
            if kind == "grave":
                S = mirror_x(S)
            if kind == "double_acute":
                w = bbox(S)[2] - bbox(S)[0]
                S = moved(S, -0.45 * w, 0) + moved(self.writer_mark(src, upper, k + 1)[0], 0.45 * w, 0)
            gap = max(gap, 0.04 * c)
        else:
            s = 1.0 if upper else max(self.lower, 0.7)
            if kind == "circumflex":
                S = [self.polyline([(0, 0), (0.11 * s, -0.14 * s), (0.22 * s, 0)], k)]
            elif kind == "caron":
                S = [self.polyline([(0, -0.14 * s), (0.11 * s, 0), (0.22 * s, -0.14 * s)], k)]
            elif kind in ("macron", "overline", "underline"):
                w = max(width / c * (1.05 if kind != "macron" else 0.8), 0.22)
                S = [self.line((0, 0), (w, 0), k)]
            elif kind == "breve":
                S = [self.curve([(0, -0.12 * s), (0.04 * s, -0.03 * s), (0.11 * s, 0), (0.18 * s, -0.03 * s), (0.22 * s, -0.12 * s)])]
            elif kind == "inverted_breve":
                S = [self.curve([(0, 0), (0.04 * s, -0.09 * s), (0.11 * s, -0.12 * s), (0.18 * s, -0.09 * s), (0.22 * s, 0)])]
            elif kind == "dot":
                S = self.dot(0, 0, k)
            elif kind == "ring":
                S = self.sized("o", height=0.17 * s, cx=0, cy=0, k=k)
            elif kind == "cedilla":
                S = [self.curve([(0, 0), (0.0, 0.07), (0.07, 0.1), (0.09, 0.15), (0.04, 0.2), (-0.05, 0.19)])]
            elif kind == "ogonek":
                S = [self.curve([(0.03, 0), (-0.05, 0.08), (-0.03, 0.17), (0.06, 0.2)])]
            elif kind in ("vector", "vector_left", "vector_both"):
                w = max(width / c, 0.32)
                S = self.arrow((0, 0), (w, 0), both=kind == "vector_both", k=k)
                S = [scaled([s_], 1.0, 0.75, about=(0, 0))[0] for s_ in S]
                if kind == "vector_left":
                    S = mirror_x(S)
            else:
                raise CannotBuild(f"no recipe for mark {kind!r}")
        bx0, _by0, bx1, by1 = bbox(S)
        return moved(S, -(bx0 + bx1) / 2, -by1), gap

    def add_marks(self, base, marks: list[str], base_ch: str = ""):
        """Place combining marks on a base glyph, in order (stacked above, below or over)."""
        S = list(base)
        bx0, by0, bx1, by1 = bbox(S)
        upper = (by1 - by0) > 0.8 * self.cap or base_ch.isupper() or base_ch.isdigit()
        top, bottom = by0, by1
        for k, m in enumerate(marks):
            if m in ABOVE:
                kind = ABOVE[m]
                M, gap = self.mark_shape(kind, upper, bx1 - bx0, k)
                cx = (bx0 + bx1) / 2 - self.slant * (top - (by0 + by1) / 2) * 0.3
                M = moved(M, cx, top - gap)
                top = bbox(M)[1]
            elif m in BELOW:
                kind = BELOW[m]
                if kind == "cedilla":
                    M, _ = self.mark_shape(kind, upper, bx1 - bx0, k)
                    M = moved(M, (bx0 + bx1) / 2 + 0.0 - bbox(M)[0] * 0, bottom)
                    M = moved(M, -(bbox(M)[0] - ((bx0 + bx1) / 2)), 0)
                elif kind == "ogonek":
                    M, _ = self.mark_shape(kind, upper, bx1 - bx0, k)
                    M = moved(M, bx1 - 0.15 * (bx1 - bx0) - bbox(M)[2], bottom - bbox(M)[1])
                else:
                    M, _ = self.mark_shape(kind, upper, bx1 - bx0, k)
                    h = bbox(M)[3] - bbox(M)[1]
                    M = moved(M, (bx0 + bx1) / 2, bottom + 0.08 * self.cap + h)
                bottom = bbox(M)[3]
            elif m in OVERLAY:
                kind = OVERLAY[m]
                if kind.endswith("slash"):
                    e = 0.12 if kind == "long_slash" else 0.0
                    h = (by1 - by0) / self.cap
                    a = (bx0 / self.cap - 0.05, by1 / self.cap + e)
                    b = (bx1 / self.cap + 0.05, by0 / self.cap - e)
                    if h < 0.5:   # a short operator (=, ~): a slash of operator height
                        mid = (by0 + by1) / 2 / self.cap
                        a = ((bx0 + bx1) / 2 / self.cap - 0.15, mid + 0.32)
                        b = ((bx0 + bx1) / 2 / self.cap + 0.15, mid - 0.32)
                    M = [self.line(a, b, k)]
                    M = [s - np.array([-self.slant * (a[1] * self.cap), 0]) * 0 for s in M]
                else:
                    y = (by0 + by1) / 2 / self.cap
                    w0, w1 = (bx0 / self.cap - 0.06, bx1 / self.cap + 0.06) if kind == "long_bar" else (bx0 / self.cap + 0.1, bx1 / self.cap - 0.1)
                    M = [self.line((w0, y), (w1, y), k)]
            else:
                raise CannotBuild(f"no recipe for combining mark U+{ord(m):04X}")
            S += M
        return S

    # ---- the recipes ------------------------------------------------------------------------------
    def glyph(self, ch: str, k: int = 0):
        """Strokes for one character (or a base plus combining marks)."""
        if len(ch) > 1:
            base, marks = ch[0], list(ch[1:])
            if base in ("i", "j") and any(m in ABOVE for m in marks):
                B = self.dotless(base)
            else:
                B = self.glyph(base, k)
            return self.add_marks(B, marks, base)
        if self.has(ch):
            return self.piece(ch, k)
        if ch in SAME_AS:
            return self.glyph(SAME_AS[ch], k)
        r = self.recipe(ch, k)
        if r is not None:
            return r
        if ch in hershey():
            return self.hershey(ch)
        return self.decomposed(ch, k)

    def dotless(self, ch):
        body, marks = self.split_marks(self.piece(ch))
        return body if marks else self.piece(ch)

    def decomposed(self, ch: str, k: int = 0):
        d = unicodedata.decomposition(ch)
        if not d:
            raise CannotBuild(f"no recipe for {ch!r} (U+{ord(ch):04X})")
        tag = None
        if d.startswith("<"):
            tag, _, d = d.partition(" ")
        parts = [chr(int(h, 16)) for h in d.split()]
        if tag is None:                                            # canonical: base + combining marks
            return self.glyph("".join(parts), k)
        if tag in ("<super>", "<sub>") and len(parts) == 1:
            S = scaled(self.glyph(parts[0], k), SUP_SCALE)
            return moved(S, 0, (-SUP_RAISE if tag == "<super>" else SUB_DROP) * self.cap)
        if tag == "<fraction>":
            return self.fraction(parts, k)
        if tag == "<font>" and len(parts) == 1:
            if "DOUBLE-STRUCK" in unicodedata.name(ch, ""):
                return self.double_struck(parts[0], k)
            return self.glyph(parts[0], k)
        if tag == "<circle>":
            inner = self.row(parts, k)
            ring = self.sized("O", height=1.05, cx=0.0, cy=-0.5, k=k)
            rx0, ry0, rx1, ry1 = bbox(ring)
            inner = fit_box(inner, y0=ry0 + 0.3 * (ry1 - ry0), y1=ry1 - 0.3 * (ry1 - ry0))
            ix0, _iy0, ix1, _iy1 = bbox(inner)
            return ring + moved(inner, (rx0 + rx1) / 2 - (ix0 + ix1) / 2, 0)
        if tag == "<compat>" and len(parts) == 2 and parts[0] == " " and unicodedata.combining(parts[1]):
            return self.spacing_mark(parts[1], k)
        if tag in ("<compat>", "<noBreak>", "<narrow>", "<wide>", "<small>") and " " not in parts:
            return self.row(parts, k) if len(parts) > 1 else self.glyph(parts[0], k)
        raise CannotBuild(f"no recipe for {ch!r} ({tag})")

    def row(self, chars, k: int = 0, gap: float = 0.1):
        out, x = [], 0.0
        for i, c in enumerate(chars):
            S = self.glyph(c, k + i)
            bx0, _, bx1, _ = bbox(S)
            out += moved(S, x - bx0, 0)
            x += bx1 - bx0 + gap * self.cap
        return out

    def fraction(self, parts, k: int = 0):
        slash = parts.index("⁄") if "⁄" in parts else 1
        num = scaled(self.row(parts[:slash], k, 0.06), 0.55)
        den = scaled(self.row(parts[slash + 1:], k + 3, 0.06), 0.55)
        nx0, _, nx1, _ = bbox(num)
        num = moved(num, -nx0, -0.5 * self.cap)
        wn = (nx1 - nx0) / self.cap
        sl = self.line((wn + 0.3, -1.0), (wn - 0.02, 0.05), k)
        dx0 = bbox(den)[0]
        den = moved(den, (wn + 0.16) * self.cap - dx0, 0)
        return num + [sl] + den

    def double_struck(self, ch: str, k: int = 0):
        S = self.glyph(ch, k)
        x0, y0, x1, y1 = (v / self.cap for v in bbox(S))
        w, h = x1 - x0, y1 - y0
        if ch in "CGOQ":
            extra = self.line((x0 + 0.12 * w, y0 + 0.25 * h), (x0 + 0.12 * w, y1 - 0.25 * h), k)
        elif ch == "Z":
            extra = self.line((x1 - 0.2 * w, y0 + 0.02), (x0 + 0.05 * w, y1 - 0.02), k)
        else:
            extra = self.line((x0 + 0.16 * w, y0 + 0.02 * h), (x0 + 0.16 * w, y1 - 0.02 * h), k)
        return S + [extra]

    def spacing_mark(self, m: str, k: int = 0):
        """An accent on its own (´ ¨ ¯ ¸ ...), placed as it would sit over a lowercase letter."""
        box = [np.array([[0.0, -self.xh * self.cap], [0.22 * self.cap, 0.0]])]
        S = self.add_marks(box, [m], "x")
        return S[1:]

    def recipe(self, ch: str, k: int = 0):
        """Hand-written recipes from the writer's strokes; None if `ch` has none."""
        A, W = -AXIS, OPW
        L, D = self.line, self.dot
        if ch in SPACING_MARKS:
            mark = {v: kk for kk, v in {**ABOVE, **BELOW}.items() if kk not in BELOW or v in ("cedilla", "ogonek")}
            m = {"cedilla": "̧", "ogonek": "̨"}.get(SPACING_MARKS[ch]) or mark[SPACING_MARKS[ch]]
            return self.spacing_mark(m, k)
        if ch in DASHES:
            w = DASHES[ch]
            return [L((0, A), (w, A), k)]
        if ch == "+":
            return [L((0, A), (W, A), k), L((W / 2, A - W / 2), (W / 2, A + W / 2), k + 1)]
        if ch == "=":
            return [L((0, A - EQ_GAP / 2), (W, A - EQ_GAP / 2), k), L((0, A + EQ_GAP / 2), (W, A + EQ_GAP / 2), k + 1)]
        if ch == "≡":
            return [L((0, A - 0.22), (W, A - 0.22), k), L((0, A), (W, A), k + 1), L((0, A + 0.22), (W, A + 0.22), k)]
        if ch == "±":
            return [L((0, -0.62), (W, -0.62), k), L((W / 2, -0.92), (W / 2, -0.32), k + 1), L((0, -0.1), (W, -0.1), k)]
        if ch == "∓":
            return [L((0, -0.86), (W, -0.86), k), L((0, -0.38), (W, -0.38), k + 1), L((W / 2, -0.66), (W / 2, -0.1), k)]
        if ch in "×✕⨯":
            return self.sized("x", height=0.44, cx=None, cy=A, k=k)
        if ch == "÷":
            return [L((0, A), (W, A), k)] + D(W / 2, A - 0.22, k) + D(W / 2, A + 0.22, k + 1)
        if ch in "·⋅∙":
            return D(0.0, A, k)
        if ch == "•":
            return [self.curve([(0.04, -0.47), (0.07, -0.44), (0.04, -0.4), (0.01, -0.44), (0.04, -0.46), (0.05, -0.44), (0.04, -0.43)])]
        if ch in "≤≦⩽":
            S = self.sized("<", height=0.56, cy=-0.62, k=k)
            x0, _, x1, _ = (v / self.cap for v in bbox(S))
            lines = [L((x0, -0.1), (x1, -0.1), k)] if ch != "≦" else [L((x0, -0.22), (x1, -0.22), k), L((x0, -0.06), (x1, -0.06), k + 1)]
            return S + lines
        if ch in "≥≧⩾":
            S = self.sized(">", height=0.56, cy=-0.62, k=k)
            x0, _, x1, _ = (v / self.cap for v in bbox(S))
            lines = [L((x0, -0.1), (x1, -0.1), k)] if ch != "≧" else [L((x0, -0.22), (x1, -0.22), k), L((x0, -0.06), (x1, -0.06), k + 1)]
            return S + lines
        if ch in "≪≫":
            one = self.sized("<" if ch == "≪" else ">", height=0.5, cy=A, k=k)
            w = (bbox(one)[2] - bbox(one)[0])
            return one + moved(self.sized("<" if ch == "≪" else ">", height=0.5, cy=A, k=k + 1), 0.55 * w, 0)
        if ch in "~∼":
            return self.tilde(A, W, k)
        if ch == "≈":
            return self.tilde(A - 0.12, W, k) + self.tilde(A + 0.12, W, k + 1)
        if ch == "≃":
            return self.tilde(A - 0.1, W, k) + [L((0, A + 0.13), (W, A + 0.13), k)]
        if ch == "≅":
            return self.tilde(A - 0.22, W, k) + [L((0, A), (W, A), k), L((0, A + 0.2), (W, A + 0.2), k + 1)]
        if ch in "→⟶":
            return self.arrow((0, A), (0.85, A), k=k)
        if ch in "←⟵":
            return self.arrow((0.85, A), (0, A), k=k)
        if ch in "↔⟷":
            return self.arrow((0, A), (0.95, A), both=True, k=k)
        if ch == "↑":
            return self.arrow((0.2, 0.05), (0.2, -1.0), k=k)
        if ch == "↓":
            return self.arrow((0.2, -1.0), (0.2, 0.05), k=k)
        if ch in "⇒⟹":
            return self.arrow((0, A), (0.9, A), double=True, k=k)
        if ch in "⇐⟸":
            return self.arrow((0.9, A), (0, A), double=True, k=k)
        if ch in "⇔⟺":
            return self.arrow((0, A), (1.0, A), both=True, double=True, k=k)
        if ch == "↦":
            return [L((0, A - 0.18), (0, A + 0.18), k)] + self.arrow((0, A), (0.85, A), k=k + 1)
        if ch in "/∕⁄":
            t, b = self.paren()
            return [L((0.5, t), (0.0, b - 0.06), k)]
        if ch in "\\∖":
            t, b = self.paren()
            return [L((0.0, t), (0.5, b - 0.06), k)]
        if ch in "|∣":
            t, b = self.paren()
            return [L((0, t), (0, b), k)]
        if ch in "‖∥":
            t, b = self.paren()
            return [L((0, t), (0, b), k), L((0.17, t), (0.17, b), k + 1)]
        if ch == "¦":
            t, b = self.paren()
            m = (t + b) / 2
            return [L((0, t), (0, m - 0.08), k), L((0, m + 0.08), (0, b), k + 1)]
        if ch == "_":
            return [L((0, 0.1), (0.6, 0.1), k)]
        if ch == "^":
            S = self.piece("<", k)
            return fit_box(rotated(S, math.pi / 2, (0, 0)), y0=-1.02 * self.cap, y1=-0.72 * self.cap)
        if ch in "*∗":
            cx, cy, r = 0.2, -0.75, 0.19
            return [L((cx, cy - r), (cx, cy + r), k),
                    L((cx - r * 0.87, cy - r * 0.5), (cx + r * 0.87, cy + r * 0.5), k + 1),
                    L((cx + r * 0.87, cy - r * 0.5), (cx - r * 0.87, cy + r * 0.5), k)]
        if ch == "#":
            return [L((0.32, -0.92), (0.18, 0.02), k), L((0.6, -0.92), (0.46, 0.02), k + 1),
                    L((0.04, -0.62), (0.74, -0.62), k), L((0.0, -0.3), (0.7, -0.3), k + 1)]
        if ch in "[]⌈⌉⌊⌋":
            t, b = self.paren()
            w = 0.22
            pts = {"[": [(w, t), (0, t), (0, b), (w, b)], "]": [(0, t), (w, t), (w, b), (0, b)],
                   "⌈": [(w, t), (0, t), (0, b)], "⌉": [(0, t), (w, t), (w, b)],
                   "⌊": [(0, t), (0, b), (w, b)], "⌋": [(w, t), (w, b), (0, b)]}[ch]
            return [self.polyline(pts, k)]
        if ch in "⟨〈⟩〉":
            t, b = self.paren()
            S = self.piece("<" if ch in "⟨〈" else ">", k)
            return fit_box(S, x0=0, x1=0.3 * self.cap, y0=t * self.cap, y1=b * self.cap, keep_aspect=False)
        if ch == "°":
            return self.sized("o", height=0.27, cx=0.15, cy=-0.88, k=k)
        if ch == "∘":
            return self.sized("o", height=0.25, cx=0.15, cy=A, k=k)
        if ch in "○◯":
            return self.sized("o", height=0.75, cx=0.4, cy=-0.42, k=k)
        if ch in "⊕⊖⊗⊙":
            O = self.sized("O", height=0.66, cx=0.34, cy=A, k=k)
            x0, y0, x1, y1 = (v / self.cap for v in bbox(O))
            cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, (y1 - y0) / 2
            inner = {"⊕": [L((x0, cy), (x1, cy), k), L((cx, y0), (cx, y1), k + 1)],
                     "⊖": [L((x0, cy), (x1, cy), k)],
                     "⊗": [L((cx - 0.7 * r, cy - 0.7 * r), (cx + 0.7 * r, cy + 0.7 * r), k),
                           L((cx + 0.7 * r, cy - 0.7 * r), (cx - 0.7 * r, cy + 0.7 * r), k + 1)],
                     "⊙": D(cx, cy, k)}[ch]
            return O + inner
        if ch in "∅⌀":
            O = self.glyph("0", k)
            x0, y0, x1, y1 = (v / self.cap for v in bbox(O))
            return O + [self.line((x0 - 0.1, y1 + 0.1), (x1 + 0.1, y0 - 0.1), k)]
        if ch == "⊥":
            return [L((0.3, -0.85), (0.3, 0), k), L((0, 0), (0.6, 0), k + 1)]
        if ch == "⊤":
            return [L((0, -0.85), (0.6, -0.85), k), L((0.3, -0.85), (0.3, 0), k + 1)]
        if ch == "∠":
            return [self.polyline([(0.6, -0.8), (0, 0), (0.75, 0)], k)]
        if ch == "∟":
            return [self.polyline([(0, -0.75), (0, 0), (0.7, 0)], k)]
        if ch in "△▵∆" and ch != "∆":
            return [self.polyline([(0.38, -0.8), (0, 0), (0.76, 0)], k, close=True)]
        if ch in "□◻":
            return [self.polyline([(0, -0.72), (0, 0), (0.72, 0), (0.72, -0.72)], k, close=True)]
        if ch in "◇⋄":
            return [self.polyline([(0.3, -0.85), (0, -0.42), (0.3, 0), (0.6, -0.42)], k, close=True)]
        if ch == "∴":
            return D(0.22, -0.62, k) + D(0.0, -0.1, k + 1) + D(0.44, -0.1, k)
        if ch == "∵":
            return D(0.0, -0.62, k) + D(0.44, -0.62, k + 1) + D(0.22, -0.1, k)
        if ch in "…":
            return D(0.0, -0.02, k) + D(0.24, -0.02, k + 1) + D(0.48, -0.02, k)
        if ch == "⋯":
            return D(0.0, A, k) + D(0.24, A, k + 1) + D(0.48, A, k)
        if ch == "⋮":
            return D(0.0, -0.8, k) + D(0.0, -0.45, k + 1) + D(0.0, -0.1, k)
        if ch == "⋱":
            return D(0.0, -0.8, k) + D(0.22, -0.45, k + 1) + D(0.44, -0.1, k)
        if ch in "′″‴":
            S, x = [], 0.0
            for i in range(" ′″‴".index(ch)):
                P_ = self.glyph("'", k + i)
                bx0 = bbox(P_)[0]
                S += moved(P_, x - bx0, 0)
                x += (bbox(P_)[2] - bx0) + 0.06 * self.cap
            return S
        if ch == "∞":
            S = rotated(self.piece("8", k), -math.pi / 2, (0, 0))
            return fit_box(S, x0=0, x1=0.85 * self.cap, keep_aspect=False, y0=(A - 0.21) * self.cap, y1=(A + 0.21) * self.cap)
        if ch == "√":
            return [self.polyline([(0, -0.42), (0.1, -0.5), (0.3, 0.05), (0.55, -1.05), (1.05, -1.05)], k)]
        if ch in "∛∜":
            S = self.recipe("√", k)
            n = self.glyph("3" if ch == "∛" else "4", k)
            return S + fit_box(n, x0=0.0, y0=-0.85 * self.cap, y1=-0.55 * self.cap)
        if ch in "∬∭":
            one = self.hershey("∫")
            w = bbox(one)[2] - bbox(one)[0]
            return [s for i in range(2 if ch == "∬" else 3) for s in moved(self.hershey("∫"), i * 0.45 * w, 0)]
        if ch == "∮":
            S = self.hershey("∫")
            x0, y0, x1, y1 = bbox(S)
            return S + self.sized("o", height=0.3, cx=(x0 + x1) / 2 / self.cap, cy=(y0 + y1) / 2 / self.cap, k=k)
        if ch == "∋":
            return mirror_x(self.hershey("∈"))
        if ch in "⊆⊇":
            S = self.hershey("⊂" if ch == "⊆" else "⊃")
            S = fit_box(S, y0=-0.92 * self.cap, y1=-0.3 * self.cap)
            x0, _, x1, _ = (v / self.cap for v in bbox(S))
            return S + [L((x0, -0.1), (x1, -0.1), k)]
        if ch in "∧⋀":
            return flip_y(self.sized("v", height=0.55 if ch == "∧" else 0.95, cy=A if ch == "∧" else -0.5, k=k))
        if ch in "∨⋁":
            return self.sized("v", height=0.55 if ch == "∨" else 0.95, cy=A if ch == "∨" else -0.5, k=k)
        if ch in "⋂⋃":
            return fit_box(self.hershey("∩" if ch == "⋂" else "∪"), y0=-1.0 * self.cap, y1=0.0)
        if ch == "¬":
            return [self.polyline([(0, A - 0.1), (0.6, A - 0.1), (0.6, A + 0.16)], k)]
        if ch == "∀":
            return flip_y(self.piece("A", k))
        if ch == "∃":
            return mirror_x(self.piece("E", k))
        if ch == "Θ":
            O = self.glyph("O", k)
            x0, y0, x1, y1 = (v / self.cap for v in bbox(O))
            return O + [L((x0 + 0.28 * (x1 - x0), (y0 + y1) / 2), (x1 - 0.28 * (x1 - x0), (y0 + y1) / 2), k)]
        if ch == "θ":
            O = self.glyph("0", k)
            x0, y0, x1, y1 = (v / self.cap for v in bbox(O))
            return O + [L((x0 + 0.08 * (x1 - x0), (y0 + y1) / 2), (x1 - 0.08 * (x1 - x0), (y0 + y1) / 2), k)]
        if ch == "ℏ":
            h = self.glyph("h", k)
            x0, y0, _, _ = (v / self.cap for v in bbox(h))
            return h + [L((x0 - 0.08, y0 + 0.3), (x0 + 0.25, y0 + 0.2), k)]
        if ch == "‰":
            S = self.glyph("%", k)
            x1 = bbox(S)[2] / self.cap
            return S + moved(self.sized("o", height=0.28, cx=0, cy=-0.14, k=k), (x1 + 0.08) * self.cap, 0)
        if ch in "‘‛":
            S = self.glyph("'", k)
            x0, y0, x1, y1 = bbox(S)
            return rotated(S, math.pi, ((x0 + x1) / 2, (y0 + y1) / 2))
        if ch == "“":
            return self.row(["‘", "‘"], k, 0.05)
        if ch == "”":
            return self.glyph('"', k)
        if ch == "„":
            return self.row([",", ","], k, 0.05)
        if ch in "‹›":
            return self.sized("<" if ch == "‹" else ">", height=0.32, cy=-0.36, k=k)
        if ch in "«»":
            one = "<" if ch == "«" else ">"
            S = self.sized(one, height=0.34, cy=-0.36, k=k)
            w = bbox(S)[2] - bbox(S)[0]
            return S + moved(self.sized(one, height=0.34, cy=-0.36, k=k + 1), 0.7 * w, 0)
        if ch in "†‡":
            S = [L((0.25, -1.0), (0.25, 0.15), k), L((0.0, -0.66), (0.5, -0.66), k + 1)]
            return S + ([L((0.0, -0.2), (0.5, -0.2), k)] if ch == "‡" else [])
        if ch == "¢":
            c = self.glyph("c", k)
            x0, y0, x1, y1 = (v / self.cap for v in bbox(c))
            return c + [L(((x0 + x1) / 2 + 0.02, y0 - 0.14), ((x0 + x1) / 2 - 0.02, y1 + 0.14), k)]
        if ch == "£":
            return [self.curve([(0.58, -0.82), (0.5, -0.97), (0.36, -1.0), (0.24, -0.9), (0.2, -0.65),
                                (0.2, -0.3), (0.12, -0.08), (0.0, 0.0), (0.2, -0.04), (0.42, 0.0), (0.62, -0.02)]),
                    L((0.04, -0.48), (0.42, -0.48), k)]
        if ch == "¥":
            Y = self.glyph("Y", k)
            x0, y0, x1, y1 = (v / self.cap for v in bbox(Y))
            cx = (x0 + x1) / 2
            return Y + [L((cx - 0.22, -0.4), (cx + 0.22, -0.4), k), L((cx - 0.22, -0.22), (cx + 0.22, -0.22), k + 1)]
        if ch == "¤":
            O = self.sized("o", height=0.4, cx=0.3, cy=-0.45, k=k)
            return O + [L((0.08, -0.69), (0.14, -0.63), k), L((0.52, -0.69), (0.46, -0.63), k),
                        L((0.08, -0.21), (0.14, -0.27), k), L((0.52, -0.21), (0.46, -0.27), k)]
        if ch in "©®":
            O = self.sized("O", height=1.0, cx=0.5, cy=-0.5, k=k)
            inner = self.sized("c" if ch == "©" else "R", height=0.4 if ch == "©" else 0.45, cx=0.5, cy=-0.48, k=k)
            return O + inner
        if ch == "™":
            T = scaled(self.glyph("T", k), 0.45)
            M = scaled(self.glyph("M", k), 0.45)
            S = moved(T, -bbox(T)[0], -0.55 * self.cap)
            return S + moved(M, bbox(S)[2] - bbox(M)[0] + 0.05 * self.cap, -0.55 * self.cap)
        if ch == "¶":
            return [self.curve([(0.45, -1.0), (0.2, -1.0), (0.05, -0.9), (0.03, -0.75), (0.12, -0.6), (0.3, -0.55)]),
                    L((0.3, -1.0), (0.3, 0.12), k), L((0.45, -1.0), (0.45, 0.12), k + 1)]
        if ch in "ÆæŒœ":
            a, e = {"Æ": "AE", "æ": "ae", "Œ": "OE", "œ": "oe"}[ch]
            S1, S2 = self.glyph(a, k), self.glyph(e, k)
            ax0, _, ax1, _ = bbox(S1)
            ov = 0.2 if ch.isupper() else 0.12
            return S1 + moved(S2, ax1 - ov * (ax1 - ax0) - bbox(S2)[0], 0)
        if ch in "Ðđ" or ch == "Đ":
            Dg = self.glyph("D" if ch != "đ" else "d", k)
            x0, y0, x1, y1 = (v / self.cap for v in bbox(Dg))
            if ch == "đ":
                return Dg + [L((x1 - 0.25, y0 + 0.15), (x1 + 0.08, y0 + 0.15), k)]
            return Dg + [L((x0 - 0.1, (y0 + y1) / 2), (x0 + 0.25, (y0 + y1) / 2), k)]
        if ch == "ð":
            S = self.hershey("δ")
            x0, y0, x1, y1 = (v / self.cap for v in bbox(S))
            return S + [L((x0 + 0.15 * (x1 - x0), y0 + 0.2), (x1, y0 + 0.08), k)]
        if ch in "Øø":
            O = self.glyph("O" if ch == "Ø" else "o", k)
            x0, y0, x1, y1 = (v / self.cap for v in bbox(O))
            return O + [self.line((x0 - 0.05, y1 + 0.06), (x1 + 0.05, y0 - 0.06), k)]
        if ch == "Þ":
            Dg = self.glyph("D", k)
            Dg = fit_box(Dg, y0=-0.78 * self.cap, y1=-0.22 * self.cap)
            Dg = moved(Dg, -bbox(Dg)[0], 0)
            return [L((0, -1.0), (0, 0), k)] + Dg
        if ch == "þ":
            p = self.glyph("p", k)
            x0, y0, x1, y1 = (v / self.cap for v in bbox(p))
            return [L((x0 + 0.02, -1.0), (x0 + 0.02, y0 + 0.05), k)] + p
        if ch in "ıȷ":
            return self.dotless("i" if ch == "ı" else "j")
        if ch == "ƒ":
            return self.glyph("f", k)
        return None

    def tilde(self, y, w, k: int = 0):
        """A tilde operator from the writer's own ñ tilde, stretched to `w` and centred at height y."""
        try:
            S, _, _ = self.writer_mark("tilde", False, k)
        except CannotBuild:
            S = [self.curve([(0, 0.04), (0.12, -0.05), (0.3, 0.03), (0.48, 0.05), (0.6, -0.04)])]
        return fit_box(S, x0=0, x1=w * self.cap, y0=(y - 0.07) * self.cap, y1=(y + 0.07) * self.cap, keep_aspect=False)

    # ---- finishing --------------------------------------------------------------------------------
    def writer_spacing(self, s: np.ndarray) -> np.ndarray:
        """Re-space a stroke's points at the writer's own median step, a little uneven as a
        tablet's are; corners stay sharp enough at that spacing, and ends are kept."""
        step = self.bank.writer_step(self.writer)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))]
        L = d[-1]
        if L <= step:
            return s[[0, -1]] if len(s) > 1 else s
        gaps = step * np.exp(self.rng.normal(0, 0.25, int(L / step) + 2))
        at = np.cumsum(gaps)
        at = np.r_[0, at[at < L - 0.3 * step], L]
        return np.stack([np.interp(at, d, s[:, 0]), np.interp(at, d, s[:, 1])], axis=1)


    def finish(self, S):
        """Slight smooth noise on a built glyph: a low-frequency wobble along each stroke, plus a
        small turn and size change. Dots stay dots."""
        sloppy = 1.0 - self.neatness
        amp = NOISE * self.cap * (0.5 + sloppy)
        out = []
        for s in S:
            s = np.asarray(s, float)
            if is_dot(s, self.cap):
                out.append(s.copy())
                continue
            # wobble on a fine copy, then space the points like the writer's own samples
            s = resample(s, self.cap / 45.0)
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))] / self.cap
            disp = np.zeros_like(s)
            for ax in (0, 1):
                for f in (0.55, 1.3):
                    disp[:, ax] += amp * self.rng.normal(0, 0.7) * np.sin(2 * np.pi * f * arc + self.rng.uniform(0, 2 * np.pi))
            out.append(self.writer_spacing(s + disp))
        x0, y0, x1, y1 = bbox(out)
        c = ((x0 + x1) / 2, (y0 + y1) / 2)
        out = rotated(out, self.rng.normal(0, 1.2) * (0.5 + sloppy) * np.pi / 180, c)
        return scaled(out, 1.0 + self.rng.normal(0, 0.02) * (0.5 + sloppy), about=(c[0], 0.0))


def clusters(text: str) -> list[str]:
    """Split text into characters, each with the combining marks that follow it (NFC first)."""
    out: list[str] = []
    for ch in unicodedata.normalize("NFC", text):
        if out and unicodedata.combining(ch) and out[-1] != " ":
            out[-1] += ch
        else:
            out.append(ch)
    return out


def is_space(ch: str) -> bool:
    return ch == " " or (len(ch) == 1 and unicodedata.category(ch) == "Zs")


# Characters worth checking when listing what a writer can write (see GlyphBank.supported).
CANDIDATE_RANGES = [(0x21, 0x7E), (0xA1, 0xFF), (0x100, 0x17F), (0x2B0, 0x2FF), (0x391, 0x3C9),
                    (0x3D0, 0x3F6), (0x1D2C, 0x1DBF), (0x2010, 0x205E), (0x2070, 0x209C),
                    (0x2100, 0x214F), (0x2150, 0x218B), (0x2190, 0x21FF), (0x2200, 0x22FF),
                    (0x2308, 0x230B), (0x2460, 0x24FF), (0x25A0, 0x25FF), (0x27E8, 0x27E9),
                    (0x27F5, 0x27FA), (0x2C7C, 0x2C7D)]
EXTRA_CANDIDATES = "€ƒ"


def candidates() -> list[str]:
    out = [chr(c) for a, b in CANDIDATE_RANGES for c in range(a, b + 1)]
    out += list(EXTRA_CANDIDATES)
    return [c for c in out if unicodedata.category(c) not in ("Cn", "Cc", "Cf", "Zs", "Mn", "Me")]
