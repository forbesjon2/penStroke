"""Layout for the 2.x line: places characters written one at a time, and draws what spans them.

    from src.v2.layout import write
    out = write(r"\\frac{\\sqrt{x+1}}{2} = \\overline{AB}", style="trn_UJI_W01", seed=0)

Characters come from a source: the 2.x model (ModelSource, the default) or the glyph bank
(BankSource), so the same layout can be compared with either. Layout places them with the glyph
bank's rule (src/glyphbank/bank.py: an 18-unit gap between ink boxes, a space of 0.55 digit
widths, a small random walk in baseline and size).

What spans characters is split. The source draws the fixed part, layout the spanning stroke,
sized to the measured ink of what it covers and drawn with a little wobble (hand_line):

* square root: the source's check mark ("√", src/v2/charset.CHECK), stretched to the radicand's
  height; the bar goes on from the check's top, in the same pen stroke, to past the radicand's
  right edge. An index (\\sqrt[3]{x}, ∛) sits in the check's crook.
* fraction: numerator and denominator smaller, stacked, centred on a bar as wide as the wider
  one plus a little, at the math axis.
* overline / underline (\\overline{AB}, A̅B̅, \\underline{x}): one bar over the whole run.

Superscripts and subscripts (x^2, x_{n+1}, x², xₙ) are the base characters, smaller, raised or
lowered; vulgar fractions (½) are a small numerator, the writer's "/" and a small denominator.

With the model as source, accented letters are split the same way: the model writes the base
letter and layout puts the accents on its measured ink, in the writer's own accent shapes where
the glyph bank has them (symbols.SymbolBuilder.add_marks: cut from their á é ñ ü ..., or a
template). A character drawn exactly like another (Χ, ∑, ...: charset.WRITTEN_AS) is asked for
as that one. The glyph bank as source writes both itself, as it always has.

Input: plain text with Unicode math, and this LaTeX subset: \\frac{}{}, \\sqrt{}, \\sqrt[]{},
\\overline{}, \\bar{}, \\underline{}, ^, _, {} groups, \\text{}, \\left \\right, spacing commands,
and the symbol commands in COMMANDS. Spaces are kept as word spaces, as the glyph bank does.
"""
from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass, field

import numpy as np

from src.glyphbank import bank as gb
from src.glyphbank import symbols
from src.pipeline.normalize import time_stroke_with_model
from src.v2 import charset as cs2

# placement, in cap heights unless noted (the script values are symbols.py's)
SCRIPT_SCALE = symbols.SUP_SCALE      # 0.62
SUP_RAISE = symbols.SUP_RAISE         # 0.45: superscript baseline above the baseline
SUB_DROP = symbols.SUB_DROP           # 0.22
AXIS = symbols.AXIS                   # 0.43: fraction bar height
FRAC_SCALE = 0.8                      # numerator and denominator size
FRAC_GAP = 0.12                       # between the bar and the numerator / denominator ink
FRAC_OVERHANG = 0.1                   # bar past the wider of the two, each side
ROOT_GAP = 0.1                        # root bar above the radicand's ink
ROOT_PAD = 0.07                       # root bar past the radicand's right edge
ROOT_CLEAR = 0.06                     # between the check mark and the radicand
ROOT_INDEX_SCALE = 0.5
OVER_GAP = 0.1                        # overline above the ink
OVER_PAD = 0.03
UNDER_GAP = 0.12
WOBBLE = 0.011                        # spanning strokes' wobble amplitude at neatness 0.5 (symbols.NOISE)

COMMANDS = {
    "pm": "±", "mp": "∓", "times": "×", "div": "÷", "cdot": "·", "ast": "∗", "le": "≤", "leq": "≤",
    "ge": "≥", "geq": "≥", "ne": "≠", "neq": "≠", "approx": "≈", "equiv": "≡", "sim": "∼",
    "simeq": "≃", "cong": "≅", "propto": "∝", "ll": "≪", "gg": "≫", "infty": "∞", "partial": "∂",
    "nabla": "∇", "sum": "∑", "prod": "∏", "int": "∫", "iint": "∬", "oint": "∮", "in": "∈",
    "notin": "∉", "ni": "∋", "subset": "⊂", "supset": "⊃", "subseteq": "⊆", "supseteq": "⊇",
    "cup": "∪", "cap": "∩", "forall": "∀", "exists": "∃", "nexists": "∄", "emptyset": "∅",
    "varnothing": "∅", "neg": "¬", "lnot": "¬", "wedge": "∧", "land": "∧", "vee": "∨", "lor": "∨",
    "angle": "∠", "perp": "⊥", "parallel": "∥", "mid": "∣", "circ": "∘", "bullet": "∙",
    "oplus": "⊕", "otimes": "⊗", "odot": "⊙", "therefore": "∴", "because": "∵", "cdots": "⋯",
    "ldots": "…", "dots": "…", "vdots": "⋮", "prime": "′", "to": "→", "rightarrow": "→",
    "leftarrow": "←", "gets": "←", "leftrightarrow": "↔", "Rightarrow": "⇒", "implies": "⇒",
    "Leftarrow": "⇐", "Leftrightarrow": "⇔", "iff": "⇔", "mapsto": "↦", "uparrow": "↑",
    "downarrow": "↓", "lfloor": "⌊", "rfloor": "⌋", "lceil": "⌈", "rceil": "⌉", "langle": "⟨",
    "rangle": "⟩", "degree": "°", "triangle": "△", "square": "□", "ell": "ℓ", "hbar": "ℏ",
    "aleph": "ℵ", "Re": "ℜ", "Im": "ℑ", "lbrace": "{", "rbrace": "}", "backslash": "\\",
    "vert": "|", "lvert": "|", "rvert": "|", "Vert": "‖", "%": "%", "$": "$", "&": "&", "#": "#",
    "_": "_", "{": "{", "}": "}",
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ϵ", "varepsilon": "ε",
    "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "ϑ", "iota": "ι", "kappa": "κ",
    "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ",
    "tau": "τ", "upsilon": "υ", "phi": "ϕ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ",
    "Upsilon": "Υ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
}
SPACES = {",": 0.3, ":": 0.4, ";": 0.5, " ": 1.0, "quad": 2.0, "qquad": 4.0, "!": 0.0}
GROUPING = ("text", "mathrm", "mathit", "mathbf", "operatorname", "textrm", "mbox")
OVERLINE_MARKS = {"̅": "over", "̄": "over", "̲": "under"}


# ---- parse ----------------------------------------------------------------------------------------
@dataclass
class Char:
    ch: str


@dataclass
class Space:
    width: float = 1.0          # in word spaces


@dataclass
class Group:
    items: list


@dataclass
class Script:
    kind: str                   # "super" | "sub"
    body: object


@dataclass
class Frac:
    num: object
    den: object


@dataclass
class Slashed:                  # a vulgar fraction such as ½
    num: str
    den: str


@dataclass
class Root:
    body: object
    index: object = None


@dataclass
class Line:                     # an overline or underline over a run
    kind: str                   # "over" | "under"
    body: object


class Parser:
    def __init__(self, text: str):
        self.t = symbols.clusters(text)
        self.i = 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self):
        c = self.peek()
        if c is None:
            raise ValueError("unexpected end of input")
        self.i += 1
        return c

    def parse(self) -> Group:
        g = self.seq(None)
        if self.peek() is not None:
            raise ValueError(f"unbalanced {self.peek()!r} at {self.i}")
        return g

    def seq(self, stop) -> Group:
        items: list = []
        while True:
            c = self.peek()
            if c is None:
                if stop is not None:
                    raise ValueError(f"missing {stop!r}")
                return Group(items)
            if c == stop:
                self.i += 1
                return Group(items)
            if c == "}":
                return Group(items) if stop is None else self.fail(c)
            if c in ("^", "_"):
                self.i += 1
                items.append(Script("super" if c == "^" else "sub", self.arg()))
                continue
            sc = cs2.script_of(c) if len(c) == 1 else None
            if sc:
                run = []
                while self.peek() and len(self.peek()) == 1 and (s2 := cs2.script_of(self.peek())) and s2[0] == sc[0]:
                    run.append(Char(s2[1]))
                    self.i += 1
                items.append(Script(sc[0], Group(run)))
                continue
            node = self.atom()
            # a run of characters under combining overlines is one overline
            if isinstance(node, Line) and items and isinstance(items[-1], Line) and items[-1].kind == node.kind \
                    and getattr(node, "_combining", False) and getattr(items[-1], "_combining", False):
                items[-1].body.items.extend(node.body.items)
                continue
            if node is not None:
                items.append(node)

    def fail(self, c):
        raise ValueError(f"unexpected {c!r} at {self.i}")

    def arg(self):
        while self.peek() == " ":
            self.i += 1
        c = self.peek()
        if c is None or c in ("}", ")", "]"):
            return Group([])
        if c == "{":
            self.i += 1
            return self.seq("}")
        return self.atom()

    def command(self):
        name = self.take()
        if name.isalpha():
            while self.peek() and len(self.peek()) == 1 and self.peek().isascii() and self.peek().isalpha():
                name += self.take()
        if name == "frac" or name == "dfrac" or name == "tfrac":
            return Frac(self.arg(), self.arg())
        if name == "sqrt":
            index = None
            if self.peek() == "[":
                self.i += 1
                index = self.seq("]")
            return Root(self.arg(), index)
        if name in ("overline", "bar"):
            return Line("over", self.arg())
        if name == "underline":
            return Line("under", self.arg())
        if name in GROUPING:
            return self.arg()
        if name in ("left", "right", "big", "Big", "bigl", "bigr"):
            d = self.take()
            if d == "\\":
                d = COMMANDS.get(self.command_name(), "")
            return Char(d) if d and d != "." else None
        if name in SPACES:
            return Space(SPACES[name]) if SPACES[name] else None
        if name in COMMANDS:
            return Char(COMMANDS[name])
        raise ValueError(f"unsupported command \\{name}")

    def command_name(self):
        name = self.take()
        while name.isalpha() and self.peek() and self.peek().isascii() and self.peek().isalpha():
            name += self.take()
        return name

    def atom(self):
        c = self.take()
        if c == "\\":
            return self.command()
        if c == "{":
            return self.seq("}")
        if symbols.is_space(c):
            return Space()
        if c in cs2.ROOTS:
            return Root(self.radicand(), Group([Char(cs2.ROOTS[c])]) if cs2.ROOTS[c] else None)
        if len(c) == 1 and (fr := cs2.fraction_of(c)):
            return Slashed(*fr)
        if len(c) > 1:            # a character with combining marks
            base, marks = c[0], c[1:]
            lines = [OVERLINE_MARKS[m] for m in marks if m in OVERLINE_MARKS]
            rest = "".join(m for m in marks if m not in OVERLINE_MARKS)
            ch = unicodedata.normalize("NFC", base + rest)
            if len(ch) > 1 and cs2.accent_parts(ch) is None:
                raise ValueError(f"no single character for {c!r}")
            node = Char(ch)        # several code points: a letter whose accents layout places
            for k in lines:
                node = Line(k, Group([node]))
                node._combining = True
            return node
        return Char(c)

    def radicand(self):
        """What a Unicode √ covers: a {group}, a (parenthesised group, parentheses dropped), a
        number, or one character with its scripts."""
        while self.peek() == " ":
            self.i += 1
        c = self.peek()
        if c is None or c in ("}", ")", "]"):
            return Group([])
        if c == "{":
            self.i += 1
            return self.seq("}")
        if c == "(":
            self.i += 1
            return self.seq(")")
        if c is not None and len(c) == 1 and c.isdigit():
            run = []
            while self.peek() and len(self.peek()) == 1 and (self.peek().isdigit() or self.peek() in ".,"):
                run.append(Char(self.take()))
            if run and run[-1].ch in ".,":
                self.i -= 1
                run.pop()
            return Group(run)
        node = self.atom()
        items = [node]
        while self.peek() in ("^", "_"):
            k = self.take()
            items.append(Script("super" if k == "^" else "sub", self.arg()))
        return Group(items)


def parse(text: str) -> Group:
    return Parser(text).parse()


# ---- boxes ----------------------------------------------------------------------------------------
@dataclass
class Item:
    label: str                  # the character, or "bar:root" / "bar:frac" / "bar:over" / "bar:under"
    strokes: list               # (n, 2) arrays, font units, y down, in drawing order
    scale: float = 1.0          # a character's size relative to the line's (scripts, fractions)
    base: float = 0.0           # and where its own baseline ended up (y)
    joins: bool = False         # its first stroke goes on from the previous item's last (no pen lift)
    span: list | None = None    # a bar: the ink box (x0, y0, x1, y1) of what it was drawn to cover


@dataclass
class Box:
    items: list = field(default_factory=list)

    def points(self):
        pts = [s for it in self.items for s in it.strokes if len(s)]
        return np.concatenate(pts) if pts else np.zeros((0, 2))

    def bbox(self):
        p = self.points()
        if not len(p):
            return 0.0, 0.0, 0.0, 0.0
        return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())

    def empty(self) -> bool:
        return not len(self.points())

    def shift(self, dx, dy):
        for it in self.items:
            it.strokes = [s + np.array([dx, dy]) for s in it.strokes]
            it.base += dy
            if it.span is not None:
                it.span = [it.span[0] + dx, it.span[1] + dy, it.span[2] + dx, it.span[3] + dy]
        return self

    def add(self, other: Box):
        self.items += other.items
        return self


# ---- character sources ----------------------------------------------------------------------------
class BankSource:
    """Characters from the glyph bank (its own samples, alternated, and what it builds)."""
    name = "glyphbank"
    composes = False            # it writes accented letters and look-alikes itself

    def __init__(self):
        from src.v2 import data as D
        self.D = D
        self.bank = gb.get_bank()

    def can_write(self, ch, style) -> bool:
        return ch in self.bank.supported(style)

    def glyphs(self, chars, style, seed, neatness, tag=""):
        out = []
        for pos, c in enumerate(chars):
            try:
                out.append(self.D.bank_glyph(self.bank, style, c, pos, seed, neatness))
            except KeyError as e:
                raise ValueError(f"cannot write {c!r} in style {style!r}: {e.args[0]}") from None
        return out


class ModelSource:
    """Characters from the 2.x model (src/v2/sample.py)."""
    composes = True             # layout places accents and asks for look-alikes (charset.WRITTEN_AS)

    def __init__(self, checkpoint: str | None = None, device: str = "cpu"):
        from src.v2.sample import get_writer
        self.w = get_writer(checkpoint, device)
        self.name = self.w.version
        self.last_info: list[dict] = []

    def can_write(self, ch, style) -> bool:
        return self.w.can_write(ch)

    def glyphs(self, chars, style, seed, neatness, tag=""):
        gone = [c for c in chars if cs2.removed(c)]
        if gone:
            raise ValueError(f"not in the 2.x character set: {''.join(dict.fromkeys(gone))!r}")
        try:
            res = self.w.write_chars(list(chars), style, seed, neatness, tag)
        except KeyError as e:
            raise ValueError(str(e.args[0])) from None
        self.last_info = [info for _, info in res]
        return [S if S else [np.zeros((1, 2))] for S, _ in res]


_SOURCES: dict = {}


def get_source(name: str = "model", checkpoint: str | None = None):
    key = (name, checkpoint)
    if key not in _SOURCES:
        _SOURCES[key] = BankSource() if name == "glyphbank" else ModelSource(checkpoint)
    return _SOURCES[key]


# ---- layout ---------------------------------------------------------------------------------------
class Layout:
    def __init__(self, style, seed, neatness, x_height_ratio, glyph, composes: bool = False):
        bank = gb.get_bank()
        self.bank, self.style, self.seed = bank, style, seed
        self.composes = composes                               # accents and look-alikes, see the top
        self.n_marked = 0
        m = bank.style_metrics(style)
        self.cap = m.cap_height
        self.space = gb.SPACE_WIDTH_FACTOR * m.median_digit_width + gb.CHAR_GAP
        self.lower = x_height_ratio / (m.x_height / m.cap_height) if x_height_ratio else 1.0
        self.x_height = m.x_height * self.lower
        self.step = bank.writer_step(style)
        self.neatness = neatness
        self.glyph = glyph                                     # ch -> strokes (the next in order)
        self.rng = np.random.default_rng([seed, gb.stable_hash(style, "v2-layout")])
        self.dy, self.ds = 0.0, 1.0                            # baseline and size random walks

    # -- one character --
    def strokes_of(self, ch: str) -> list:
        """The source's glyph for ch at its own size; with a composing source, a look-alike is
        asked for as the character it is drawn as, and an accented letter is its base letter
        with the accents placed on it here."""
        if not self.composes:
            return self.glyph(ch)
        ch = cs2.WRITTEN_AS.get(ch, ch)
        parts = cs2.accent_parts(ch)
        if parts is None or cs2.removed(ch):
            return self.glyph(ch)
        base, marks = parts
        base = cs2.WRITTEN_AS.get(base, base)
        B = [np.asarray(s, float) for s in self.glyph(base) if len(s)]
        if not B:
            return B
        self.n_marked += 1
        rng = np.random.default_rng([self.seed, gb.stable_hash(self.style, "v2-marks", self.n_marked)])
        b = symbols.SymbolBuilder(self.bank, self.style, self.n_marked, self.seed, self.neatness, 1.0, rng)
        if base in ("i", "j") and any(m in symbols.ABOVE for m in marks):
            body, dots = b.split_marks(B)                        # í: the accent takes the dot's place
            B = body if dots and body else B
        try:
            return b.add_marks(B, list(marks), base)
        except symbols.CannotBuild as e:
            raise ValueError(f"cannot place the accents of {ch!r}: {e.args[0]}") from None

    def char(self, ch: str, scale: float) -> Box:
        S = self.strokes_of(ch)
        k = scale * self.ds * (self.lower if ch.islower() else 1.0)
        S = [np.asarray(s, float) * k + np.array([0.0, self.dy * scale]) for s in S]
        item = Item(ch, S, scale * self.ds, self.dy * scale)
        self.dy += self.rng.normal(0.0, gb.BASELINE_DRIFT)
        self.ds *= 1.0 + self.rng.normal(0.0, gb.SIZE_DRIFT)
        return Box([item])

    # -- a hand-drawn straight stroke --
    def hand_line(self, a, b, scale: float) -> np.ndarray:
        """From a to b (font units), points at the writer's spacing, with a slow wobble across
        the line and a slight bow, at most a few hundredths of a cap height."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        v = b - a
        L = float(np.linalg.norm(v))
        if L < 1e-6:
            return a[None].copy()
        u = v / L
        perp = np.array([-u[1], u[0]])
        sloppy = 1.0 - self.neatness
        step = self.step * max(scale, 0.5)
        gaps = step * np.exp(self.rng.normal(0, 0.25, int(L / step) + 2))
        at = np.cumsum(gaps)
        at = np.r_[0.0, at[at < L - 0.3 * step], L]
        amp = WOBBLE * self.cap * scale * (0.5 + sloppy)
        arc = at / (self.cap * scale)
        off = np.zeros_like(at)
        for f in (0.55, 1.3):
            off += amp * self.rng.normal(0, 0.7) * np.sin(2 * np.pi * f * arc + self.rng.uniform(0, 2 * np.pi))
        off -= off[0]                                          # start exactly where asked
        off += amp * self.rng.normal(0, 1.0) * np.sin(np.pi * at / L)     # a slight bow
        return a + at[:, None] * u + off[:, None] * perp

    def end_jitter(self, scale: float) -> float:
        return self.rng.normal(0.0, 0.015) * self.cap * scale * (0.5 + (1.0 - self.neatness))

    # -- nodes --
    def render(self, node, scale: float) -> Box:
        if isinstance(node, Char):
            return self.char(node.ch, scale)
        if isinstance(node, Group):
            return self.row(node.items, scale)
        if isinstance(node, Frac):
            return self.frac(node, scale)
        if isinstance(node, Root):
            return self.root(node, scale)
        if isinstance(node, Line):
            return self.line(node, scale)
        if isinstance(node, Slashed):
            return self.slashed(node, scale)
        if isinstance(node, Script):            # a script with no base: as if after an empty one
            return self.row([node], scale)
        raise TypeError(node)

    def row(self, items, scale: float) -> Box:
        out = Box()
        x = 0.0
        prev, prev_script = None, None         # the last box placed, and the script attached to it
        for node in items:
            if isinstance(node, Space):
                x += node.width * self.space * scale
                self.dy += self.rng.normal(0.0, gb.BASELINE_DRIFT)
                self.ds *= 1.0 + self.rng.normal(0.0, gb.SIZE_DRIFT)
                prev = prev_script = None
                continue
            if isinstance(node, Script):
                b = self.render(node.body, scale * SCRIPT_SCALE)
                if b.empty():
                    continue
                bx0 = b.bbox()[0]
                if node.kind == "super":
                    base_top = prev[1] if prev else -self.cap * scale
                    y = min(-SUP_RAISE * self.cap * scale, base_top + 0.35 * self.cap * scale)
                else:
                    base_bot = prev[3] if prev else 0.0
                    y = max(SUB_DROP * self.cap * scale, base_bot - 0.2 * self.cap * scale)
                # a sub after a super (or the reverse) on the same base stacks under it
                if prev_script is not None and prev_script[0] != node.kind:
                    x0 = prev_script[1]
                else:
                    x0 = (prev[2] if prev else x - gb.CHAR_GAP * scale) + 0.5 * gb.CHAR_GAP * scale
                b.shift(x0 - bx0, y)
                out.add(b)
                x = max(x, b.bbox()[2] + gb.CHAR_GAP * scale)
                prev_script = (node.kind, x0) if prev_script is None else None
                continue
            b = self.render(node, scale)
            if b.empty():
                continue
            bx0, _, _bx1, _ = b.bbox()
            b.shift(x - bx0, 0.0)
            out.add(b)
            prev = b.bbox()
            prev_script = None
            x = prev[2] + gb.CHAR_GAP * scale
        return out

    def frac(self, node: Frac, scale: float) -> Box:
        s = scale * FRAC_SCALE
        N, Dn = self.render(node.num, s), self.render(node.den, s)
        nx0, _ny0, nx1, ny1 = N.bbox()
        dx0, dy0, dx1, _dy1 = Dn.bbox()
        c = self.cap * scale
        W = max(nx1 - nx0, dx1 - dx0) + 2 * FRAC_OVERHANG * c
        bar_y = -AXIS * c
        N.shift(W / 2 - (nx0 + nx1) / 2, bar_y - FRAC_GAP * c - ny1)
        Dn.shift(W / 2 - (dx0 + dx1) / 2, bar_y + FRAC_GAP * c - dy0)
        bar = self.hand_line((self.end_jitter(scale), bar_y), (W + self.end_jitter(scale), bar_y + self.end_jitter(scale) * 0.5), scale)
        out = Box()
        out.add(N)
        ux0, uy0, ux1, uy1 = (min(a, b) if k < 2 else max(a, b) for k, (a, b) in enumerate(zip(N.bbox(), Dn.bbox())))
        out.items.append(Item("bar:frac", [bar], span=[ux0, uy0, ux1, uy1]))
        out.add(Dn)
        return out

    def root(self, node: Root, scale: float) -> Box:
        c = self.cap * scale
        index = self.render(node.index, scale * ROOT_INDEX_SCALE) if node.index is not None else None
        C = self.strokes_of("√")
        R = self.render(node.body, scale)
        # an empty radicand still gets a short bar
        rx0, ry0, rx1, ry1 = R.bbox() if not R.empty() else (0.0, -0.6 * c, 0.3 * c, 0.0)
        top = min(ry0, -0.6 * c)
        bar_y = top - ROOT_GAP * c
        bottom = max(ry1, 0.0) + 0.04 * c
        # the check mark: its top (where the bar starts) at bar_y, its bottom at the radicand's
        C = [np.asarray(s, float) for s in C if len(s)]
        allp = np.concatenate(C)
        ci, cj = min(((i, j) for i, s in enumerate(C) for j in range(len(s))), key=lambda ij: C[ij[0]][ij[1], 1])
        tip = C[ci][cj]
        h = max(allp[:, 1].max() - tip[1], 1e-6)
        ky = (bottom - bar_y) / h
        kx = math.sqrt(ky * scale) * self.ds
        C = [np.stack([(s[:, 0] - tip[0]) * kx, (s[:, 1] - tip[1]) * ky], 1) for s in C]
        C = [s + np.array([rx0 - ROOT_CLEAR * c, bar_y]) for s in C]
        start = C[ci][cj]
        end = (rx1 + ROOT_PAD * c + self.end_jitter(scale), bar_y + self.end_jitter(scale) * 0.5)
        bar = self.hand_line(start, end, scale)
        # where the check ends at its top (it should), the bar goes on in the same pen stroke
        joins = ci == len(C) - 1 and cj == len(C[ci]) - 1
        items = [Item("√", C), Item("bar:root", [bar], joins=joins,
                                    span=None if R.empty() else [rx0, ry0, rx1, ry1])]
        out = Box()
        if index is not None and not index.empty():
            # in the crook: right edge over the check's first point, bottom just above it
            first = C[0][0]
            _ix0, _iy0, ix1, iy1 = index.bbox()
            index.shift(first[0] + 0.05 * c - ix1, first[1] - 0.06 * c - iy1)
            out.add(index)
        out.items += items
        out.add(R)
        return out

    def line(self, node: Line, scale: float) -> Box:
        B = self.render(node.body, scale)
        if B.empty():
            return B
        c = self.cap * scale
        x0, y0, x1, y1 = B.bbox()
        y = y0 - OVER_GAP * c if node.kind == "over" else max(y1, 0.0) + UNDER_GAP * c
        bar = self.hand_line((x0 - OVER_PAD * c + self.end_jitter(scale), y),
                             (x1 + OVER_PAD * c + self.end_jitter(scale), y + 0.5 * self.end_jitter(scale)), scale)
        B.items.append(Item("bar:" + node.kind, [bar], span=[x0, y0, x1, y1]))
        return B

    def slashed(self, node: Slashed, scale: float) -> Box:
        s = scale * 0.55
        N = self.render(Group([Char(ch) for ch in node.num]), s)
        Dn = self.render(Group([Char(ch) for ch in node.den]), s)
        sl = self.char("/", scale * 0.9)
        c = self.cap * scale
        out = Box()
        x = 0.0
        for b, y in ((N, -0.45 * c), (sl, 0.0), (Dn, 0.0)):
            bx0 = b.bbox()[0]
            b.shift(x - bx0, y)
            out.add(b)
            x = b.bbox()[2] + 0.3 * gb.CHAR_GAP * scale
        return out


def _collect(tree: Group, style: str, seed: int, neatness: float, x_height_ratio, composes: bool = False) -> list[str]:
    """The characters the source will be asked for, in the order layout asks for them."""
    asked: list[str] = []

    def dummy(ch):
        asked.append(ch)
        return [np.array([[0.0, -100.0], [100.0, 0.0]])]
    Layout(style, seed, neatness, x_height_ratio, dummy, composes).render(tree, 1.0)
    return asked


def compose(text: str, style: str, seed: int = 0, neatness: float = 0.7, x_height_ratio=None,
            source="model", checkpoint: str | None = None) -> tuple[list[Item], dict]:
    """Lay out text; returns (items in drawing order, metrics)."""
    src = get_source(source, checkpoint) if isinstance(source, str) else source
    if style not in gb.get_bank().writers:
        raise KeyError(f"unknown style {style!r}")
    tree = parse(text)
    composes = getattr(src, "composes", False)
    asked = _collect(tree, style, seed, neatness, x_height_ratio, composes)
    glyphs = iter(src.glyphs(asked, style, seed, neatness, tag=text) if asked else [])
    lay = Layout(style, seed, neatness, x_height_ratio, lambda ch: next(glyphs), composes)
    box = lay.render(tree, 1.0)
    return box.items, {"cap_height": lay.cap, "x_height": lay.x_height, "source": src.name}


def timed(items: list[Item], neatness: float) -> list[list[list[float]]]:
    """Strokes [[x, y, t], ...] in drawing order, timed with the glyph bank's speed model. An
    item that joins the one before (a root's bar) goes on in the same stroke, timed as one."""
    speed = gb.get_bank().speed_model
    strokes: list[list] = []                  # [points, ends an item]
    for it in items:
        for k, s in enumerate(it.strokes):
            if not len(s):
                continue
            s = np.asarray(s, float)
            if k == 0 and it.joins and strokes:
                strokes[-1][0] = np.concatenate([strokes[-1][0], s[1:]])
            else:
                strokes.append([s, False])
        if strokes:
            strokes[-1][1] = True
    out, t = [], 0.0
    for s, ends in strokes:
        ts = time_stroke_with_model(s, speed) + t
        out.append(np.concatenate([s, ts[:, None]], 1).tolist())
        t = float(ts[-1]) + (0.04 * (1.0 + (1.0 - neatness)) if ends else gb.LIFT_GAP)
    return out


def write(text: str, style: str = "trn_UJI_W01", seed: int = 0, neatness: float = 0.7,
          x_height_ratio: float | None = None, source: str = "model", checkpoint: str | None = None) -> dict:
    """write(text, style, seed, neatness) -> {strokes, baseline, x_height, cap_height, advance, ...},
    the same shape as the glyph bank's write(), plus "items": [(label, strokes)] in drawing order."""
    items, m = compose(text, style, seed, neatness, x_height_ratio, source, checkpoint)
    strokes = timed(items, neatness)
    xs = [p[0] for s in strokes for p in s]
    return {"strokes": strokes, "baseline": 0.0, "x_height": m["x_height"], "cap_height": m["cap_height"],
            "advance": float(max(xs)) if xs else 0.0, "style": style,
            "model_version": f"{m['source']}+layout-v2",
            "items": [(it.label, [np.asarray(s).tolist() for s in it.strokes]) for it in items]}
