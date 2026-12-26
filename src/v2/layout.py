"""Layout for the 2.x line: places characters written one at a time, and draws what spans them.

    from src.v2.layout import write
    from src.write_options import WriteOptions
    out = write(r"\\frac{\\sqrt{x+1}}{2} = \\overline{AB}", WriteOptions(style="trn_UJI_W01", backend="v2"))

Characters come from a source: the 2.x model (ModelSource, the default) or the glyph bank
(BankSource), so the same layout can be compared with either. Layout places them with the glyph
bank's rule (src/glyphbank/compositor.py: an 18-unit gap between ink boxes, a space of 0.55 digit
widths, a small random walk in baseline and size).

What spans characters is split. The source draws the fixed part, layout the spanning stroke,
sized to the measured ink of what it covers and drawn with a little wobble (draw_hand_line):

* square root: the source's check mark ("√", src/v2/charset.CHECK_MARK), stretched to the radicand's
  height; the bar goes on from the check's top, in the same pen stroke, to past the radicand's
  right edge. An index (\\sqrt[3]{x}, ∛) sits in the check's crook.
* fraction: numerator and denominator smaller, stacked, centred on a bar as wide as the wider
  one plus a little, at the math axis.
* overline / underline (\\overline{AB}, A̅B̅, \\underline{x}): one bar over the whole run.

Superscripts and subscripts (x^2, x_{n+1}, x², xₙ) are the base characters, smaller, raised or
lowered; vulgar fractions (½) are a small numerator, the writer's "/" and a small denominator.

With the model as source, accented letters are split the same way: the model writes the base
letter and layout puts the accents on its measured ink, in the writer's own accent shapes where
the glyph bank has them (symbols.SymbolBuilder.add_accents: cut from their á é ñ ü ..., or a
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

from src.glyphbank import symbols
from src.glyphbank.bank import get_bank
from src.glyphbank.compositor import (
    BASELINE_DRIFT,
    CHAR_GAP,
    LIFT_GAP,
    SIZE_DRIFT,
    SPACE_WIDTH_FACTOR,
    get_char_pause,
)
from src.pipeline.normalize import time_stroke
from src.seeds import make_rng
from src.v2 import charset as cs2
from src.v2.sample import SamplingRequest
from src.write_options import WriteOptions

# placement, in cap heights unless noted (the script values are symbols.py's)
SCRIPT_SCALE = symbols.SCRIPT_SCALE              # 0.62
SUPERSCRIPT_RAISE = symbols.SUPERSCRIPT_RAISE    # 0.45: superscript baseline above the baseline
SUBSCRIPT_DROP = symbols.SUBSCRIPT_DROP          # 0.22
AXIS = symbols.AXIS                              # 0.43: fraction bar height
FRACTION_SCALE = 0.8                  # numerator and denominator size
FRACTION_GAP = 0.12                   # between the bar and the numerator / denominator ink
FRACTION_OVERHANG = 0.1               # bar past the wider of the two, each side
ROOT_GAP = 0.1                        # root bar above the radicand's ink
ROOT_PAD = 0.07                       # root bar past the radicand's right edge
ROOT_CLEARANCE = 0.06                 # between the check mark and the radicand
ROOT_INDEX_SCALE = 0.5
DIVIDE_DOT_GAP = 0.22                 # ÷: each dot's centre from the bar (the glyph bank's recipe)
TIMES_HEIGHT = 0.44                   # ×: the letter x's height on the math axis (the glyph bank's recipe)
OVERLINE_GAP = 0.1                    # overline above the ink
OVERLINE_PAD = 0.03
UNDERLINE_GAP = 0.12
WOBBLE_AMPLITUDE = symbols.WOBBLE_AMPLITUDE   # spanning strokes' wobble at neatness 0.5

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
class CharNode:
    char: str


@dataclass
class SpaceNode:
    width: float = 1.0          # in word spaces


@dataclass
class GroupNode:
    items: list


@dataclass
class ScriptNode:
    kind: str                   # "super" | "sub"
    body: object


@dataclass
class FractionNode:
    numerator: object
    denominator: object


@dataclass
class SlashedFractionNode:      # a vulgar fraction such as ½
    numerator: str
    denominator: str


@dataclass
class RootNode:
    body: object
    index: object = None


@dataclass
class LineNode:                 # an overline or underline over a run
    kind: str                   # "over" | "under"
    body: object
    is_combining: bool = False  # from combining overline marks (A̅B̅): a run of them is one line


class Parser:
    """Reads text (Unicode math and the LaTeX subset above) into a tree of nodes."""

    def __init__(self, text: str):
        self.clusters = symbols.split_into_clusters(text)
        self.position = 0

    def peek(self):
        return self.clusters[self.position] if self.position < len(self.clusters) else None

    def take(self):
        cluster = self.peek()
        if cluster is None:
            raise ValueError("unexpected end of input")
        self.position += 1
        return cluster

    def skip_spaces(self):
        while self.peek() == " ":
            self.position += 1

    def is_single_ascii_letter_next(self) -> bool:
        cluster = self.peek()
        return bool(cluster) and len(cluster) == 1 and cluster.isascii() and cluster.isalpha()

    def parse(self) -> GroupNode:
        tree = self.parse_sequence(None)
        if self.peek() is not None:
            raise ValueError(f"unbalanced {self.peek()!r} at {self.position}")
        return tree

    def parse_sequence(self, stop) -> GroupNode:
        """Nodes up to `stop` (consumed), or to the end of the input or a "}" when stop is None."""
        items: list = []
        while True:
            cluster = self.peek()
            if cluster is None:
                if stop is not None:
                    raise ValueError(f"missing {stop!r}")
                return GroupNode(items)
            if cluster == stop:
                self.position += 1
                return GroupNode(items)
            if cluster == "}":
                if stop is None:
                    return GroupNode(items)
                raise ValueError(f"unexpected {cluster!r} at {self.position}")
            if cluster in ("^", "_"):
                self.position += 1
                items.append(ScriptNode("super" if cluster == "^" else "sub", self.parse_argument()))
                continue
            script = cs2.get_script_parts(cluster) if len(cluster) == 1 else None
            if script:
                items.append(self.parse_script_run(script[0]))
                continue
            node = self.parse_atom()
            if isinstance(node, LineNode) and items and is_same_combining_line(items[-1], node):
                items[-1].body.items.extend(node.body.items)
                continue
            if node is not None:
                items.append(node)

    def parse_script_run(self, kind: str) -> ScriptNode:
        """A run of Unicode superscripts (or subscripts): x²³ is x^{23}."""
        run = []
        while self.peek() and len(self.peek()) == 1 and (script := cs2.get_script_parts(self.peek())) and script[0] == kind:
            run.append(CharNode(script[1]))
            self.position += 1
        return ScriptNode(kind, GroupNode(run))

    def parse_argument(self):
        self.skip_spaces()
        cluster = self.peek()
        if cluster is None or cluster in ("}", ")", "]"):
            return GroupNode([])
        if cluster == "{":
            self.position += 1
            return self.parse_sequence("}")
        return self.parse_atom()

    def parse_command(self):
        name = self.take()
        if name.isalpha():
            while self.is_single_ascii_letter_next():
                name += self.take()
        if name in ("frac", "dfrac", "tfrac"):
            return FractionNode(self.parse_argument(), self.parse_argument())
        if name == "sqrt":
            index = None
            if self.peek() == "[":
                self.position += 1
                index = self.parse_sequence("]")
            return RootNode(self.parse_argument(), index)
        if name in ("overline", "bar"):
            return LineNode("over", self.parse_argument())
        if name == "underline":
            return LineNode("under", self.parse_argument())
        if name in GROUPING:
            return self.parse_argument()
        if name in ("left", "right", "big", "Big", "bigl", "bigr"):
            delimiter = self.take()
            if delimiter == "\\":
                delimiter = COMMANDS.get(self.read_command_name(), "")
            return CharNode(delimiter) if delimiter and delimiter != "." else None
        if name in SPACES:
            return SpaceNode(SPACES[name]) if SPACES[name] else None
        if name in COMMANDS:
            return CharNode(COMMANDS[name])
        raise ValueError(f"unsupported command \\{name}")

    def read_command_name(self):
        name = self.take()
        while name.isalpha() and self.is_single_ascii_letter_next():
            name += self.take()
        return name

    def parse_atom(self):
        cluster = self.take()
        if cluster == "\\":
            return self.parse_command()
        if cluster == "{":
            return self.parse_sequence("}")
        if symbols.is_space(cluster):
            return SpaceNode()
        if cluster in cs2.ROOT_INDICES:
            index = cs2.ROOT_INDICES[cluster]
            return RootNode(self.parse_radicand(), GroupNode([CharNode(index)]) if index else None)
        if len(cluster) == 1 and (fraction := cs2.get_fraction_parts(cluster)):
            return SlashedFractionNode(*fraction)
        if len(cluster) > 1:            # a character with combining marks
            return parse_marked_char(cluster)
        return CharNode(cluster)

    def parse_radicand(self):
        """What a Unicode √ covers: a {group}, a (parenthesised group, parentheses dropped), a
        number, or one character with its scripts."""
        self.skip_spaces()
        cluster = self.peek()
        if cluster is None or cluster in ("}", ")", "]"):
            return GroupNode([])
        if cluster in ("{", "("):
            self.position += 1
            return self.parse_sequence("}" if cluster == "{" else ")")
        if len(cluster) == 1 and cluster.isdigit():
            return self.parse_number()
        items = [self.parse_atom()]
        while self.peek() in ("^", "_"):
            kind = self.take()
            items.append(ScriptNode("super" if kind == "^" else "sub", self.parse_argument()))
        return GroupNode(items)

    def parse_number(self) -> GroupNode:
        """Digits with decimal points or commas inside (not a trailing one)."""
        run = []
        while self.peek() and len(self.peek()) == 1 and (self.peek().isdigit() or self.peek() in ".,"):
            run.append(CharNode(self.take()))
        if run and run[-1].char in ".,":
            self.position -= 1
            run.pop()
        return GroupNode(run)


def parse_marked_char(cluster: str):
    """A character with combining marks: its accents stay on it (one character, which layout or
    the source builds); combining overlines and underlines become lines over it."""
    base, marks = cluster[0], cluster[1:]
    line_kinds = [OVERLINE_MARKS[mark] for mark in marks if mark in OVERLINE_MARKS]
    accents = "".join(mark for mark in marks if mark not in OVERLINE_MARKS)
    char = unicodedata.normalize("NFC", base + accents)
    if len(char) > 1 and cs2.get_accent_parts(char) is None:
        raise ValueError(f"no single character for {cluster!r}")
    node = CharNode(char)        # several code points: a letter whose accents layout places
    for kind in line_kinds:
        node = LineNode(kind, GroupNode([node]), is_combining=True)
    return node


def is_same_combining_line(previous, node: LineNode) -> bool:
    return (isinstance(previous, LineNode) and previous.kind == node.kind
            and previous.is_combining and node.is_combining)


def parse(text: str) -> GroupNode:
    return Parser(text).parse()


# ---- boxes ----------------------------------------------------------------------------------------
@dataclass
class Item:
    label: str                  # the character, or "bar:root" / "bar:frac" / "bar:over" / "bar:under"
    strokes: list               # (n, 2) arrays, font units, y down, in drawing order
    scale: float = 1.0          # a character's size relative to the line's (scripts, fractions)
    baseline: float = 0.0       # and where its own baseline ended up (y)
    is_joined: bool = False     # its first stroke goes on from the previous item's last (no pen lift)
    span: list | None = None    # a bar: the ink box (x0, y0, x1, y1) of what it was drawn to cover


@dataclass
class Box:
    """Placed items, moved together."""
    items: list = field(default_factory=list)

    def get_points(self):
        points = [stroke for item in self.items for stroke in item.strokes if len(stroke)]
        return np.concatenate(points) if points else np.zeros((0, 2))

    def measure_ink_box(self):
        """(left, top, right, bottom) of the ink; zeros if there is none."""
        points = self.get_points()
        if not len(points):
            return 0.0, 0.0, 0.0, 0.0
        return float(points[:, 0].min()), float(points[:, 1].min()), float(points[:, 0].max()), float(points[:, 1].max())

    def is_empty(self) -> bool:
        return not len(self.get_points())

    def move_by(self, dx, dy):
        for item in self.items:
            item.strokes = [stroke + np.array([dx, dy]) for stroke in item.strokes]
            item.baseline += dy
            if item.span is not None:
                item.span = [item.span[0] + dx, item.span[1] + dy, item.span[2] + dx, item.span[3] + dy]
        return self

    def add_box(self, other: Box):
        self.items += other.items
        return self

    def add_item(self, item: Item):
        self.items.append(item)
        return self


# ---- character sources ----------------------------------------------------------------------------
class BankSource:
    """Characters from the glyph bank (its own samples, alternated, and what it builds)."""
    name = "glyphbank"
    is_composing = False        # it writes accented letters and look-alikes itself

    def __init__(self):
        self.bank = get_bank()

    def write_glyphs(self, chars, request: SamplingRequest):
        from src.v2.data import draw_bank_glyph
        glyphs = []
        for position, char in enumerate(chars):
            try:
                glyph_request = symbols.GlyphRequest(request.style, position, request.seed, request.neatness)
                glyphs.append(draw_bank_glyph(self.bank, glyph_request, char))
            except KeyError as error:
                raise ValueError(f"cannot write {char!r} in style {request.style!r}: {error.args[0]}") from None
        return glyphs


class ModelSource:
    """Characters from the 2.x model (src/v2/sample.py)."""
    is_composing = True         # layout places accents and asks for look-alikes (charset.WRITTEN_AS)

    def __init__(self, checkpoint: str | None = None, device: str = "cpu"):
        from src.v2.sample import get_writer
        self.writer = get_writer(checkpoint, device)
        self.name = self.writer.version
        self.last_info: list[dict] = []

    def can_write(self, char) -> bool:
        return self.writer.can_write(char)

    def write_chars(self, chars, request: SamplingRequest):
        """The model's [(strokes, info)] for the characters (src/v2/sample.ModelWriter.write_chars)."""
        return self.writer.write_chars(chars, request)

    def write_glyphs(self, chars, request: SamplingRequest):
        removed = [char for char in chars if cs2.is_removed(char)]
        if removed:
            raise ValueError(f"not in the 2.x character set: {''.join(dict.fromkeys(removed))!r}")
        try:
            written = self.writer.write_chars(list(chars), request)
        except KeyError as error:
            raise ValueError(str(error.args[0])) from None
        self.last_info = [info for _, info in written]
        return [strokes if strokes else [np.zeros((1, 2))] for strokes, _ in written]


_SOURCES: dict = {}


def get_source(name: str = "model", checkpoint: str | None = None):
    """The character source by name ("model" or "glyphbank"), made once per process."""
    key = (name, checkpoint)
    if key not in _SOURCES:
        _SOURCES[key] = BankSource() if name == "glyphbank" else ModelSource(checkpoint)
    return _SOURCES[key]


def get_source_for(options: WriteOptions):
    """The source a backend writes with: "v2-glyphbank" the glyph bank's, else the model's."""
    return get_source("glyphbank" if options.backend == "v2-glyphbank" else "model", options.checkpoint)


# ---- layout ---------------------------------------------------------------------------------------
class Layout:
    """Places a parsed tree: each character from `next_glyph` (the source's glyphs in the order
    they are asked for), and the spanning strokes drawn here."""

    def __init__(self, options: WriteOptions, next_glyph, is_composing: bool = False):
        bank = get_bank()
        self.bank, self.style, self.seed, self.neatness = bank, options.style, options.seed, options.neatness
        self.is_composing = is_composing                       # accents and look-alikes, see the top
        self.marked_count = 0
        metrics = bank.measure_style(options.style)
        self.cap_height = metrics.cap_height
        self.space_width = SPACE_WIDTH_FACTOR * metrics.median_digit_width + CHAR_GAP
        ratio = options.x_height_ratio
        self.lowercase_scale = ratio / (metrics.x_height / metrics.cap_height) if ratio else 1.0
        self.x_height = metrics.x_height * self.lowercase_scale
        self.point_spacing = bank.measure_point_spacing(options.style)
        self.next_glyph = next_glyph                           # char -> strokes (the next in order)
        self.rng = make_rng(options.seed, options.style, "v2-layout")
        self.baseline_drift, self.size_drift = 0.0, 1.0        # baseline and size random walks

    def drift(self):
        """One more step of the baseline and size random walks."""
        self.baseline_drift += self.rng.normal(0.0, BASELINE_DRIFT)
        self.size_drift *= 1.0 + self.rng.normal(0.0, SIZE_DRIFT)

    # -- one character --
    def get_char_strokes(self, char: str) -> list:
        """The source's glyph for char at its own size; with a composing source, a look-alike is
        asked for as the character it is drawn as, and an accented letter is its base letter
        with the accents placed on it here."""
        if not self.is_composing:
            return self.next_glyph(char)
        char = cs2.WRITTEN_AS.get(char, char)
        if char == "÷":
            return self.assemble_divide()
        if char == "×":
            return self.assemble_times()
        parts = cs2.get_accent_parts(char)
        if parts is None or cs2.is_removed(char):
            return self.next_glyph(char)
        base, marks = parts
        base = cs2.WRITTEN_AS.get(base, base)
        base_strokes = [np.asarray(stroke, float) for stroke in self.next_glyph(base) if len(stroke)]
        if not base_strokes:
            return base_strokes
        self.marked_count += 1
        rng = make_rng(self.seed, self.style, "v2-marks", self.marked_count)
        builder = symbols.SymbolBuilder(self.bank, symbols.GlyphRequest(self.style, self.marked_count, self.seed,
                                                                        self.neatness, 1.0), rng)
        if base in ("i", "j") and any(mark in symbols.MARKS_ABOVE for mark in marks):
            body, dots = builder.split_off_marks(base_strokes)    # í: the accent takes the dot's place
            base_strokes = body if dots and body else base_strokes
        try:
            return builder.add_accents(base_strokes, list(marks), base)
        except symbols.UnbuildableCharacterError as error:
            raise ValueError(f"cannot place the accents of {char!r}: {error.args[0]}") from None

    def assemble_divide(self) -> list:
        """÷ as the source's own "−" with its "." centred above and below the bar's middle."""
        bar = [np.asarray(stroke, float) for stroke in self.next_glyph("−") if len(stroke)]
        dots = [[np.asarray(stroke, float) for stroke in self.next_glyph(".") if len(stroke)] for _ in range(2)]
        if not bar or not all(dots):
            return bar + [stroke for dot in dots for stroke in dot]
        bar_points = np.concatenate(bar)
        middle = np.array([(bar_points[:, 0].min() + bar_points[:, 0].max()) / 2, bar_points[:, 1].mean()])
        gap = DIVIDE_DOT_GAP * self.cap_height
        placed = list(bar)
        for dot, offset in zip(dots, (-gap, gap)):              # y down: above the bar, then below
            dot_points = np.concatenate(dot)
            dot_center = (dot_points.min(0) + dot_points.max(0)) / 2
            placed += [stroke - dot_center + middle + np.array([0.0, offset]) for stroke in dot]
        return placed

    def assemble_times(self) -> list:
        """× as the source's own letter "x", scaled to TIMES_HEIGHT and centred on the math axis."""
        strokes = [np.asarray(stroke, float) for stroke in self.next_glyph("x") if len(stroke)]
        if not strokes:
            return strokes
        points = np.concatenate(strokes)
        left, top = points.min(0)
        bottom = points[:, 1].max()
        factor = TIMES_HEIGHT * self.cap_height / max(bottom - top, 1e-6)
        axis_y = -AXIS * self.cap_height
        return [np.column_stack([(stroke[:, 0] - left) * factor, (stroke[:, 1] - (top + bottom) / 2) * factor + axis_y])
                for stroke in strokes]

    def place_char(self, char: str, scale: float) -> Box:
        strokes = self.get_char_strokes(char)
        factor = scale * self.size_drift * (self.lowercase_scale if char.islower() else 1.0)
        strokes = [np.asarray(stroke, float) * factor + np.array([0.0, self.baseline_drift * scale]) for stroke in strokes]
        item = Item(char, strokes, scale * self.size_drift, self.baseline_drift * scale)
        self.drift()
        return Box([item])

    # -- a hand-drawn straight stroke --
    def draw_hand_line(self, start, end, scale: float) -> np.ndarray:
        """From start to end (font units), points at the writer's spacing, with a slow wobble
        across the line and a slight bow, at most a few hundredths of a cap height."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        length = float(np.linalg.norm(end - start))
        if length < 1e-6:
            return start[None].copy()
        along = (end - start) / length
        across = np.array([-along[1], along[0]])
        sloppiness = 1.0 - self.neatness
        step = self.point_spacing * max(scale, 0.5)
        gaps = step * np.exp(self.rng.normal(0, 0.25, int(length / step) + 2))
        distances = np.cumsum(gaps)
        distances = np.r_[0.0, distances[distances < length - 0.3 * step], length]
        amplitude = WOBBLE_AMPLITUDE * self.cap_height * scale * (0.5 + sloppiness)
        arc = distances / (self.cap_height * scale)
        offsets = np.zeros_like(distances)
        for frequency in (0.55, 1.3):
            offsets += amplitude * self.rng.normal(0, 0.7) * np.sin(2 * np.pi * frequency * arc + self.rng.uniform(0, 2 * np.pi))
        offsets -= offsets[0]                                          # start exactly where asked
        offsets += amplitude * self.rng.normal(0, 1.0) * np.sin(np.pi * distances / length)     # a slight bow
        return start + distances[:, None] * along + offsets[:, None] * across

    def draw_end_jitter(self, scale: float) -> float:
        return self.rng.normal(0.0, 0.015) * self.cap_height * scale * (0.5 + (1.0 - self.neatness))

    # -- nodes --
    def place_node(self, node, scale: float) -> Box:
        if isinstance(node, CharNode):
            return self.place_char(node.char, scale)
        if isinstance(node, GroupNode):
            return self.place_row(node.items, scale)
        if isinstance(node, FractionNode):
            return self.place_fraction(node, scale)
        if isinstance(node, RootNode):
            return self.place_root(node, scale)
        if isinstance(node, LineNode):
            return self.place_line(node, scale)
        if isinstance(node, SlashedFractionNode):
            return self.place_slashed_fraction(node, scale)
        if isinstance(node, ScriptNode):            # a script with no base: as if after an empty one
            return self.place_row([node], scale)
        raise TypeError(node)

    def place_row(self, items, scale: float) -> Box:
        row = RowCursor(Box())
        for node in items:
            if isinstance(node, SpaceNode):
                row.x += node.width * self.space_width * scale
                self.drift()
                row.previous = row.previous_script = None
            elif isinstance(node, ScriptNode):
                self._place_script(node, scale, row)
            else:
                box = self.place_node(node, scale)
                if box.is_empty():
                    continue
                box.move_by(row.x - box.measure_ink_box()[0], 0.0)
                row.box.add_box(box)
                row.previous = box.measure_ink_box()
                row.previous_script = None
                row.x = row.previous[2] + CHAR_GAP * scale
        return row.box

    def _place_script(self, node: ScriptNode, scale: float, row: RowCursor):
        """A superscript or subscript after the box placed last (or none)."""
        box = self.place_node(node.body, scale * SCRIPT_SCALE)
        if box.is_empty():
            return
        cap = self.cap_height * scale
        if node.kind == "super":
            base_top = row.previous[1] if row.previous else -cap
            y = min(-SUPERSCRIPT_RAISE * cap, base_top + 0.35 * cap)
        else:
            base_bottom = row.previous[3] if row.previous else 0.0
            y = max(SUBSCRIPT_DROP * cap, base_bottom - 0.2 * cap)
        # a sub after a super (or the reverse) on the same base stacks under it
        if row.previous_script is not None and row.previous_script[0] != node.kind:
            left = row.previous_script[1]
        else:
            left = (row.previous[2] if row.previous else row.x - CHAR_GAP * scale) + 0.5 * CHAR_GAP * scale
        box.move_by(left - box.measure_ink_box()[0], y)
        row.box.add_box(box)
        row.x = max(row.x, box.measure_ink_box()[2] + CHAR_GAP * scale)
        row.previous_script = (node.kind, left) if row.previous_script is None else None

    def place_fraction(self, node: FractionNode, scale: float) -> Box:
        part_scale = scale * FRACTION_SCALE
        numerator, denominator = self.place_node(node.numerator, part_scale), self.place_node(node.denominator, part_scale)
        numerator_left, _, numerator_right, numerator_bottom = numerator.measure_ink_box()
        denominator_left, denominator_top, denominator_right, _ = denominator.measure_ink_box()
        cap = self.cap_height * scale
        width = max(numerator_right - numerator_left, denominator_right - denominator_left) + 2 * FRACTION_OVERHANG * cap
        bar_y = -AXIS * cap
        numerator.move_by(width / 2 - (numerator_left + numerator_right) / 2, bar_y - FRACTION_GAP * cap - numerator_bottom)
        denominator.move_by(width / 2 - (denominator_left + denominator_right) / 2, bar_y + FRACTION_GAP * cap - denominator_top)
        bar = self.draw_hand_line((self.draw_end_jitter(scale), bar_y),
                                  (width + self.draw_end_jitter(scale), bar_y + self.draw_end_jitter(scale) * 0.5), scale)
        span = [min(a, b) if position < 2 else max(a, b)
                for position, (a, b) in enumerate(zip(numerator.measure_ink_box(), denominator.measure_ink_box()))]
        return Box().add_box(numerator).add_item(Item("bar:frac", [bar], span=span)).add_box(denominator)

    def place_root(self, node: RootNode, scale: float) -> Box:
        cap = self.cap_height * scale
        index = self.place_node(node.index, scale * ROOT_INDEX_SCALE) if node.index is not None else None
        check = self.get_char_strokes("√")
        radicand = self.place_node(node.body, scale)
        # an empty radicand still gets a short bar
        left, top, right, bottom = radicand.measure_ink_box() if not radicand.is_empty() else (0.0, -0.6 * cap, 0.3 * cap, 0.0)
        bar_y = min(top, -0.6 * cap) - ROOT_GAP * cap
        check, tip = self._fit_check_mark(check, (bar_y, max(bottom, 0.0) + 0.04 * cap), scale)
        check = [stroke + np.array([left - ROOT_CLEARANCE * cap, bar_y]) for stroke in check]
        tip_stroke, tip_point = tip
        end = (right + ROOT_PAD * cap + self.draw_end_jitter(scale), bar_y + self.draw_end_jitter(scale) * 0.5)
        bar = self.draw_hand_line(check[tip_stroke][tip_point], end, scale)
        # where the check ends at its top (it should), the bar goes on in the same pen stroke
        is_joined = tip_stroke == len(check) - 1 and tip_point == len(check[tip_stroke]) - 1
        placed = Box()
        if index is not None and not index.is_empty():
            # in the crook: right edge over the check's first point, bottom just above it
            first = check[0][0]
            _, _, index_right, index_bottom = index.measure_ink_box()
            index.move_by(first[0] + 0.05 * cap - index_right, first[1] - 0.06 * cap - index_bottom)
            placed.add_box(index)
        placed.add_item(Item("√", check))
        placed.add_item(Item("bar:root", [bar], is_joined=is_joined,
                             span=None if radicand.is_empty() else [left, top, right, bottom]))
        return placed.add_box(radicand)

    def _fit_check_mark(self, check, heights: tuple[float, float], scale: float):
        """The check mark stretched from its top (where the bar starts, at y = 0) to the
        radicand's bottom, heights = (bar y, bottom y); returns (strokes, (stroke, point) of the top)."""
        bar_y, bottom = heights
        check = [np.asarray(stroke, float) for stroke in check if len(stroke)]
        all_points = np.concatenate(check)
        tip = min(((stroke, point) for stroke, points in enumerate(check) for point in range(len(points))),
                  key=lambda position: check[position[0]][position[1], 1])
        tip_point = check[tip[0]][tip[1]]
        height = max(all_points[:, 1].max() - tip_point[1], 1e-6)
        y_scale = (bottom - bar_y) / height
        x_scale = math.sqrt(y_scale * scale) * self.size_drift
        return [np.stack([(stroke[:, 0] - tip_point[0]) * x_scale, (stroke[:, 1] - tip_point[1]) * y_scale], 1)
                for stroke in check], tip

    def place_line(self, node: LineNode, scale: float) -> Box:
        body = self.place_node(node.body, scale)
        if body.is_empty():
            return body
        cap = self.cap_height * scale
        left, top, right, bottom = body.measure_ink_box()
        y = top - OVERLINE_GAP * cap if node.kind == "over" else max(bottom, 0.0) + UNDERLINE_GAP * cap
        bar = self.draw_hand_line((left - OVERLINE_PAD * cap + self.draw_end_jitter(scale), y),
                                  (right + OVERLINE_PAD * cap + self.draw_end_jitter(scale), y + 0.5 * self.draw_end_jitter(scale)),
                                  scale)
        return body.add_item(Item("bar:" + node.kind, [bar], span=[left, top, right, bottom]))

    def place_slashed_fraction(self, node: SlashedFractionNode, scale: float) -> Box:
        numerator = self.place_node(GroupNode([CharNode(char) for char in node.numerator]), scale * 0.55)
        denominator = self.place_node(GroupNode([CharNode(char) for char in node.denominator]), scale * 0.55)
        slash = self.place_char("/", scale * 0.9)
        cap = self.cap_height * scale
        placed = Box()
        x = 0.0
        for box, y in ((numerator, -0.45 * cap), (slash, 0.0), (denominator, 0.0)):
            box.move_by(x - box.measure_ink_box()[0], y)
            placed.add_box(box)
            x = box.measure_ink_box()[2] + 0.3 * CHAR_GAP * scale
        return placed


@dataclass
class RowCursor:
    """Where a row is: its box so far, the next x, the ink box of the last box placed and the
    script attached to it ((kind, left) or None)."""
    box: Box
    x: float = 0.0
    previous: tuple | None = None
    previous_script: tuple | None = None


def list_asked_chars(tree: GroupNode, options: WriteOptions, is_composing: bool = False) -> list[str]:
    """The characters the source will be asked for, in the order layout asks for them."""
    asked: list[str] = []

    def record_char(char):
        asked.append(char)
        return [np.array([[0.0, -100.0], [100.0, 0.0]])]
    Layout(options, record_char, is_composing).place_node(tree, 1.0)
    return asked


def compose(text: str, options: WriteOptions, source=None) -> tuple[list[Item], dict]:
    """Lay out text; returns (items in drawing order, metrics). source: a character source (the
    backend's, get_source_for, if None)."""
    source = source or get_source_for(options)
    if options.style not in get_bank().writers:
        raise KeyError(f"unknown style {options.style!r}")
    tree = parse(text)
    is_composing = getattr(source, "is_composing", False)
    asked = list_asked_chars(tree, options, is_composing)
    request = SamplingRequest(options.style, options.seed, options.neatness, tag=text)
    glyphs = iter(source.write_glyphs(asked, request) if asked else [])
    layout = Layout(options, lambda char: next(glyphs), is_composing)
    box = layout.place_node(tree, 1.0)
    return box.items, {"cap_height": layout.cap_height, "x_height": layout.x_height, "source": source.name}


def time_items(items: list[Item], neatness: float) -> list[list[list[float]]]:
    """Strokes [[x, y, t], ...] in drawing order, timed with the glyph bank's speed model. An
    item that joins the one before (a root's bar) goes on in the same stroke, timed as one."""
    speed_model = get_bank().speed_model
    strokes: list[list] = []                  # [points, ends an item]
    for item in items:
        for position, stroke in enumerate(item.strokes):
            if not len(stroke):
                continue
            stroke = np.asarray(stroke, float)
            if position == 0 and item.is_joined and strokes:
                strokes[-1][0] = np.concatenate([strokes[-1][0], stroke[1:]])
            else:
                strokes.append([stroke, False])
        if strokes:
            strokes[-1][1] = True
    timed, start = [], 0.0
    for stroke, ends_item in strokes:
        times = time_stroke(stroke, speed_model) + start
        timed.append(np.concatenate([stroke, times[:, None]], 1).tolist())
        start = float(times[-1]) + (get_char_pause(neatness) if ends_item else LIFT_GAP)
    return timed


def write(text: str, options: WriteOptions = WriteOptions(backend="v2")) -> dict:
    """{strokes, baseline, x_height, cap_height, advance, ...}, the same shape as the glyph bank's
    write(), plus "items": [(label, strokes)] in drawing order."""
    items, metrics = compose(text, options)
    strokes = time_items(items, options.neatness)
    xs = [point[0] for stroke in strokes for point in stroke]
    return {"strokes": strokes, "baseline": 0.0, "x_height": metrics["x_height"], "cap_height": metrics["cap_height"],
            "advance": float(max(xs)) if xs else 0.0, "style": options.style,
            "model_version": f"{metrics['source']}+layout-v2",
            "items": [(item.label, [np.asarray(stroke).tolist() for stroke in item.strokes]) for item in items]}
