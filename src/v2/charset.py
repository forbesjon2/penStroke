"""What the 2.x model writes, and what layout makes from it.

The model writes single glyphs: the writers' own characters and those the glyph bank builds
from their strokes (src/charset.py), less what layout composes from other glyphs:

* superscripts and subscripts (² ₓ ⁿ ...): the base character, smaller, raised or lowered;
* vulgar fractions (½ ¾ ...): small numerator, the writer's "/", small denominator;
* roots: the model's "√" is only the check mark; layout draws the bar over the radicand, and
  ∛ ∜ add a small index;
* accented letters (é Ñ ç ő ...): the model's base letter, and layout places the accents on
  its ink (accent_parts);
* characters drawn exactly like another (Greek Α Β Χ ..., ∑ ∏ ∆ µ ...): the model writes that
  one (WRITTEN_AS).

Rare Latin letters and signs are not in the 2.x set at all (REMOVED): it can't write them.
Everything else in the set the model writes itself; nothing falls back to the glyph bank.
"""
from __future__ import annotations

import unicodedata

from src import charset as base
from src.glyphbank import symbols

# The radical's fixed part, in cap heights (x right, y down, baseline 0): a short lead-in tick,
# down to the baseline, up to the top. It ends at the top, where layout starts the bar.
CHECK = [(0.0, -0.42), (0.1, -0.5), (0.3, 0.05), (0.55, -1.05)]
ROOTS = {"√": None, "∛": "3", "∜": "4"}


def script_of(ch: str) -> tuple[str, str] | None:
    """('super' | 'sub', base character) for a Unicode superscript / subscript, else None."""
    d = unicodedata.decomposition(ch)
    for tag, kind in (("<super> ", "super"), ("<sub> ", "sub")):
        if d.startswith(tag):
            parts = d[len(tag):].split()
            if len(parts) == 1:
                return kind, chr(int(parts[0], 16))
    return None


def fraction_of(ch: str) -> tuple[str, str] | None:
    """(numerator, denominator) for a vulgar fraction such as ½, else None."""
    d = unicodedata.decomposition(ch)
    if not d.startswith("<fraction> "):
        return None
    parts = [chr(int(h, 16)) for h in d.split()[1:]]
    if "⁄" not in parts:
        return None
    i = parts.index("⁄")
    return "".join(parts[:i]), "".join(parts[i + 1:])


# Drawn exactly like another character (the judge's look-alike groups agree, src/eval/recognizer.py),
# so layout asks the model for that one: the glyph bank's list (symbols.SAME_AS) less ℓ, which
# is a looped l, plus the math operators that are the Greek capital.
WRITTEN_AS = {**{k: v for k, v in symbols.SAME_AS.items() if k != "ℓ"},
              "∑": "Σ", "∏": "Π", "∆": "Δ", "µ": "μ", "∼": "~", "∣": "|", "⋅": "·", "∕": "/", "∖": "\\"}
MARKS = {**symbols.ABOVE, **symbols.BELOW, **symbols.OVERLAY}


# Not in the 2.x set at all: Latin letters of other alphabets' orthographies that English,
# Spanish, French and German don't use (ł ð þ ĳ ŀ ı đ ħ ŋ ŧ ĸ ŉ ſ, and capitals), ℵ and ¤.
REMOVED = frozenset("łŁðÐþÞĳĲŀĿıĐđĦħŊŋŦŧĸŉſℵ¤")


def removed(ch: str) -> bool:
    """Whether the 2.x line doesn't write ch at all (nor a letter built on it)."""
    parts = accent_parts(ch)
    return ch in REMOVED or (parts is not None and parts[0] in REMOVED)


def accent_parts(ch: str) -> tuple[str, str] | None:
    """(base letter, combining marks) for a letter with accents that layout places (é -> e + ´),
    else None. Takes a precomposed letter or a base followed by its combining marks."""
    d = unicodedata.normalize("NFD", ch)
    if len(d) < 2 or not d[0].isalpha() or not all(m in MARKS for m in d[1:]):
        return None
    return d[0], d[1:]


def composed_by_layout(ch: str) -> bool:
    return (script_of(ch) is not None or fraction_of(ch) is not None or ch in ("∛", "∜")
            or ch in WRITTEN_AS or accent_parts(ch) is not None)


def model_chars() -> list[str]:
    """The model's vocabulary (before dropping what no train writer can write)."""
    return [c for c in base.all_chars() if not composed_by_layout(c) and not removed(c)]


def group_of(ch: str) -> str:
    for g, (chars, _) in base.GROUPS.items():
        if ch in chars:
            return g
    return "core"


# share of training characters per group (src/charset.py's, less sup/sub, which layout makes)
SHARES = {g: share for g, (_, share) in base.GROUPS.items() if g != "supsub"}
