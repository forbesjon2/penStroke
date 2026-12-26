"""What the 2.x model writes, and what layout makes from it.

The model writes single glyphs: the writers' own characters and those the glyph bank builds
from their strokes (src/charset.py), less what layout composes from other glyphs:

* superscripts and subscripts (² ₓ ⁿ ...): the base character, smaller, raised or lowered;
* vulgar fractions (½ ¾ ...): small numerator, the writer's "/", small denominator;
* roots: the model's "√" is only the check mark; layout draws the bar over the radicand, and
  ∛ ∜ add a small index;
* accented letters (é Ñ ç ő ...): the model's base letter, and layout places the accents on
  its ink (get_accent_parts);
* characters drawn exactly like another (Greek Α Β Χ ..., ∑ ∏ ∆ µ ...): the model writes that
  one (WRITTEN_AS).

Rare Latin letters and signs are not in the 2.x set at all (REMOVED_CHARS): it can't write them.
Everything else in the set the model writes itself; nothing falls back to the glyph bank.
"""
from __future__ import annotations

import unicodedata

from src import charset as base
from src.glyphbank import symbols

# The radical's fixed part, in cap heights (x right, y down, baseline 0): a short lead-in tick,
# down to the baseline, up to the top. It ends at the top, where layout starts the bar.
CHECK_MARK = [(0.0, -0.42), (0.1, -0.5), (0.3, 0.05), (0.55, -1.05)]
ROOT_INDICES = {"√": None, "∛": "3", "∜": "4"}


def get_script_parts(char: str) -> tuple[str, str] | None:
    """('super' | 'sub', base character) for a Unicode superscript / subscript, else None."""
    decomposition = unicodedata.decomposition(char)
    for tag, kind in (("<super> ", "super"), ("<sub> ", "sub")):
        if decomposition.startswith(tag):
            parts = decomposition[len(tag):].split()
            if len(parts) == 1:
                return kind, chr(int(parts[0], 16))
    return None


def get_fraction_parts(char: str) -> tuple[str, str] | None:
    """(numerator, denominator) for a vulgar fraction such as ½, else None."""
    decomposition = unicodedata.decomposition(char)
    if not decomposition.startswith("<fraction> "):
        return None
    parts = [chr(int(code, 16)) for code in decomposition.split()[1:]]
    if "⁄" not in parts:
        return None
    slash = parts.index("⁄")
    return "".join(parts[:slash]), "".join(parts[slash + 1:])


# Drawn exactly like another character (the judge's look-alike groups agree, src/eval/recognizer.py),
# so layout asks the model for that one: the glyph bank's list (symbols.DRAWN_AS) less ℓ, which
# is a looped l, plus the math operators that are the Greek capital.
WRITTEN_AS = {**{char: drawn for char, drawn in symbols.DRAWN_AS.items() if char != "ℓ"},
              "∑": "Σ", "∏": "Π", "∆": "Δ", "µ": "μ", "∼": "~", "∣": "|", "⋅": "·", "∕": "/", "∖": "\\"}
COMBINING_MARKS = {**symbols.MARKS_ABOVE, **symbols.MARKS_BELOW, **symbols.MARKS_OVERLAID}


# Not in the 2.x set at all: Latin letters of other alphabets' orthographies that English,
# Spanish, French and German don't use (ł ð þ ĳ ŀ ı đ ħ ŋ ŧ ĸ ŉ ſ, and capitals), ℵ and ¤.
REMOVED_CHARS = frozenset("łŁðÐþÞĳĲŀĿıĐđĦħŊŋŦŧĸŉſℵ¤")


def is_removed(char: str) -> bool:
    """Does the 2.x line leave char out entirely (it, or the letter it is built on)?"""
    parts = get_accent_parts(char)
    return char in REMOVED_CHARS or (parts is not None and parts[0] in REMOVED_CHARS)


def get_accent_parts(char: str) -> tuple[str, str] | None:
    """(base letter, combining marks) for a letter with accents that layout places (é -> e + ´),
    else None. Takes a precomposed letter or a base followed by its combining marks."""
    decomposed = unicodedata.normalize("NFD", char)
    if len(decomposed) < 2 or not decomposed[0].isalpha() or not all(mark in COMBINING_MARKS for mark in decomposed[1:]):
        return None
    return decomposed[0], decomposed[1:]


def is_composed_by_layout(char: str) -> bool:
    return (get_script_parts(char) is not None or get_fraction_parts(char) is not None or char in ("∛", "∜")
            or char in WRITTEN_AS or get_accent_parts(char) is not None)


# In the model's vocabulary, but layout puts them together from the model's parts: √ gets its bar,
# ÷ is the model's "−" with its "." above and below, and × its letter "x" on the math axis, as
# the glyph bank builds them (v2.3 saw only built × and ÷, and often wrote ÷'s dots as squiggles
# and × as a λ).
ASSEMBLED_BY_LAYOUT = frozenset("√÷×")


def is_assembled_by_layout(char: str) -> bool:
    return char in ASSEMBLED_BY_LAYOUT


def list_model_chars() -> list[str]:
    """The model's vocabulary (before dropping what no train writer can write)."""
    return [char for char in base.list_all_chars() if not is_composed_by_layout(char) and not is_removed(char)]


def get_group(char: str) -> str:
    """The src/charset.py group the character is in ("core" if none)."""
    return base.get_group_of(char) or "core"


# share of training characters per group (src/charset.py's, less sup/sub, which layout makes)
GROUP_SHARES = {group: share for group, (_, share) in base.GROUPS.items() if group != "supsub"}
