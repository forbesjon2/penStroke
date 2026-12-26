"""The full character set, in groups: the core set the writers wrote themselves (digits, a-z,
A-Z, punctuation) plus the characters the glyph bank builds (superscripts, subscripts, accented
letters, math symbols, Greek).

The recognizers' classes are list_all_chars(); the 2.x set (src/v2/charset.py) is this set less
what layout composes. The built characters (src/glyphbank/symbols.py) are compositions of each
writer's own strokes, so "x² ≤ π" is still that writer's hand. A group's share is how often its
characters are drawn in training: the core letters and digits stay the majority.
"""
from __future__ import annotations

from src.glyphbank.bank import CORE_CHARS

ASCII_SYMBOLS = "#&*+/=[\\]^_`{|}~<>"
MATH_SYMBOLS = ("−∓≠≈≡∼≃≅∝≤≥≪≫→←↔⇒⇐⇔↦↑↓∞√∛∑∏∫∬∮∂∇∆∈∉∋⊂⊃⊆⊇∪∩∀∃∄∅¬∧∨∠⊥∥∣∘⋅∙⊕⊗⊙∴∵⋯⋮′″"
                "⌊⌋⌈⌉⟨⟩ℝℕℤℚℂℓℏℵ△□½⅓⅔¼¾⅛×÷±°·")
SCRIPT_CHARS = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜᵢⱼ"
GREEK_LETTERS = ("".join(chr(code) for code in range(0x391, 0x3AA) if code != 0x3A2)
                 + "".join(chr(code) for code in range(0x3B1, 0x3CA) if code != 0x3C2) + "ϑϕϵ")
LATIN_EXTENDED = ("".join(chr(code) for code in range(0xA1, 0x100)
                          if chr(code) not in MATH_SYMBOLS + SCRIPT_CHARS and code != 0xAD)
                  + "€‚ƒ„…†‡ˆ‰Š‹ŒŽ‘’“”•–—˜™š›œžŸ"
                  + "".join(chr(code) for code in range(0x100, 0x180)))

# group -> (characters, share of training characters); the group names are stored in results files
GROUPS = {
    "core": ("".join(sorted(CORE_CHARS)), 0.55),
    "math": (ASCII_SYMBOLS + MATH_SYMBOLS, 0.17),
    "supsub": (SCRIPT_CHARS, 0.10),
    "greek": (GREEK_LETTERS, 0.08),
    "latin": (LATIN_EXTENDED, 0.10),
}


def list_all_chars() -> list[str]:
    """Every character in some group, sorted (the vocabulary, before filtering).

    Š Œ Ž š œ ž Ÿ are listed twice in LATIN_EXTENDED (Windows-1252 and Latin Extended-A) and
    appear twice here: the released readers' class lists (520 entries, 513 characters) were made
    this way, so the list stays as it is."""
    chars: list[str] = []
    for group_chars, _ in GROUPS.values():
        chars += [char for char in group_chars if char not in chars]
    return sorted(chars)


def get_group_of(char: str) -> str | None:
    """The first group the character is in, or None."""
    for group, (chars, _) in GROUPS.items():
        if char in chars:
            return group
    return None


def get_writable_chars_by_group(bank, writer: str) -> dict[str, list[str]]:
    """For one writer, the characters of each group they can write (own sample or built);
    groups with none are left out."""
    own_chars = bank.list_own_chars(writer)
    writable_by_group: dict[str, list[str]] = {}
    for group, (chars, _) in GROUPS.items():
        writable = [char for char in dict.fromkeys(chars)
                    if char in own_chars or bank.can_build_symbol(writer, char)]
        if writable:
            writable_by_group[group] = writable
    return writable_by_group
