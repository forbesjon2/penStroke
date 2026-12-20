"""The full character set, in groups: the core set the writers wrote themselves (digits, a-z,
A-Z, punctuation) plus the characters the glyph bank builds (superscripts, subscripts, accented
letters, math symbols, Greek).

The recognizers' classes are all_chars(); the 2.x set (src/v2/charset.py) is this set less
what layout composes. The built characters (src/glyphbank/symbols.py) are compositions of each
writer's own strokes, so "x² ≤ π" is still that writer's hand. A group's share is how often its
characters are drawn in training: the core letters and digits stay the majority.
"""
from __future__ import annotations

from src.glyphbank.bank import SUPPORTED

ASCII_EXTRA = "#&*+/=[\\]^_`{|}~<>"
MATH = ("−∓≠≈≡∼≃≅∝≤≥≪≫→←↔⇒⇐⇔↦↑↓∞√∛∑∏∫∬∮∂∇∆∈∉∋⊂⊃⊆⊇∪∩∀∃∄∅¬∧∨∠⊥∥∣∘⋅∙⊕⊗⊙∴∵⋯⋮′″"
        "⌊⌋⌈⌉⟨⟩ℝℕℤℚℂℓℏℵ△□½⅓⅔¼¾⅛×÷±°·")
SUPSUB = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜᵢⱼ"
GREEK = "".join(chr(c) for c in range(0x391, 0x3AA) if c != 0x3A2) + \
        "".join(chr(c) for c in range(0x3B1, 0x3CA) if c != 0x3C2) + "ϑϕϵ"
LATIN = ("".join(chr(c) for c in range(0xA1, 0x100) if chr(c) not in MATH + SUPSUB and c != 0xAD)
         + "€‚ƒ„…†‡ˆ‰Š‹ŒŽ‘’“”•–—˜™š›œžŸ"
         + "".join(chr(c) for c in range(0x100, 0x180)))

# group -> (characters, share of training characters)
GROUPS = {
    "core": ("".join(sorted(SUPPORTED)), 0.55),
    "math": (ASCII_EXTRA + MATH, 0.17),
    "supsub": (SUPSUB, 0.10),
    "greek": (GREEK, 0.08),
    "latin": (LATIN, 0.10),
}


def all_chars() -> list[str]:
    """Every character in some group, in a fixed order (the vocabulary, before filtering)."""
    out: list[str] = []
    for chars, _ in GROUPS.values():
        out += [c for c in chars if c not in out]
    return sorted(out)


def writer_pools(bank, writer: str) -> dict[str, list[str]]:
    """For one writer, the characters of each group they can write (own sample or built)."""
    own = {ch for (w, ch) in bank.index if w == writer}
    pools: dict[str, list[str]] = {}
    for g, (chars, _) in GROUPS.items():
        ok = []
        for c in dict.fromkeys(chars):
            if c in own:
                ok.append(c)
                continue
            try:
                bank._build(writer, c, 0, 0, 0.5, 1.0)
                ok.append(c)
            except KeyError:
                pass
        if ok:
            pools[g] = ok
    return pools
