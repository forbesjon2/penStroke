"""Vendor the few Hershey single-stroke glyphs the symbol writer needs.

Greek letters and math symbols that no writer in the dataset wrote, and that can
not be built from the writer's own strokes (sum, integral, partial, nabla, set
symbols, Greek lowercase), start from a Hershey single-stroke design; at write
time they get the writer's size and slant plus smooth noise (glyphbank/symbols.py).

    python -m src.pipeline.vendor_hershey /path/to/site-packages
        # needs the HersheyFonts package (pip install Hershey-Fonts) on that path

Writes data/symbols/hershey.json: {char: {"font", "code", "strokes"}} with each
stroke a list of [x, y], y down, baseline 0, cap height 1, ink left edge at x=0.

Hershey acknowledgement (required with the font data, see CREDITS.md):
  The Hershey Fonts were originally created by Dr. A. V. Hershey while working at
  the U. S. National Bureau of Standards.
  The format of the Font data in this distribution was originally created by
  James Hurt, Cognition, Inc., 900 Technology Park Drive, Billerica, MA 01821.
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "data", "symbols", "hershey.json")

# unicode char -> (Hershey font, ASCII code that font maps the glyph to)
GLYPHS = {
    # Greek (the 'greek' font uses the Symbol-font letter mapping)
    "Γ": ("greek", "G"), "Δ": ("greek", "D"), "∆": ("greek", "D"), "Λ": ("greek", "L"),
    "Ξ": ("greek", "X"), "Π": ("greek", "P"), "∏": ("greek", "P"), "Σ": ("greek", "S"),
    "∑": ("greek", "S"), "Φ": ("greek", "F"), "Ψ": ("greek", "Y"), "Ω": ("greek", "W"),
    "ϒ": ("greek", "U"), "Θ": ("greek", "Q"),   # (the ohm sign is Ω after NFC, as all input is)
    "α": ("greek", "a"), "β": ("greek", "b"), "γ": ("greek", "g"), "δ": ("greek", "d"),
    "ε": ("greek", "e"), "ϵ": ("greek", "e"), "ζ": ("greek", "z"), "η": ("greek", "h"),
    "ϑ": ("greek", "q"), "ι": ("greek", "i"), "κ": ("greek", "k"), "λ": ("greek", "l"),
    "μ": ("greek", "m"), "µ": ("greek", "m"), "ν": ("greek", "n"), "ξ": ("greek", "x"),
    "π": ("greek", "p"), "ρ": ("greek", "r"), "σ": ("greek", "s"), "τ": ("greek", "t"),
    "υ": ("greek", "u"), "φ": ("greek", "f"), "ϕ": ("greek", "f"), "χ": ("greek", "c"),
    "ψ": ("greek", "y"), "ω": ("greek", "w"), "ß": ("greek", "b"),
    # math
    "∫": ("mathlow", "p"), "∂": ("mathlow", "m"), "∇": ("mathlow", "n"), "∈": ("mathlow", "h"),
    "⊂": ("mathlow", "d"), "∪": ("mathlow", "e"), "⊃": ("mathlow", "f"), "∩": ("mathlow", "g"),
    "∝": ("mathlow", "^"), "ℵ": ("mathlow", "w"),
    # ASCII and Latin-1 punctuation no writer wrote
    "&": ("rowmans", "&"), "{": ("rowmans", "{"), "}": ("rowmans", "}"), "§": ("symbolic", "i"),
}


def main(site_packages: str) -> None:
    sys.path.insert(0, site_packages)
    from HersheyFonts import HersheyFonts

    fonts: dict[str, HersheyFonts] = {}
    out = {}
    for ch, (font, code) in GLYPHS.items():
        if font not in fonts:
            fonts[font] = HersheyFonts()
            fonts[font].load_default_font(font)
        g = next(iter(fonts[font].glyphs_for_text(code)))
        base, cap = g.base_line, g.cap_line           # Hershey: y down, cap above base
        h = float(base - cap)
        strokes = [[[float(x), float(y)] for x, y in s] for s in g.strokes if len(s) >= 1]
        xs = [p[0] for s in strokes for p in s]
        x0 = min(xs)
        out[ch] = {
            "font": font, "code": code,
            "strokes": [[[round((x - x0) / h, 4), round((y - base) / h, 4)] for x, y in s] for s in strokes],
        }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump({
            "acknowledgement": "The Hershey Fonts were originally created by Dr. A. V. Hershey while "
                               "working at the U. S. National Bureau of Standards. The format of the "
                               "Font data in this distribution was originally created by James Hurt, "
                               "Cognition, Inc., 900 Technology Park Drive, Billerica, MA 01821.",
            "units": "y down, baseline 0, cap height 1, ink left edge at x=0",
            "glyphs": out,
        }, f, ensure_ascii=False, indent=0)
    print(f"wrote {len(out)} glyphs to {OUT}")


if __name__ == "__main__":
    main(sys.argv[1])
