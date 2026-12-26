"""Top-level library facade: write().

    from src.hws import write
    out = write("2x", style="trn_UJI_W01", seed=0, neatness=0.5)
    # out["strokes"]: [[[x, y, t], ...], ...]  t in seconds from run start
"""
from __future__ import annotations

from src.glyphbank.bank import SUPPORTED, get_bank


def write(text: str, style: str = "trn_UJI_W01", seed: int = 0,
          neatness: float = 0.5, backend: str = "glyphbank",
          x_height_ratio: float | None = None, checkpoint: str | None = None) -> dict:
    r"""Generate pen strokes for a run of text.

    Deterministic for a given (text, style, seed, neatness) and backend version.
    Backends:
      "glyphbank" (default): no ML: the writers' own samples.
      "v2": line 2.x (src/v2): the character model writes each character, v2 layout places
            them and draws fraction bars, root bars and overlines; takes the LaTeX subset
            src/v2/layout.py lists (\frac, \sqrt, ^, _, \overline, ...).
      "v2-glyphbank": the glyph bank's characters placed by v2 layout (same input as "v2").
    x_height_ratio: scale lowercase letters to this x-height over digit height (about 0.6 in
    running handwriting); None keeps the isolated samples' own sizes.
    checkpoint: for "v2", the model file to write with (a quantized copy such as
    results/checkpoints/hws-v2.3-small-int4-final.safetensors); None: the newest full model.
    """
    if backend == "glyphbank":
        return get_bank().write(text, style=style, seed=seed, neatness=neatness,
                                x_height_ratio=x_height_ratio)
    if backend in ("v2", "v2-glyphbank"):
        from src.v2.layout import write as v2_write
        return v2_write(text, style=style, seed=seed, neatness=neatness, x_height_ratio=x_height_ratio,
                        source="model" if backend == "v2" else "glyphbank", checkpoint=checkpoint)
    raise ValueError(f"unknown backend {backend!r}")


__all__ = ["SUPPORTED", "write"]