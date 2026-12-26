"""Top-level library facade: write().

    from src.hws import WriteOptions, write
    out = write("2x", WriteOptions(style="trn_UJI_W01", seed=0, neatness=0.5))
    # out["strokes"]: [[[x, y, t], ...], ...]  t in seconds from run start
"""
from __future__ import annotations

from src.glyphbank.bank import CORE_CHARS
from src.write_options import WriteOptions

BACKENDS = ("glyphbank", "v2", "v2-glyphbank")


def write(text: str, options: WriteOptions = WriteOptions()) -> dict:
    r"""Pen strokes for a run of text, deterministic for a given text, options and backend
    version. See WriteOptions for the backends: "v2" and "v2-glyphbank" take the LaTeX subset
    src/v2/layout.py lists (\frac, \sqrt, ^, _, \overline, ...)."""
    if options.backend == "glyphbank":
        from src.glyphbank.compositor import get_compositor
        return get_compositor().write(text, options)
    if options.backend in BACKENDS:
        from src.v2.layout import write as write_with_layout
        return write_with_layout(text, options)
    raise ValueError(f"unknown backend {options.backend!r}")


__all__ = ["CORE_CHARS", "WriteOptions", "write"]
