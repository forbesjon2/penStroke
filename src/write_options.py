"""How to write a run of text: the options src/hws.write and every backend take."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WriteOptions:
    """style: the writer to write as (a writer id of the data, such as "trn_UJI_W01").
    seed: varies the output; the same text, options and version always give the same strokes.
    neatness: 0 (sloppy) to 1 (neat).
    x_height_ratio: scale lowercase letters to this x-height over digit height (about 0.6 in
    running handwriting); None keeps the isolated samples' own sizes.
    backend: "glyphbank" (no ML: the writers' own samples), "v2" (the character model writes each
    character and v2 layout places them; takes the LaTeX subset src/v2/layout.py lists) or
    "v2-glyphbank" (the glyph bank's characters placed by v2 layout).
    checkpoint: for "v2", the model file to write with (a quantized copy such as
    results/checkpoints/hws-v2.3-small-int4-final.safetensors); None: the newest full model."""
    style: str = "trn_UJI_W01"
    seed: int = 0
    neatness: float = 0.5
    x_height_ratio: float | None = None
    backend: str = "glyphbank"
    checkpoint: str | None = None
