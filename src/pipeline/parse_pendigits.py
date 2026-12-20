"""Parser for Pendigits (pendigits-orig, UNIPEN dialect, CC BY 4.0).

Format (pendigits-orig.tra.Z / .tes.Z, decompressed):
  .SEGMENT DIGIT <sample_id> ? "<digit>"   <- quoted token is the digit label
  .COMMENT <digit> <writer> <index>        <- writer id, and the sample's index for that writer
  .DT 100                                 <- fixed 100 ms sampling interval
  .PEN_DOWN / .PEN_UP markers, then "x y" lines

Samples are in random order, not grouped by writer. The writer id comes from
the .COMMENT line: 1-30 in .tra.Z, 1-14 in .tes.Z. The two files hold
different people (44 writers in all, pendigits-orig.names), and the .tes ids
start again at 1, so the id is prefixed with the file: PD_tra_W12, PD_tes_W03.

Tablet coordinates: y grows UPWARDS (verified: first point of digits 7/2/4
lies near ymax in >98% of samples). The normaliser flips y.
"""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field

SOURCE = "pendigits-orig"
DT_SECONDS = 0.1  # .DT 100 -> 100 ms per point

_SEG_RE = re.compile(r'^\.SEGMENT\s+DIGIT\s+(\S+)\s+\?\s+"(\d)"\s*$')
_COMMENT_RE = re.compile(r'^\.COMMENT\s+(\d)\s+(\d+)\s+(\d+)\s*$')


def _file_tag(path: str) -> str:
    """'tra' or 'tes': writer ids restart at 1 in each file."""
    for tag in ("tra", "tes"):
        if f".{tag}" in path:
            return tag
    raise ValueError(f"cannot tell whether {path!r} is the .tra or the .tes file")


@dataclass
class RawSample:
    char: str
    writer: str
    rep: str
    strokes: list = field(default_factory=list)  # list[(x, y)], y-up

    @property
    def n_points(self) -> int:
        return sum(len(s) for s in self.strokes)


def _decompress(path: str) -> str:
    if path.endswith(".Z"):
        out = subprocess.run(["uncompress", "-c", path], capture_output=True, check=True)
        return out.stdout.decode("latin-1")
    with open(path, encoding="latin-1") as fh:
        return fh.read()


def parse_pendigits(paths: list[str]) -> list[RawSample]:
    """Parse one or more pendigits-orig files. Writer ids come from each sample's .COMMENT line."""
    samples: list[RawSample] = []
    for path in paths:
        tag = _file_tag(path)
        text = _decompress(path)
        cur: RawSample | None = None
        stroke: list[tuple[float, float]] = []
        for line in text.splitlines():
            m = _SEG_RE.match(line)
            if m:
                if cur is not None and stroke:
                    cur.strokes.append(stroke)
                cur = RawSample(char=m.group(2), writer="", rep="")
                samples.append(cur)
                stroke = []
                continue
            if cur is None:
                continue
            c = _COMMENT_RE.match(line)
            if c and not cur.writer:
                if c.group(1) != cur.char:
                    raise ValueError(f"{path}: .COMMENT digit {c.group(1)} under a {cur.char!r} segment")
                cur.writer = f"PD_{tag}_W{int(c.group(2)):02d}"
                cur.rep = f"{int(c.group(3)):03d}"
                continue
            if line.startswith(".PEN"):
                if stroke:
                    cur.strokes.append(stroke)
                    stroke = []
                continue
            if line.startswith("."):
                continue
            if line.strip():
                x, y = map(float, line.split())
                stroke.append((x, y))
        if cur is not None and stroke:
            cur.strokes.append(stroke)
    missing = [s for s in samples if not s.writer]
    if missing:
        raise ValueError(f"{len(missing)} pendigits samples have no .COMMENT writer id")
    samples = [s for s in samples if s.strokes]
    return samples
