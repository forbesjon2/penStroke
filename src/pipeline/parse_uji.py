"""Parser for UJI Pen Characters v2 (CC BY 4.0).

Format (ujipenchars2.txt, UTF-8):
  // comment lines
  WORD <char> <session_id>        session_id = <split>_UJI_W<nn>-<rep>
  NUMSTROKES <n>
  POINTS <n> # x1 y1 x2 y2 ...   (ink units, 100/mm, y grows downwards)

No timestamps: timing is synthesised later by the speed model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

SOURCE = "uji-pen-characters-v2"

_WORD_RE = re.compile(r"^WORD (\S+) (\S+)\s*$")
_NUMSTROKES_RE = re.compile(r"^NUMSTROKES (\d+)\s*$")
_POINTS_RE = re.compile(r"^POINTS (\d+) # (.*)$")


@dataclass
class RawSample:
    char: str
    writer: str            # e.g. trn_UJI_W01
    rep: str               # "01" / "02"
    strokes: list = field(default_factory=list)  # list of list[(x, y)]

    @property
    def n_points(self) -> int:
        return sum(len(s) for s in self.strokes)


def parse_uji(path: str) -> list[RawSample]:
    """Parse ujipenchars2.txt into RawSamples."""
    samples: list[RawSample] = []
    cur: RawSample | None = None
    pending_strokes = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            m = _WORD_RE.match(line)
            if m:
                char, session = m.group(1), m.group(2)
                writer, _, rep = session.rpartition("-")
                cur = RawSample(char=char, writer=writer, rep=rep)
                samples.append(cur)
                pending_strokes = 0
                continue
            m = _NUMSTROKES_RE.match(line)
            if m and cur is not None:
                pending_strokes = int(m.group(1))
                cur.strokes = []
                continue
            m = _POINTS_RE.match(line)
            if m and cur is not None and pending_strokes > 0:
                n = int(m.group(1))
                vals = [int(v) for v in m.group(2).split()]
                if len(vals) != 2 * n:
                    raise ValueError(f"bad POINTS line for {cur.char} {cur.writer}: {n} points, {len(vals)//2} coords")
                # one POINTS line per stroke; split evenly is wrong in general,
                # but UJI writes one POINTS line per stroke in order.
                cur.strokes.append(list(zip(vals[0::2], vals[1::2])))
                pending_strokes -= 1
                continue
    # sanity: every sample fully parsed
    for s in samples:
        if not s.strokes or s.n_points == 0:
            raise ValueError(f"empty sample: {s.char} {s.writer}-{s.rep}")
    return samples

