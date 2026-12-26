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

from src.pipeline.normalize import RawSample

WORD_PATTERN = re.compile(r"^WORD (\S+) (\S+)\s*$")
STROKE_COUNT_PATTERN = re.compile(r"^NUMSTROKES (\d+)\s*$")
POINTS_PATTERN = re.compile(r"^POINTS (\d+) # (.*)$")


def parse_points_line(match: re.Match, sample: RawSample) -> list[tuple[int, int]]:
    """One stroke's (x, y) points from a POINTS line (UJI writes one per stroke, in order)."""
    count = int(match.group(1))
    values = [int(value) for value in match.group(2).split()]
    if len(values) != 2 * count:
        raise ValueError(f"bad POINTS line for {sample.char} {sample.writer}: {count} points, {len(values)//2} coords")
    return list(zip(values[0::2], values[1::2]))


def parse_uji(path: str) -> list[RawSample]:
    """Parse ujipenchars2.txt into RawSamples."""
    samples: list[RawSample] = []
    current: RawSample | None = None
    strokes_left = 0
    with open(path, encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            match = WORD_PATTERN.match(line)
            if match:
                char, session = match.group(1), match.group(2)
                writer, _, repetition = session.rpartition("-")
                current = RawSample(char=char, writer=writer, repetition=repetition)
                samples.append(current)
                strokes_left = 0
                continue
            match = STROKE_COUNT_PATTERN.match(line)
            if match and current is not None:
                strokes_left = int(match.group(1))
                current.strokes = []
                continue
            match = POINTS_PATTERN.match(line)
            if match and current is not None and strokes_left > 0:
                current.strokes.append(parse_points_line(match, current))
                strokes_left -= 1
    # sanity: every sample fully parsed
    for sample in samples:
        if not sample.strokes or sample.count_points() == 0:
            raise ValueError(f"empty sample: {sample.char} {sample.writer}-{sample.repetition}")
    return samples
