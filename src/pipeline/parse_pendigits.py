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
lies near ymax in >98% of samples). The parser flips y, so samples come out y down like
the other sources'.
"""
from __future__ import annotations

import re
import subprocess

from src.pipeline.normalize import RawSample

SECONDS_PER_POINT = 0.1  # .DT 100 -> 100 ms per point

SEGMENT_PATTERN = re.compile(r'^\.SEGMENT\s+DIGIT\s+(\S+)\s+\?\s+"(\d)"\s*$')
COMMENT_PATTERN = re.compile(r'^\.COMMENT\s+(\d)\s+(\d+)\s+(\d+)\s*$')


def get_file_tag(path: str) -> str:
    """'tra' or 'tes': writer ids restart at 1 in each file."""
    for tag in ("tra", "tes"):
        if f".{tag}" in path:
            return tag
    raise ValueError(f"cannot tell whether {path!r} is the .tra or the .tes file")


def read_text(path: str) -> str:
    """The file's text, uncompressed (.Z) where it is compressed."""
    if path.endswith(".Z"):
        completed = subprocess.run(["uncompress", "-c", path], capture_output=True, check=True)
        return completed.stdout.decode("latin-1")
    with open(path, encoding="latin-1") as file:
        return file.read()


def parse_file(path: str) -> list[RawSample]:
    """One pendigits-orig file's samples, y flipped to point down."""
    tag = get_file_tag(path)
    samples: list[RawSample] = []
    current: RawSample | None = None
    stroke: list[tuple[float, float]] = []
    for line in read_text(path).splitlines():
        match = SEGMENT_PATTERN.match(line)
        if match:
            if current is not None and stroke:
                current.strokes.append(stroke)
            current = RawSample(char=match.group(2), writer="", repetition="", seconds_per_point=SECONDS_PER_POINT)
            samples.append(current)
            stroke = []
            continue
        if current is None:
            continue
        comment = COMMENT_PATTERN.match(line)
        if comment and not current.writer:
            if comment.group(1) != current.char:
                raise ValueError(f"{path}: .COMMENT digit {comment.group(1)} under a {current.char!r} segment")
            current.writer = f"PD_{tag}_W{int(comment.group(2)):02d}"
            current.repetition = f"{int(comment.group(3)):03d}"
            continue
        if line.startswith(".PEN"):
            if stroke:
                current.strokes.append(stroke)
                stroke = []
            continue
        if line.startswith("."):
            continue
        if line.strip():
            x, y = map(float, line.split())
            stroke.append((x, -y))
    if current is not None and stroke:
        current.strokes.append(stroke)
    return samples


def parse_pendigits(paths: list[str]) -> list[RawSample]:
    """Parse one or more pendigits-orig files. Writer ids come from each sample's .COMMENT line."""
    samples = [sample for path in paths for sample in parse_file(path)]
    missing = [sample for sample in samples if not sample.writer]
    if missing:
        raise ValueError(f"{len(missing)} pendigits samples have no .COMMENT writer id")
    return [sample for sample in samples if sample.strokes]
