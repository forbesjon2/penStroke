"""The glyph bank's line compositor: a run of text written from a GlyphBank, one character after
another on a line with a fixed gap, the baseline and size drifting slightly from one to the next.
Each character is one of the writer's own samples (repetitions alternated, slightly augmented) or,
for one they never wrote, built from their strokes by symbols.py."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.glyphbank import symbols
from src.glyphbank.bank import GlyphBank, StyleMetrics, get_bank
from src.pipeline.normalize import time_stroke
from src.seeds import make_rng
from src.strokes import augment_points, join_strokes
from src.write_options import WriteOptions

# hand-tuned constants (no open line data exists to fit them)
SPACE_WIDTH_FACTOR = 0.55     # space advance, relative to median digit width
CHAR_GAP = 18.0               # font units between characters
LIFT_GAP = 0.06               # s pen-lift pause between strokes within a char
BASELINE_DRIFT = 2.0          # font units sigma per character random walk
SIZE_DRIFT = 0.015            # relative sigma per character
MODEL_VERSION = "glyphbank-v1.1"


@dataclass(frozen=True)
class Drift:
    """How far the line has wandered by this character: baseline shift (font units, y down) and
    size factor."""
    baseline_shift: float = 0.0
    size_factor: float = 1.0


@dataclass(frozen=True)
class TimedChar:
    """One written character: (n, 2) points, their stroke numbers and times (s from its start)."""
    points: np.ndarray
    stroke_ids: np.ndarray
    times: np.ndarray


@dataclass(frozen=True)
class ComposedLine:
    """strokes: every stroke of the run as [[x, y, t], ...] lists; char_strokes: one entry per
    non-space character, (char, its strokes as (k, 3) arrays), for exact per-character checks;
    metrics: the writer's metrics, x-height after lowercase scaling."""
    strokes: list
    char_strokes: list[tuple[str, list[np.ndarray]]]
    metrics: StyleMetrics


class LineCompositor:
    """Writes runs of text from one GlyphBank."""

    def __init__(self, bank: GlyphBank):
        self.bank = bank

    def write(self, text: str, options: WriteOptions = WriteOptions()) -> dict:
        """{strokes, baseline, x_height, cap_height, advance, style, model_version} for the text.
        Raises KeyError for an unknown style and ValueError for a character it can't write."""
        if options.style not in self.bank.writers:
            raise KeyError(f"unknown style {options.style!r}; known: {self.bank.writers[:5]}... "
                           f"({len(self.bank.writers)} writers)")
        try:
            line = self.compose(text, options)
        except KeyError as error:
            raise ValueError(f"cannot write {text!r} in style {options.style!r}: {error.args[0]}") from None
        return {"strokes": line.strokes, "baseline": 0.0, "x_height": line.metrics.x_height,
                "cap_height": line.metrics.cap_height, "advance": float(measure_advance(line.strokes)),
                "style": options.style, "model_version": MODEL_VERSION}

    def compose(self, text: str, options: WriteOptions) -> ComposedLine:
        """The run laid out on one line. The samples are isolated characters, each written in its
        own box, so lowercase letters come out nearly as tall as digits: given
        options.x_height_ratio, lowercase letters are scaled about the baseline so the writer's
        median x-height lands there."""
        metrics = self.bank.measure_style(options.style)
        lowercase_scale = 1.0
        if options.x_height_ratio:
            lowercase_scale = options.x_height_ratio / (metrics.x_height / metrics.cap_height)
            metrics = StyleMetrics(metrics.cap_height, metrics.x_height * lowercase_scale, metrics.median_digit_width)
        rng = make_rng(options.seed, text)
        strokes: list[list[list[float]]] = []
        char_strokes: list[tuple[str, list[np.ndarray]]] = []
        x = 0.0
        drift = Drift()
        start_time = 0.0
        for position, char in enumerate(symbols.split_into_clusters(text)):
            if symbols.is_space(char):
                x += SPACE_WIDTH_FACTOR * metrics.median_digit_width + CHAR_GAP
            else:
                request = symbols.GlyphRequest(options.style, position, options.seed, options.neatness, lowercase_scale)
                written = self.draw_char(request, char, drift)
                written.points[:, 0] += x
                times = written.times + start_time
                timed_strokes = split_timed_strokes(written.points, written.stroke_ids, times)
                strokes += [stroke.tolist() for stroke in timed_strokes]
                char_strokes.append((char, timed_strokes))
                x += np.ptp(written.points[:, 0]) + CHAR_GAP
                start_time = times.max() + get_char_pause(options.neatness)
            drift = Drift(drift.baseline_shift + rng.normal(0.0, BASELINE_DRIFT),
                          drift.size_factor * (1.0 + rng.normal(0.0, SIZE_DRIFT)))
        return ComposedLine(strokes, char_strokes, metrics)

    def draw_char(self, request: symbols.GlyphRequest, char: str, drift: Drift = Drift()) -> TimedChar:
        """One character at the request's position: one of the writer's samples (the position and
        seed pick the repetition), augmented and timed, or built if they never wrote it. Its ink
        starts at x = 0. Raises KeyError if it can't be built."""
        indices = self.bank.get_sample_indices(request.writer, char)
        if not indices:
            return self._draw_built_char(request, char, drift)
        index = indices[(request.position + request.seed) % len(indices)]
        rng = make_rng(request.seed, request.writer, char, request.position)
        scale = request.lowercase_scale if char.islower() else 1.0
        points = augment_points(self.bank.get_sample_points(index) * scale, rng, request.neatness)
        points = apply_drift(points, drift)
        stroke_ids = self.bank.get_sample_stroke_ids(index)
        if self.bank.has_real_timing(index):
            times = even_out_pen_lifts(self.bank.get_sample_times(index), stroke_ids)
        else:
            # UJI: no recorded timing, so the augmented path is timed with the fitted speed model
            # (ends and corners slow; a dot rests briefly, in its turn)
            times = time_strokes(points, stroke_ids, self.bank.speed_model)
        return TimedChar(points, stroke_ids, times)

    def _draw_built_char(self, request: symbols.GlyphRequest, char: str, drift: Drift) -> TimedChar:
        """A character the writer never wrote, built from their strokes (symbols.py), timed with
        the speed model like a UJI sample."""
        points, stroke_ids = join_strokes(symbols.build_symbol(self.bank, request, char))
        points = apply_drift(points, drift)
        return TimedChar(points, stroke_ids, time_strokes(points, stroke_ids, self.bank.speed_model))


def apply_drift(points: np.ndarray, drift: Drift) -> np.ndarray:
    """The points moved and scaled by the drift (keeping their dtype), ink left edge at x = 0."""
    drifted = points.copy()
    drifted[:, 1] += drift.baseline_shift
    drifted *= drift.size_factor
    drifted[:, 0] -= drifted[:, 0].min()
    return drifted


def time_strokes(points: np.ndarray, stroke_ids: np.ndarray, speed_model: dict) -> np.ndarray:
    """Times for a character with no real timing: each stroke timed by the speed model, one
    LIFT_GAP between strokes."""
    times = np.zeros(len(points))
    start = 0.0
    for stroke in range(int(stroke_ids.max()) + 1):
        is_in_stroke = stroke_ids == stroke
        times[is_in_stroke] = start + time_stroke(points[is_in_stroke], speed_model)
        start = times[is_in_stroke][-1] + LIFT_GAP
    return times


def even_out_pen_lifts(times: np.ndarray, stroke_ids: np.ndarray) -> np.ndarray:
    """Real timing with every pen lift made the same short pause (LIFT_GAP)."""
    evened = times.copy()
    for stroke in range(1, int(stroke_ids.max()) + 1):
        previous_end = evened[stroke_ids == stroke - 1][-1]
        evened[stroke_ids >= stroke] -= (evened[stroke_ids == stroke][0] - previous_end) - LIFT_GAP
    return evened


def split_timed_strokes(points: np.ndarray, stroke_ids: np.ndarray, times: np.ndarray) -> list[np.ndarray]:
    """One (k, 3) [x, y, t] array per stroke number, from 0 to the largest."""
    return [np.concatenate([points[stroke_ids == stroke], times[stroke_ids == stroke][:, None]], axis=1)
            for stroke in range(int(stroke_ids.max()) + 1)]


def get_char_pause(neatness: float) -> float:
    """Seconds between one character's last stroke and the next character's first."""
    return 0.04 * (1.0 + (1.0 - neatness))


def measure_advance(strokes) -> float:
    """The rightmost x of the strokes ([[x, y, t], ...] lists), 0 if there are none."""
    return max([0.0] + [point[0] for stroke in strokes for point in stroke])


_COMPOSITOR: LineCompositor | None = None


def get_compositor() -> LineCompositor:
    """The compositor of the shared glyph bank (get_bank()), made once per process."""
    global _COMPOSITOR
    if _COMPOSITOR is None:
        _COMPOSITOR = LineCompositor(get_bank())
    return _COMPOSITOR
