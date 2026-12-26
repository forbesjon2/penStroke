"""Normalisation and the speed model.

Font units: baseline y = 0, y grows downwards (SVG convention), target digit
(cap) height 700 units. Each writer is scaled by their median digit height and
levelled on the median digit baseline (digits have no descenders, so they
define the baseline; letters keep their natural position relative to it).

Every parser returns y-down points (pendigits-orig is y-up: its parser flips y).
UJI has no timestamps: timing comes from the speed model fitted to
pendigits-orig (slow at stroke ends and corners, never constant speed).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

TARGET_CAP = 700.0  # font units: the cap (digit) height every writer is scaled to
SPEED_BINS = 40
LIFT_SECONDS = 0.08   # pen-lift pause between modelled strokes (hand-tuned)
DOT_SECONDS = 0.05    # a dot (zero-length stroke): the pen rests briefly
UNTIMED_SECONDS_PER_POINT = 0.1     # samples with neither real timing nor a speed model


@dataclass
class RawSample:
    """One character as a parser read it: strokes of (x, y) points, y down, in the source's units.
    seconds_per_point: the source's fixed sampling interval where it records time, else None."""
    char: str
    writer: str
    repetition: str
    strokes: list = field(default_factory=list)
    source: str = ""
    license: str = ""
    tier: str = ""
    kind: str = "online"
    seconds_per_point: float | None = None

    def count_points(self) -> int:
        return sum(len(stroke) for stroke in self.strokes)


@dataclass
class NormalizedSample:
    char: str
    writer: str
    repetition: str
    source: str
    license: str
    tier: str
    kind: str                 # "online" | "derived"
    points: np.ndarray        # (N, 2) float32, font units, y-down
    stroke_ids: np.ndarray    # (N,) int32
    times: np.ndarray         # (N,) float32 seconds from sample start
    has_real_timing: bool     # True if timestamps are recorded, not modelled

    @property
    def stroke_count(self) -> int:
        return int(self.stroke_ids.max()) + 1


def measure_digit_stats(samples: list[RawSample]) -> dict[str, tuple[float, float]]:
    """Per writer: (baseline y, digit height), the medians over their digit samples."""
    stats: dict[str, list] = {}
    for sample in samples:
        if not sample.char.isdigit():
            continue
        ys = np.concatenate([np.asarray(stroke, dtype=np.float64)[:, 1] for stroke in sample.strokes])
        stats.setdefault(sample.writer, []).append((ys.max(), ys.max() - ys.min()))
    medians = {}
    for writer, rows in stats.items():
        rows = np.array(rows)
        medians[writer] = (float(np.median(rows[:, 0])), float(np.median(rows[:, 1])))
    return medians


def list_timed_strokes(sample: NormalizedSample, min_points: int):
    """(points, times) of each of the sample's strokes with at least min_points points."""
    for stroke_id in range(sample.stroke_count):
        indices = np.where(sample.stroke_ids == stroke_id)[0]
        if len(indices) >= min_points:
            yield sample.points[indices], sample.times[indices]


def _measure_speed_profile(samples) -> tuple[np.ndarray, np.ndarray]:
    """Mean speed vs normalised arc-length position, over real-timing strokes."""
    bin_edges = np.linspace(0.0, 1.0, SPEED_BINS + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    speed_sums = np.zeros(SPEED_BINS)
    speed_counts = np.zeros(SPEED_BINS)
    for sample in samples:
        if not sample.has_real_timing:
            continue
        for points, times in list_timed_strokes(sample, 8):
            distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
            durations = np.diff(times)
            is_moving = (durations > 1e-6) & (distances > 1e-6)
            if is_moving.sum() < 6:
                continue
            speeds = distances[is_moving] / durations[is_moving]
            arc = np.concatenate([[0.0], np.cumsum(distances)])
            if arc[-1] <= 0:
                continue
            progress = arc[:-1][is_moving] / arc[-1]  # position of each segment start
            bins = np.clip((progress * SPEED_BINS).astype(int), 0, SPEED_BINS - 1)
            np.add.at(speed_sums, bins, speeds)
            np.add.at(speed_counts, bins, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        profile = np.where(speed_counts > 0, speed_sums / np.maximum(speed_counts, 1), np.nan)
    # fill nan bins by interpolation, smooth
    is_filled = ~np.isnan(profile)
    if is_filled.sum() >= 3:
        profile = np.interp(bin_centers, bin_centers[is_filled], profile[is_filled])
    else:
        profile = np.ones(SPEED_BINS)
    window = 3
    kernel = np.ones(window) / window
    profile = np.convolve(np.pad(profile, (window // 2, window // 2), mode="edge"), kernel, mode="valid")
    return bin_centers, profile


def measure_vertex_curvature(points: np.ndarray, segment_lengths: np.ndarray) -> np.ndarray:
    """Turning angle per unit length at each interior vertex of a polyline (n-2 values).
    Vertex i (1..n-2) sits between segments i-1 and i."""
    steps = np.diff(points, axis=0)
    angles = np.arctan2(steps[:, 1], steps[:, 0])
    turns = np.abs(np.diff(angles))
    turns = np.minimum(turns, 2 * math.pi - turns)
    return turns / np.maximum(segment_lengths[:-1] + segment_lengths[1:], 1e-6)


def _fit_curvature_factor(samples, profile) -> tuple[float, float]:
    """Fit v = profile(s) * (1 - k * kappa_tilde): corner slowdown via regression.

    Collects (kappa_tilde, v_emp/profile) over all real-timing stroke segments and
    fits (1 - r) = k * kappa_tilde through the origin. kappa_tilde is curvature
    over its mean; returns (k, that mean) so the same scale can be applied later.
    """
    curvatures, ratios = [], []
    for sample in samples:
        if not sample.has_real_timing:
            continue
        for points, times in list_timed_strokes(sample, 10):
            segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
            durations = np.diff(times)
            is_moving = (durations > 1e-6) & (segment_lengths > 1e-6)
            if is_moving.sum() < 8:
                continue
            curvature = measure_vertex_curvature(points, segment_lengths)          # n-2 interior vertices
            arc = np.concatenate([[0.0], np.cumsum(segment_lengths)])
            if arc[-1] <= 0:
                continue
            # vertex i (i = 1..n-2) sits between segments i-1 and i
            is_vertex_moving = is_moving[1:]
            if is_vertex_moving.sum() < 6:
                continue
            progress = arc[1:-1][is_vertex_moving] / arc[-1]
            bins = np.clip((progress * SPEED_BINS).astype(int), 0, SPEED_BINS - 1)
            measured_speeds = segment_lengths[1:][is_vertex_moving] / durations[1:][is_vertex_moving]
            curvatures.append(curvature[is_vertex_moving])
            ratios.append(measured_speeds / np.maximum(profile[bins], 1e-9))
    if not curvatures:
        return 0.0, 1.0
    curvature_values = np.concatenate(curvatures)
    ratio_values = np.concatenate(ratios)
    # normalise curvature scale so k is interpretable (kappa relative to mean)
    mean_curvature = float(np.mean(curvature_values)) + 1e-9
    curvature_values = np.clip(curvature_values / mean_curvature, 0, 10)
    slowdowns = 1.0 - ratio_values
    denominator = float(np.dot(curvature_values, curvature_values)) + 1e-9
    return float(np.clip(np.dot(curvature_values, slowdowns) / denominator, -0.5, 0.9)), mean_curvature


def fit_speed_model(samples) -> dict:
    """Fit the speed model on real-timing samples; returns serialisable params."""
    bin_centers, profile = _measure_speed_profile(samples)
    curvature_k, mean_curvature = _fit_curvature_factor(samples, profile)
    return {
        "bins": bin_centers.tolist(),
        "profile": profile.tolist(),
        "curvature_k": curvature_k,
        "curvature_mean": mean_curvature,
        "target_cap": TARGET_CAP,
    }


def get_speed_at(speed_model: dict, progress: np.ndarray) -> np.ndarray:
    """Speed (font units/s) at normalised arc position progress in [0, 1]."""
    return np.interp(np.clip(progress, 0, 1), speed_model["bins"], speed_model["profile"])


def get_corner_factors(speed_model: dict, points: np.ndarray, segment_lengths: np.ndarray) -> np.ndarray:
    """Per-segment speed factor (1 - k * kappa_tilde), from the curvature at each
    segment's start vertex: the pairing _fit_curvature_factor was fitted on."""
    factors = np.ones(len(segment_lengths))
    curvature_k, mean_curvature = speed_model.get("curvature_k", 0.0), speed_model.get("curvature_mean")
    if len(segment_lengths) < 2 or not curvature_k or not mean_curvature:
        return factors
    relative_curvature = np.clip(measure_vertex_curvature(points, segment_lengths) / mean_curvature, 0, 10)
    factors[1:] = np.clip(1.0 - curvature_k * relative_curvature, 0.25, 2.0)
    return factors


def time_stroke(points: np.ndarray, speed_model: dict) -> np.ndarray:
    """Timestamps for a stroke with no real timing, from the speed model: slower
    near the stroke's ends (the profile) and at corners (curvature_k).
    A stroke with no length (a dot) takes DOT_SECONDS."""
    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    if arc[-1] <= 0:
        return np.linspace(0.0, DOT_SECONDS, len(points))
    progress = arc[:-1] / arc[-1]
    speeds = get_speed_at(speed_model, progress) * get_corner_factors(speed_model, points, segment_lengths)
    durations = segment_lengths / np.maximum(speeds, 1e-6)
    return np.concatenate([[0.0], np.cumsum(durations)])


def time_sample(sample: RawSample, points: np.ndarray, stroke_ids: np.ndarray, speed_model: dict | None) -> np.ndarray:
    """Each point's time: the source's own sampling interval, or else the speed model's (each
    stroke starting a pen lift after the last one ends), or else a fixed interval."""
    if sample.seconds_per_point is not None:
        return np.arange(len(points), dtype=np.float64) * sample.seconds_per_point
    if speed_model is None:
        return np.arange(len(points), dtype=np.float64) * UNTIMED_SECONDS_PER_POINT
    times = np.zeros(len(points))
    start = 0.0
    for stroke_id in range(int(stroke_ids.max()) + 1):
        is_in_stroke = stroke_ids == stroke_id
        times[is_in_stroke] = start + time_stroke(points[is_in_stroke], speed_model)
        start = times[is_in_stroke][-1] + LIFT_SECONDS
    return times


def normalize_samples(raw_samples: list[RawSample], writer_stats: dict, speed_model: dict | None = None) -> list[NormalizedSample]:
    """Each writer scaled by their digit height and levelled on their digit baseline, and timed."""
    normalized: list[NormalizedSample] = []
    for sample in raw_samples:
        # flatten strokes to (N,2) with stroke ids (strokes may differ in length)
        arrays = [np.asarray(stroke, dtype=np.float64) for stroke in sample.strokes]
        points = np.concatenate(arrays, axis=0)
        stroke_ids = np.repeat(np.arange(len(arrays)), [len(array) for array in arrays])
        baseline, cap_height = writer_stats.get(sample.writer, (0.0, TARGET_CAP))
        scale = TARGET_CAP / max(cap_height, 1e-6)
        points[:, 0] *= scale
        points[:, 1] = (points[:, 1] - baseline) * scale
        times = time_sample(sample, points, stroke_ids, speed_model)
        normalized.append(NormalizedSample(
            char=sample.char, writer=sample.writer, repetition=sample.repetition,
            source=sample.source, license=sample.license, tier=sample.tier, kind=sample.kind,
            points=points.astype(np.float32), stroke_ids=stroke_ids.astype(np.int32), times=times.astype(np.float32),
            has_real_timing=sample.seconds_per_point is not None))
    return normalized


def split_writers(writers: list[str], seed: int = 0) -> dict[str, list[str]]:
    """Split writers 80/10/10, deterministic, never samples."""
    rng = np.random.default_rng(seed)
    shuffled = list(writers)
    rng.shuffle(shuffled)
    count = len(shuffled)
    test_count = max(1, round(count * 0.10))
    val_count = max(1, round(count * 0.10))
    return {
        "test": sorted(shuffled[:test_count]),
        "val": sorted(shuffled[test_count:test_count + val_count]),
        "train": sorted(shuffled[test_count + val_count:]),
    }
