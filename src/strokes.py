"""Geometry on characters stored as lists of strokes, each stroke an (n, 2) array of points.

Font units throughout: y grows downward, the baseline is y = 0. The padded arrays of the data
files hold a character as points plus a stroke number per point; split_strokes and join_strokes
convert between the two forms.
"""
from __future__ import annotations

import itertools
import math

import numpy as np


# ---- the two forms of a character ---------------------------------------------------------------
def split_strokes(points: np.ndarray, stroke_ids: np.ndarray) -> list[np.ndarray]:
    """Points and their stroke numbers -> one array per stroke, in stroke-number order."""
    return [points[stroke_ids == stroke] for stroke in range(int(stroke_ids.max()) + 1)
            if (stroke_ids == stroke).any()]


def join_strokes(strokes: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Strokes -> (all points, the stroke number of each point)."""
    points = np.concatenate(strokes)
    stroke_ids = np.repeat(np.arange(len(strokes)), [len(stroke) for stroke in strokes])
    return points, stroke_ids


# ---- measuring ------------------------------------------------------------------------------------
def ink_box(strokes: list[np.ndarray]) -> tuple[float, float, float, float]:
    """(left, top, right, bottom) of the ink."""
    points = np.concatenate(strokes)
    return points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max()


def arc_lengths(stroke: np.ndarray) -> np.ndarray:
    """Distance along the stroke at each of its points, from 0 at the first."""
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(stroke, axis=0), axis=1))]


def is_dot(stroke: np.ndarray, cap_height: float) -> bool:
    return len(stroke) < 3 or np.ptp(stroke, axis=0).max() < 0.04 * cap_height


# ---- moving and reshaping -----------------------------------------------------------------------
def align_left(strokes: list[np.ndarray]) -> list[np.ndarray]:
    """The strokes moved so the ink's left edge is at x = 0."""
    left = min(stroke[:, 0].min() for stroke in strokes)
    return [stroke - np.array([left, 0.0]) for stroke in strokes]


def move_strokes(strokes, dx, dy):
    return [stroke + np.array([dx, dy]) for stroke in strokes]


def scale_strokes(strokes, x_scale, y_scale=None, about=(0.0, 0.0)):
    y_scale = x_scale if y_scale is None else y_scale
    origin = np.asarray(about, dtype=float)
    return [(stroke - origin) * np.array([x_scale, y_scale]) + origin for stroke in strokes]


def rotate_strokes(strokes, angle, about):
    cosine, sine = math.cos(angle), math.sin(angle)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    origin = np.asarray(about, dtype=float)
    return [(stroke - origin) @ rotation.T + origin for stroke in strokes]


def transform_strokes(strokes: list[np.ndarray], matrix: np.ndarray) -> list[np.ndarray]:
    """The strokes through a 2x2 matrix about the origin, then aligned left."""
    return align_left([stroke @ matrix.T for stroke in strokes])


def fit_strokes_to_box(strokes, box: dict, keeps_aspect: bool = True):
    """Scale and move the strokes so their ink box has the given edges: box holds any of "left",
    "top", "right" and "bottom" (missing ones follow the aspect, or stay)."""
    old_left, old_top, old_right, old_bottom = ink_box(strokes)
    width, height = max(old_right - old_left, 1e-6), max(old_bottom - old_top, 1e-6)
    left, top, right, bottom = (box.get(edge) for edge in ("left", "top", "right", "bottom"))
    x_scale = (right - left) / width if left is not None and right is not None else None
    y_scale = (bottom - top) / height if top is not None and bottom is not None else None
    if keeps_aspect:
        scale = y_scale if y_scale is not None else x_scale
        x_scale = y_scale = scale
    x_scale = 1.0 if x_scale is None else x_scale
    y_scale = 1.0 if y_scale is None else y_scale
    strokes = [(stroke - np.array([old_left, old_top])) * np.array([x_scale, y_scale]) for stroke in strokes]
    new_left = left if left is not None else (right - width * x_scale if right is not None else old_left)
    new_top = top if top is not None else (bottom - height * y_scale if bottom is not None else old_top)
    return move_strokes(strokes, new_left, new_top)


def center_strokes_at(strokes, center_x, center_y):
    left, top, right, bottom = ink_box(strokes)
    return move_strokes(strokes, center_x - (left + right) / 2, center_y - (top + bottom) / 2)


def mirror_strokes(strokes):
    """Mirror left-right; straight strokes are turned back to run left to right."""
    left, _, right, _ = ink_box(strokes)
    mirrored = []
    for stroke in strokes:
        flipped = stroke.copy()
        flipped[:, 0] = left + right - flipped[:, 0]
        travel = flipped[-1] - flipped[0]
        if abs(travel[0]) > 2 * abs(travel[1]) and travel[0] < 0:
            flipped = flipped[::-1]
        mirrored.append(flipped)
    return mirrored


def flip_strokes(strokes):
    """Turn upside down about the box's middle; strokes still start at their top."""
    _, top, _, bottom = ink_box(strokes)
    flipped_strokes = []
    for stroke in strokes:
        flipped = stroke.copy()
        flipped[:, 1] = top + bottom - flipped[:, 1]
        travel = flipped[-1] - flipped[0]
        if abs(travel[1]) > 2 * abs(travel[0]) and travel[1] < 0:
            flipped = flipped[::-1]
        flipped_strokes.append(flipped)
    return flipped_strokes


# ---- spacing the points of a stroke ---------------------------------------------------------------
def subdivide_stroke(stroke: np.ndarray, spacing: float) -> np.ndarray:
    """Points no further apart than `spacing` (straight segments split, corners kept)."""
    if len(stroke) < 2:
        return stroke.copy()
    pieces = [stroke[:1]]
    for start, end in itertools.pairwise(stroke):
        count = max(1, math.ceil(np.linalg.norm(end - start) / spacing))
        pieces.append(start + (end - start) * (np.arange(1, count + 1)[:, None] / count))
    return np.concatenate(pieces)


def resample_stroke(stroke: np.ndarray, spacing: float) -> np.ndarray:
    """Evenly spaced points along a stroke (at least its two ends)."""
    if len(stroke) < 2:
        return stroke
    distance = np.r_[0, np.cumsum(np.hypot(*np.diff(stroke, axis=0).T))]
    if distance[-1] < 1e-6:
        return stroke[:1]
    count = max(2, round(distance[-1] / spacing) + 1)
    at = np.linspace(0, distance[-1], count)
    return np.c_[np.interp(at, distance, stroke[:, 0]), np.interp(at, distance, stroke[:, 1])]


def respace_unevenly(stroke: np.ndarray, spacing: float, rng: np.random.Generator) -> np.ndarray:
    """Points about `spacing` apart, a little uneven as a tablet's are; both ends kept."""
    distance = arc_lengths(stroke)
    length = distance[-1]
    if length <= spacing:
        return stroke[[0, -1]] if len(stroke) > 1 else stroke
    at = uneven_positions(length, spacing, rng)
    return np.stack([np.interp(at, distance, stroke[:, 0]), np.interp(at, distance, stroke[:, 1])], axis=1)


def uneven_positions(length: float, spacing: float, rng: np.random.Generator) -> np.ndarray:
    """Positions from 0 to `length`, about `spacing` apart with a little random unevenness."""
    gaps = spacing * np.exp(rng.normal(0, 0.25, int(length / spacing) + 2))
    positions = np.cumsum(gaps)
    return np.r_[0, positions[positions < length - 0.3 * spacing], length]


def thin_strokes(strokes: list[np.ndarray], keep_every: int) -> list[np.ndarray]:
    """Every `keep_every`-th point of each stroke, its last point always kept."""
    if keep_every <= 1:
        return strokes
    thinned = []
    for stroke in strokes:
        is_kept = np.zeros(len(stroke), bool)
        is_kept[::keep_every] = True
        is_kept[-1] = True
        thinned.append(stroke[is_kept])
    return thinned


def smooth_stroke(stroke: np.ndarray, passes: int = 2) -> np.ndarray:
    """[1 2 1] / 4 on the inner points, ends fixed: takes the stair steps off a mouse path."""
    stroke = stroke.copy()
    for _ in range(passes):
        if len(stroke) > 2:
            stroke[1:-1] = 0.25 * stroke[:-2] + 0.5 * stroke[1:-1] + 0.25 * stroke[2:]
    return stroke


def augment_points(points: np.ndarray, rng: np.random.Generator, neatness: float) -> np.ndarray:
    """A copy of a sample's points, slightly changed: point jitter, a small turn, shear and uneven
    scale about the centre, all larger the less neat. neatness = 1 changes nothing."""
    sloppiness = 1.0 - neatness
    if sloppiness <= 0.01:
        return points.copy()
    augmented = points.copy()
    augmented += rng.normal(0.0, 1.5 * sloppiness, augmented.shape)     # at most ~1.5 font units
    center = augmented.mean(axis=0)
    angle = rng.uniform(-2.5, 2.5) * sloppiness * np.pi / 180.0
    cosine, sine = np.cos(angle), np.sin(angle)
    augmented = (augmented - center) @ np.array([[cosine, -sine], [sine, cosine]]).T + center
    shear = rng.uniform(-0.12, 0.12) * sloppiness
    augmented = (augmented - center) @ np.array([[1.0, shear], [0.0, 1.0]]).T + center
    scale = 1.0 + rng.normal(0.0, 0.04 * sloppiness, 2)
    return (augmented - center) * scale + center
