"""How a character is put to the 2.x model and read back: its strokes as moves with kinds and pen
states, its style samples as encoder rows, and the most points it may take."""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from src.strokes import join_strokes
from src.v2.model import (
    FONT_UNITS_PER_CAP,
    MOVE_DOWN,
    MOVE_FIRST,
    MOVE_JUMP,
    PEN_CONTINUES,
    PEN_ENDS,
    PEN_LIFTS,
)

MAX_POINTS = 256          # longer samples are dropped (own samples: 99.9th percentile is ~225)
STYLE_SAMPLE_COUNT = 8    # style samples per character in training
STYLE_POINTS = 96         # style samples are cut down to this many points
CAP_FACTOR = 1.25         # length cap: this times the 99th percentile of the character's lengths
CAP_MIN = 24


class EncodedChar(NamedTuple):
    """points (n, 2); moves (n, 2): each point minus the one before (the origin for the first);
    kinds (n,): MOVE_FIRST, MOVE_DOWN or MOVE_JUMP; states (n,): what follows each point,
    PEN_CONTINUES, PEN_LIFTS or PEN_ENDS."""
    points: np.ndarray
    moves: np.ndarray
    kinds: np.ndarray
    states: np.ndarray


def encode_strokes(strokes: list[np.ndarray]) -> EncodedChar:
    points, stroke_ids = join_strokes(strokes)
    moves = np.diff(np.vstack([np.zeros((1, 2)), points]), axis=0)
    is_same_stroke = np.r_[False, stroke_ids[1:] == stroke_ids[:-1]]
    kinds = np.where(is_same_stroke, MOVE_DOWN, MOVE_JUMP)
    kinds[0] = MOVE_FIRST
    states = np.where(np.r_[is_same_stroke[1:], False], PEN_CONTINUES, PEN_LIFTS)
    states[-1] = PEN_ENDS
    return EncodedChar(points, moves, kinds.astype(np.int64), states.astype(np.int64))


def decode_points(points: np.ndarray, kinds: np.ndarray) -> list[np.ndarray]:
    """Points and their kinds of move -> strokes (a jump starts a new one)."""
    return [stroke for stroke in np.split(points, np.flatnonzero(kinds == MOVE_JUMP)) if len(stroke)]


def build_style_rows(strokes: list[np.ndarray]) -> np.ndarray:
    """A style sample as encoder input: (n, 3) rows of x, y (cap heights) and starts-a-stroke,
    at most STYLE_POINTS of them."""
    points, stroke_ids = join_strokes(strokes)
    is_stroke_start = np.r_[1.0, (stroke_ids[1:] != stroke_ids[:-1]).astype(float)]
    if len(points) > STYLE_POINTS:      # keep stroke starts, thin the rest evenly
        kept = np.unique(np.r_[np.flatnonzero(is_stroke_start),
                               np.linspace(0, len(points) - 1, STYLE_POINTS).round().astype(int)])
        if len(kept) > STYLE_POINTS:
            kept = kept[np.linspace(0, len(kept) - 1, STYLE_POINTS).round().astype(int)]
        points, is_stroke_start = points[kept], is_stroke_start[kept]
    return np.concatenate([points / FONT_UNITS_PER_CAP, is_stroke_start[:, None]], axis=1).astype(np.float32)


def make_augment_matrix(rng: np.random.Generator) -> np.ndarray:
    """A small random slant, uneven size and turn (2x2, applied about the baseline's left end)."""
    shear = rng.uniform(-0.12, 0.12)
    x_scale, y_scale = np.exp(rng.normal(0, 0.05)), np.exp(rng.normal(0, 0.05))
    angle = rng.normal(0, 1.5) * np.pi / 180
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    return rotation @ np.array([[x_scale, -shear * y_scale], [0.0, y_scale]])


def measure_density(samples: list[tuple[str, int]], char_median: dict) -> float:
    """A writer's point density from their own samples [(char, point count)]: the median, over
    them, of a sample's length over the median length of that character (1 if none counts)."""
    ratios = [count / char_median[char] for char, count in samples if char in char_median]
    return float(np.median(ratios)) if ratios else 1.0


def get_length_cap(caps: dict, char: str, density: float) -> int:
    """The most points the model may write for `char` in a hand of this density."""
    return int(min(MAX_POINTS, max(CAP_MIN, math.ceil(caps[char] * density))))
