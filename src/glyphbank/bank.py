"""Glyph bank: the writers' real online samples, and what each writer can write.

No ML. One writer's real samples, two repetitions alternated per character, small seeded
augmentation, real timing where it exists (pendigits) and speed-model timing where it does not
(UJI). This is the bar the trained model has to beat, and a commercially clean result on its own.
src/glyphbank/compositor.py writes runs of text from it.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

from src.glyphbank import symbols
from src.paths import PROCESSED_DIR
from src.strokes import split_strokes

# The core set: digits, a-z, A-Z, punctuation for math/notes. These come straight from the
# writer's samples. GlyphBank.list_writable_chars(writer) lists everything a writer can write,
# including what symbols.py builds (superscripts, accents, math symbols, Greek).
CORE_CHARS = set("0123456789"
                 "abcdefghijklmnopqrstuvwxyz"
                 "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                 ".,-:;!?\"'()$%@")
X_HEIGHT_CHARS = set("acemnorsuvwxz")
DEFAULT_CAP_HEIGHT = 700.0     # font units, for a writer with no digits
SLANT_LIMIT = 0.35


@dataclass(frozen=True)
class StyleMetrics:
    cap_height: float
    x_height: float
    median_digit_width: float


class GlyphBank:
    """One dataset's samples (data/processed), looked up by writer and character, with each
    writer's measures: size, slant and point spacing."""

    def __init__(self, processed_dir: str = PROCESSED_DIR, is_filtered: bool = True):
        """is_filtered: skip the samples data/processed/excluded.json lists (src/pipeline/audit.py:
        real samples a recognizer that never saw the writer confidently reads as another
        character). They stay in `samples` (indices are stable) but no lookup returns them."""
        with open(os.path.join(processed_dir, "meta.json")) as file:
            self.samples: list[dict] = json.load(file)
        self.excluded_indices = load_excluded_indices(processed_dir) if is_filtered else set()
        arrays = np.load(os.path.join(processed_dir, "dataset.npz"))
        self._points, self._stroke_ids, self._times = arrays["pts"], arrays["stroke_ids"], arrays["t"]
        with open(os.path.join(processed_dir, "speed_model.json")) as file:
            self.speed_model: dict = json.load(file)
        self._indices: dict[tuple[str, str], list[int]] = {}
        for index, sample in enumerate(self.samples):
            if index not in self.excluded_indices:
                self._indices.setdefault((sample["writer"], sample["char"]), []).append(index)
        self.writers = sorted({sample["writer"] for sample in self.samples})
        self._cache: dict[tuple[str, str], object] = {}

    # ---- samples ------------------------------------------------------------------------------
    def has_sample(self, writer: str, char: str) -> bool:
        return (writer, char) in self._indices

    def get_sample_indices(self, writer: str, char: str) -> list[int]:
        """The writer's samples of `char`, in data order; empty if they never wrote it."""
        return sorted(self._indices.get((writer, char), []))

    def get_samples_by_char(self, writer: str) -> dict[str, list[int]]:
        """Every character the writer wrote, with its sample indices."""
        return {char: list(indices) for (owner, char), indices in self._indices.items() if owner == writer}

    def list_own_chars(self, writer: str) -> set[str]:
        return {char for (owner, char) in self._indices if owner == writer}

    def get_sample_points(self, index: int) -> np.ndarray:
        """The sample's (n, 2) points as stored: float32, font units, baseline 0, y down."""
        return self._points[index, : self.samples[index]["n_points"]]

    def get_sample_stroke_ids(self, index: int) -> np.ndarray:
        return self._stroke_ids[index, : self.samples[index]["n_points"]]

    def get_sample_times(self, index: int) -> np.ndarray:
        return self._times[index, : self.samples[index]["n_points"]]

    def get_sample_strokes(self, index: int) -> list[np.ndarray]:
        """The sample as a list of (k, 2) float64 strokes."""
        return split_strokes(self.get_sample_points(index).astype(np.float64), self.get_sample_stroke_ids(index))

    def has_real_timing(self, index: int) -> bool:
        return bool(self.samples[index]["real_timing"])

    # ---- the writer's measures ----------------------------------------------------------------
    def measure_style(self, writer: str) -> StyleMetrics:
        """The writer's median digit height and width, and median x-height."""
        return self._get_cached("style", writer, self._measure_style)

    def measure_slant(self, writer: str) -> float:
        """How far the writer's upright strokes lean: x shift per unit of height (right is
        positive), from the long stroke of their 1, l and I."""
        return self._get_cached("slant", writer, self._measure_slant)

    def measure_point_spacing(self, writer: str) -> float:
        """The writer's median distance between pen-down points (their tablet's sampling at their
        speed): built characters are spaced the same way, so they look like the writer's data
        to a model (spaced 2.5-5x denser, they taught an earlier model to take tiny steps)."""
        return self._get_cached("spacing", writer, self._measure_point_spacing)

    def list_writable_chars(self, writer: str) -> list[str]:
        """Every character this writer can write: their own samples plus what symbols.py can build
        from them (combining marks after a letter are also accepted, see symbols.split_into_clusters)."""
        return self._get_cached("writable", writer, self._list_writable_chars)

    def can_build_symbol(self, writer: str, char: str) -> bool:
        """Can symbols.py build `char` from this writer's samples?"""
        try:
            symbols.build_symbol(self, symbols.GlyphRequest(writer), char)
        except (KeyError, ValueError):
            return False
        return True

    def _get_cached(self, measure: str, writer: str, compute):
        key = (measure, writer)
        if key not in self._cache:
            self._cache[key] = compute(writer)
        return self._cache[key]

    def _measure_style(self, writer: str) -> StyleMetrics:
        digit_heights, digit_widths, x_heights = [], [], []
        for char, indices in self.get_samples_by_char(writer).items():
            for index in indices:
                points = self.get_sample_points(index)
                height = points[:, 1].max() - points[:, 1].min()
                width = points[:, 0].max() - points[:, 0].min()
                if char.isdigit():
                    digit_heights.append(height)
                    digit_widths.append(width)
                elif char in X_HEIGHT_CHARS:
                    x_heights.append(height)
        cap_height = float(np.median(digit_heights)) if digit_heights else DEFAULT_CAP_HEIGHT
        return StyleMetrics(cap_height=cap_height,
                            x_height=float(np.median(x_heights)) if x_heights else 0.5 * cap_height,
                            median_digit_width=float(np.median(digit_widths)) if digit_widths else 0.5 * cap_height)

    def _measure_slant(self, writer: str) -> float:
        cap_height = self.measure_style(writer).cap_height
        slopes = []
        for char in "1lI":
            for index in self._indices.get((writer, char), []):
                strokes = split_strokes(self.get_sample_points(index), self.get_sample_stroke_ids(index))
                longest = max(strokes, key=lambda stroke: np.ptp(stroke[:, 1]))
                if len(longest) >= 3 and np.ptp(longest[:, 1]) > 0.5 * cap_height:
                    slopes.append(-np.polyfit(longest[:, 1], longest[:, 0], 1)[0])
        return float(np.clip(np.median(slopes), -SLANT_LIMIT, SLANT_LIMIT)) if slopes else 0.0

    def _measure_point_spacing(self, writer: str) -> float:
        distances = []
        for indices in self.get_samples_by_char(writer).values():
            index = indices[0]
            points, stroke_ids = self.get_sample_points(index), self.get_sample_stroke_ids(index)
            is_pen_down = stroke_ids[1:] == stroke_ids[:-1]
            steps = np.linalg.norm(np.diff(points, axis=0), axis=1)[is_pen_down]
            distances += list(steps[steps > 0])
        return float(np.median(distances)) if distances else 0.04 * self.measure_style(writer).cap_height

    def _list_writable_chars(self, writer: str) -> list[str]:
        writable = self.list_own_chars(writer)
        for char in symbols.list_candidate_chars():
            if char not in writable and self.can_build_symbol(writer, char):
                writable.add(char)
        return sorted(writable)


def load_excluded_indices(processed_dir: str) -> set[int]:
    """The sample indices data/processed/excluded.json lists (none if it doesn't exist)."""
    path = os.path.join(processed_dir, "excluded.json")
    if not os.path.exists(path):
        return set()
    with open(path) as file:
        return {entry["index"] for entry in json.load(file)["excluded"]}


_BANK: GlyphBank | None = None


def get_bank() -> GlyphBank:
    """The glyph bank of data/processed, loaded once per process."""
    global _BANK
    if _BANK is None:
        _BANK = GlyphBank()
    return _BANK
