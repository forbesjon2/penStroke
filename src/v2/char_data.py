"""The 2.x character data in memory (src/v2/data.py builds the files), and how training picks
from it.

A data file is a pair: <name>.npz (padded points, stroke numbers, point counts, character and
writer of each sample, own or built) and <name>.json (character and writer lists, splits,
length caps, manifest). CharData reads one; TrainingSampler picks groups of one writer's
characters, and the style samples to write them in, from it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from src.paths import file_sha256, json_path_for
from src.strokes import split_strokes
from src.v2 import charset as cs2
from src.v2.encoding import MAX_POINTS, STYLE_SAMPLE_COUNT


class CharData:
    """One data file's samples, looked up by writer and character (both by their index in the
    file's lists)."""

    def __init__(self, npz_path: str, generated_path: str | None = None, only_chars=None):
        """generated_path: the model's own characters that passed the filter
        (src/v2/selftrain.py), held apart from the data's (see get_generated_indices).
        only_chars: the characters lookups return (a vocabulary); the others are left out."""
        arrays = np.load(npz_path)
        self._points, self._stroke_ids, self._counts = arrays["pts"], arrays["sids"], arrays["n"]
        self._char_ids, self._writer_ids, self._is_own = arrays["char"], arrays["writer"], arrays["own"]
        self.sample_count = len(self._counts)         # the data's own samples, generated ones after
        self._generated: dict[tuple[int, int], list[int]] = {}
        if generated_path:
            self._append_generated(np.load(generated_path))
        with open(json_path_for(npz_path)) as file:
            self.info: dict = json.load(file)
        self.chars: list[str] = self.info["chars"]
        self.writers: list[str] = self.info["writers"]
        self.split_of: dict[str, str] = self.info["split"]
        self.caps: dict[str, float] = self.info["caps"]
        self._indices: dict[tuple[int, int], list[int]] = {}
        self._own_indices: dict[int, list[int]] = {}
        for index in range(self.sample_count):
            writer_id, char_id = int(self._writer_ids[index]), int(self._char_ids[index])
            if self._is_own[index]:
                self._own_indices.setdefault(writer_id, []).append(index)
            if only_chars is None or self.chars[char_id] in only_chars:
                self._indices.setdefault((writer_id, char_id), []).append(index)

    def _append_generated(self, generated):
        self._points = np.concatenate([self._points, generated["pts"]])
        self._stroke_ids = np.concatenate([self._stroke_ids, generated["sids"]])
        self._counts = np.concatenate([self._counts, generated["n"]])
        self._char_ids = np.concatenate([self._char_ids, generated["char"]])
        self._writer_ids = np.concatenate([self._writer_ids, generated["writer"]])
        self._is_own = np.concatenate([self._is_own, np.zeros(len(generated["n"]), bool)])
        for index in range(self.sample_count, len(self._counts)):
            self._generated.setdefault((int(self._writer_ids[index]), int(self._char_ids[index])), []).append(index)

    # ---- one sample ---------------------------------------------------------------------------
    def get_char(self, index: int) -> str:
        return self.chars[self._char_ids[index]]

    def get_char_id(self, index: int) -> int:
        return int(self._char_ids[index])

    def get_writer(self, index: int) -> str:
        return self.writers[self._writer_ids[index]]

    def get_writer_id(self, index: int) -> int:
        return int(self._writer_ids[index])

    def get_point_count(self, index: int) -> int:
        return int(self._counts[index])

    def is_own(self, index: int) -> bool:
        return bool(self._is_own[index])

    def get_points(self, index: int) -> np.ndarray:
        """The sample's (n, 2) points as stored (float32)."""
        return self._points[index, : self._counts[index]]

    def get_strokes(self, index: int) -> list[np.ndarray]:
        count = self._counts[index]
        return split_strokes(self._points[index, :count].astype(np.float64), self._stroke_ids[index, :count])

    # ---- lookups ------------------------------------------------------------------------------
    def list_writers_in(self, split: str) -> list[int]:
        return [writer_id for writer_id, writer in enumerate(self.writers) if self.split_of[writer] == split]

    def has_samples(self, writer_id: int, char_id: int) -> bool:
        return (writer_id, char_id) in self._indices

    def get_sample_indices(self, writer_id: int, char_id: int) -> list[int]:
        return self._indices[(writer_id, char_id)]

    def get_generated_indices(self, writer_id: int, char_id: int) -> list[int]:
        """The generated samples (see __init__) of the writer and character; empty if none."""
        return self._generated.get((writer_id, char_id), [])

    def list_writer_char_pairs(self) -> list[tuple[int, int]]:
        """Every (writer id, char id) with samples, sorted."""
        return sorted(self._indices)

    def get_samples_by_char(self, writer_id: int) -> dict[int, list[int]]:
        """The writer's samples, by char id."""
        return {char_id: indices for (owner, char_id), indices in self._indices.items() if owner == writer_id}

    def get_own_indices(self, writer_id: int) -> list[int]:
        """The writer's own (not built) samples, whatever only_chars says."""
        return self._own_indices.get(writer_id, [])

    def find_samples_of_char(self, char_id: int) -> np.ndarray:
        """The data's samples (not generated ones) of the character, own and built."""
        return np.flatnonzero(self._char_ids[: self.sample_count] == char_id)

    def get_fingerprint(self) -> str:
        """A short id of the data file (its .npz hash), recorded in checkpoints."""
        return self.info["manifest"]["npz_sha256"][:16]


# ---- picking training groups ---------------------------------------------------------------------
@dataclass(frozen=True)
class SamplingShares:
    """generated_share: how often a picked character comes from the generated samples, where
    there are any. focus_chars, focus_share: characters to train on far more than their group's
    share: each pick is one of them with probability focus_share (where the writer has any)."""
    generated_share: float = 0.0
    focus_chars: str = ""
    focus_share: float = 0.0


class TrainingSampler:
    """Picks groups of one writer's characters from a CharData: a group of characters by its
    share (src/v2/charset.GROUP_SHARES), a character of it, a writer who can write it, one of
    their samples, and their own samples of other characters as the style."""

    def __init__(self, char_data: CharData, shares: SamplingShares = SamplingShares()):
        self.char_data, self.shares = char_data, shares

    def build_split_index(self, split: str) -> dict:
        """For one split: {"chars": group -> char id -> [writers who have it], "pools": writer ->
        group -> [char ids], "focus": [(char id, [writers])], "focus_pools": writer -> [char ids]},
        over writers with enough of their own samples for a style."""
        data = self.char_data
        split_writers = set(data.list_writers_in(split))
        focus_ids = {char_id for char_id, char in enumerate(data.chars) if char in self.shares.focus_chars}
        chars: dict[str, dict[int, list[int]]] = {}
        pools: dict[int, dict[str, list[int]]] = {}
        focus_chars: dict[int, list[int]] = {}
        focus_pools: dict[int, list[int]] = {}
        for writer_id, char_id in data.list_writer_char_pairs():
            if writer_id in split_writers and len(data.get_own_indices(writer_id)) > STYLE_SAMPLE_COUNT:
                group = cs2.get_group(data.chars[char_id])
                chars.setdefault(group, {}).setdefault(char_id, []).append(writer_id)
                pools.setdefault(writer_id, {}).setdefault(group, []).append(char_id)
                if char_id in focus_ids:
                    focus_chars.setdefault(char_id, []).append(writer_id)
                    focus_pools.setdefault(writer_id, []).append(char_id)
        return {"chars": chars, "pools": pools, "focus": sorted(focus_chars.items()), "focus_pools": focus_pools}

    def pick_group(self, rng: np.random.Generator, split_index: dict, count: int,
                   style_count: int = STYLE_SAMPLE_COUNT) -> tuple[list[int], list[int]]:
        """(count samples by one writer, style_count of their own samples of other characters).
        The first character is picked by group share, then a writer who has it; the rest are
        that writer's, by group share."""
        first_char, writer_id = self._pick_first(rng, split_index)
        picked = [first_char]
        pools = split_index["pools"][writer_id]
        focus_pool = split_index.get("focus_pools", {}).get(writer_id)
        for _ in range(count - 1):
            if focus_pool and self.shares.focus_share and rng.random() < self.shares.focus_share:
                picked.append(focus_pool[rng.integers(len(focus_pool))])
                continue
            group = self._pick_group_name(rng, [name for name in cs2.GROUP_SHARES if name in pools])
            picked.append(pools[group][rng.integers(len(pools[group]))])
        samples = [self._pick_sample(rng, writer_id, char_id) for char_id in picked]
        return samples, self.pick_style_samples(writer_id, set(picked), rng, style_count)

    def _pick_first(self, rng, split_index: dict) -> tuple[int, int]:
        """(char id, writer id) of a group's first character."""
        focus = split_index.get("focus")
        if focus and self.shares.focus_share and rng.random() < self.shares.focus_share:
            char_id, writers = focus[rng.integers(len(focus))]
            return char_id, writers[rng.integers(len(writers))]
        chars = split_index["chars"]
        group = self._pick_group_name(rng, [name for name in cs2.GROUP_SHARES if name in chars])
        char_ids = list(chars[group])
        char_id = char_ids[rng.integers(len(char_ids))]
        return char_id, chars[group][char_id][rng.integers(len(chars[group][char_id]))]

    def _pick_sample(self, rng, writer_id: int, char_id: int) -> int:
        candidates = self.char_data.get_sample_indices(writer_id, char_id)
        generated = self.char_data.get_generated_indices(writer_id, char_id)
        if self.shares.generated_share and generated and rng.random() < self.shares.generated_share:
            candidates = generated
        return candidates[rng.integers(len(candidates))]

    def pick_style_samples(self, writer_id: int, avoided_chars: set, rng: np.random.Generator,
                           count: int = STYLE_SAMPLE_COUNT) -> list[int]:
        """count of the writer's own samples of characters not in avoided_chars (fewer if they
        have fewer)."""
        pool = [index for index in self.char_data.get_own_indices(writer_id)
                if self.char_data.get_char_id(index) not in avoided_chars]
        if not pool:
            return []
        return [pool[position] for position in rng.choice(len(pool), size=min(count, len(pool)), replace=False)]

    @staticmethod
    def _pick_group_name(rng, names: list[str]) -> str:
        shares = np.array([cs2.GROUP_SHARES[name] for name in names])
        return names[rng.choice(len(names), p=shares / shares.sum())]


# ---- writing data files ----------------------------------------------------------------------------
def pack_samples(points_list: list[np.ndarray], stroke_ids_list: list[np.ndarray]):
    """Samples of different lengths -> (points (N, MAX_POINTS, 2) float32, stroke ids
    (N, MAX_POINTS) int16 padded with -1, point counts (N,) int32)."""
    counts = np.array([len(points) for points in points_list], np.int32)
    points = np.zeros((len(points_list), MAX_POINTS, 2), np.float32)
    stroke_ids = np.full((len(points_list), MAX_POINTS), -1, np.int16)
    for row, (sample_points, sample_stroke_ids) in enumerate(zip(points_list, stroke_ids_list)):
        points[row, : len(sample_points)] = sample_points
        stroke_ids[row, : len(sample_points)] = sample_stroke_ids
    return points, stroke_ids, counts


def save_npz_with_digest(path: str, **arrays) -> str:
    """Save the arrays (compressed) and return the file's sha256."""
    np.savez_compressed(path, **arrays)
    return file_sha256(path)


def save_labelled_samples(samples: list[dict], out_npz: str) -> tuple[list[str], list[str], str]:
    """(chars, writers, the npz's sha256): samples {"strokes", "char", "writer"} packed, with
    character and writer indices into the sorted lists returned."""
    points, stroke_ids, counts = pack_samples(
        [np.concatenate(sample["strokes"]) for sample in samples],
        [np.repeat(np.arange(len(sample["strokes"])), [len(stroke) for stroke in sample["strokes"]]) for sample in samples])
    chars = sorted({sample["char"] for sample in samples})
    writers = sorted({sample["writer"] for sample in samples})
    char_ids = {char: index for index, char in enumerate(chars)}
    writer_ids = {writer: index for index, writer in enumerate(writers)}
    digest = save_npz_with_digest(out_npz, pts=points, sids=stroke_ids, n=counts,
                                  char=np.array([char_ids[sample["char"]] for sample in samples], np.int32),
                                  writer=np.array([writer_ids[sample["writer"]] for sample in samples], np.int32))
    return chars, writers, digest
