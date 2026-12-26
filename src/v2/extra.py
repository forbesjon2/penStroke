r"""More open data for line 2.x: single characters from sources beyond the glyph bank's (all Tier A).

* PluColl letters (CC BY 4.0, https://zenodo.org/records/7894283). Letters cut from the real words
  of data/processed/words_plucoll.npz (src/pipeline/parse_plucoll.py), only where the letter is
  whole pen-down strokes, not a piece cut out of a joined (cursive) stroke: printed letters as
  they come in words, at their real size and height on the word's baseline. The tablet sampled
  at 100 Hz, several times denser than the UJI tablet, so each writer's points are thinned to the
  UJI writers' spacing. Every whole letter is kept, many per writer: training picks a writer
  first and then one of their samples (src/v2/char_data.TrainingSampler.pick_group), so a writer with many
  samples gets more variety, not more weight. The writers keep their PluColl split (train, val);
  the test-split writers are left out.
* Omniglot (MIT, https://github.com/brendenlake/omniglot). 20 people each drew the 24 Greek and
  the 26 Latin lower-case letters with a mouse, copying a printed model. The drawer number is
  the same person across an alphabet (it explains 30-84% of the variance in size, time and point
  count against ~6% by chance), so each drawer is a writer. There is no baseline: each drawing
  is placed on its character's median extent in the data (Latin: the UJI writers; Greek: the
  glyph bank's built Greek). Mouse paths are stair-stepped: resampled to the UJI spacing and
  lightly smoothed. All are train writers.

Every sample is read by the audit's fold recognizers (src/pipeline/audit.FoldEnsemble; none saw
these writers) and dropped under the audit's rule for "extremely bad".

    python -m src.v2.extra      # -> data/processed/v2_extra.npz, v2_extra.json
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import time
from dataclasses import dataclass

import numpy as np

from src.eval import recognizer as rz
from src.glyphbank.bank import GlyphBank
from src.paths import PROCESSED_DIR, RAW_DIR, json_path_for
from src.seeds import make_rng
from src.strokes import align_left, resample_stroke, smooth_stroke, thin_strokes
from src.v2 import data as v2_data
from src.v2.char_data import save_labelled_samples
from src.v2.encoding import MAX_POINTS

OUT_NPZ = os.path.join(PROCESSED_DIR, "v2_extra.npz")
OUT_JSON = json_path_for(OUT_NPZ)
OMNIGLOT_DIR = os.path.join(RAW_DIR, "omniglot", "x", "strokes_background")

SOURCES = {
    "plucoll-1994": {"url": "https://zenodo.org/records/7894283", "license": "CC BY 4.0", "tier": "A",
                     "kind": "online", "citation": "L. Schomaker, PluColl - The UNIPEN/NICI/HP data collection "
                     "of Summer/Autumn 1994, Zenodo, doi:10.5281/zenodo.7894283"},
    "omniglot": {"url": "https://github.com/brendenlake/omniglot", "license": "MIT", "tier": "A",
                 "kind": "online (mouse)", "citation": "B. M. Lake, R. Salakhutdinov, J. B. Tenenbaum, "
                 "Human-level concept learning through probabilistic program induction, Science 350, 2015"},
}
MAX_PER_WRITER_CHAR: int | None = None     # most samples of one letter per writer (None: all)
OMNIGLOT_GREEK = "αβγδεζηθικλμνξοπρστυφχψω"          # Omniglot's Greek character01..24
OMNIGLOT_LATIN = "abcdefghijklmnopqrstuvwxyz"         # Omniglot's Latin character01..26
CAP_HEIGHT = 700.0


# ---- shared ---------------------------------------------------------------------------------------
def measure_uji_point_spacing(bank: GlyphBank) -> float:
    """Median distance between pen-down points of the UJI writers (font units)."""
    return float(np.median([bank.measure_point_spacing(writer) for writer in bank.writers
                            if "UJI" in writer or "UPV" in writer]))


def measure_vertical_extent(points: np.ndarray, cap_height: float) -> tuple[float, float]:
    """(top, bottom) of the points in CAP_HEIGHT units."""
    return points[:, 1].min() * CAP_HEIGHT / cap_height, points[:, 1].max() * CAP_HEIGHT / cap_height


def get_median_extents(extents: dict[str, list]) -> dict[str, tuple[float, float]]:
    return {char: tuple(np.median(np.array(values), axis=0)) for char, values in extents.items()}


def measure_own_extents(bank: GlyphBank, chars: str) -> dict[str, tuple[float, float]]:
    """Median (top, bottom) of each character in cap-700 units, from the writers' own samples."""
    extents = collections.defaultdict(list)
    for writer in bank.writers:
        cap_height = None
        for char, indices in bank.get_samples_by_char(writer).items():
            if char not in chars:
                continue
            cap_height = cap_height or bank.measure_style(writer).cap_height
            extents[char] += [measure_vertical_extent(bank.get_sample_points(index), cap_height) for index in indices]
    return get_median_extents(extents)


def measure_built_extents(bank: GlyphBank, chars: str) -> dict[str, tuple[float, float]]:
    """Median (top, bottom) of each character in cap-700 units, from the glyph bank's built
    characters (v2_chars.npz)."""
    extents = collections.defaultdict(list)
    with np.load(v2_data.OUT_NPZ) as stored:        # read each array once (NpzFile reloads on access)
        arrays = {key: stored[key] for key in ("own", "char", "writer", "pts", "n")}
    with open(json_path_for(v2_data.OUT_NPZ)) as file:
        info = json.load(file)
    for index in np.flatnonzero(~arrays["own"]):
        char = info["chars"][arrays["char"][index]]
        if char in chars:
            writer = info["writers"][arrays["writer"][index]]
            points = arrays["pts"][index, : arrays["n"][index]]
            extents[char].append(measure_vertical_extent(points, bank.measure_style(writer).cap_height))
    return get_median_extents(extents)


# ---- PluColl letters ------------------------------------------------------------------------------
@dataclass
class PlucollLetters:
    """Whole letters cut from PluColl's words: (writer, char) -> [strokes], each writer's point
    spacing and split, and why letters were dropped."""
    found: dict
    point_gaps: dict
    split_of: dict
    drop_reasons: collections.Counter


def load_plucoll_words():
    with np.load(os.path.join(PROCESSED_DIR, "words_plucoll.npz")) as stored:
        arrays = {key: stored[key] for key in ("pts", "char_of_point", "stroke_ids", "whole")}
    with open(os.path.join(PROCESSED_DIR, "words_plucoll.json")) as file:
        return arrays, json.load(file)["words"]


def cut_whole_letters() -> PlucollLetters:
    """Every letter of the non-test words that is whole pen-down strokes."""
    arrays, words = load_plucoll_words()
    letters = PlucollLetters(collections.defaultdict(list), collections.defaultdict(list),
                             {word["writer"]: word["split"] for word in words}, collections.Counter())
    for word_index, word in enumerate(words):
        if word["split"] == "test":
            continue
        point_count = word["n_points"]
        char_of_point = arrays["char_of_point"][word_index, :point_count]
        for char_index, char in enumerate(word["text"]):
            is_in_char = char_of_point == char_index
            if not is_in_char.any():
                continue
            if not arrays["whole"][word_index, :point_count][is_in_char].all():
                letters.drop_reasons["cut from a joined stroke"] += 1
                continue
            points = arrays["pts"][word_index, :point_count][is_in_char].astype(np.float64)
            stroke_ids = arrays["stroke_ids"][word_index, :point_count][is_in_char]
            strokes = [points[stroke_ids == stroke_id] for stroke_id in dict.fromkeys(stroke_ids.tolist())]
            letters.found[(word["writer"], char)].append(strokes)
            for stroke in strokes:
                if len(stroke) > 1:
                    letters.point_gaps[word["writer"]] += np.hypot(*np.diff(stroke, axis=0).T).tolist()
    return letters


def get_drop_reason(strokes: list[np.ndarray], char: str) -> str | None:
    """Why a cut letter is dropped (too small, too big, too long), or None to keep it."""
    points = np.concatenate(strokes)
    height, width = np.ptp(points[:, 1]), np.ptp(points[:, 0])
    if height < 0.05 * CAP_HEIGHT and char not in "-.":
        return "too small"
    if width > 2.0 * CAP_HEIGHT or height > 2.2 * CAP_HEIGHT:
        return "too big"
    if len(points) > MAX_POINTS:
        return "too long"
    return None


def cut_plucoll_letters(point_spacing: float, seed: int = 0):
    """(samples, drop reasons, each writer's thinning factor): PluColl's whole letters, thinned to
    `point_spacing`."""
    letters = cut_whole_letters()
    drop_reasons = letters.drop_reasons
    thinning = {writer: max(1, round(float(point_spacing / max(np.median([gap for gap in gaps if gap > 0]), 1e-6))))
                for writer, gaps in letters.point_gaps.items()}
    samples = []
    for (writer, char), items in sorted(letters.found.items()):
        rng = make_rng(seed, writer, char, "plc-letters")
        if MAX_PER_WRITER_CHAR and len(items) > MAX_PER_WRITER_CHAR:
            drop_reasons[f"over {MAX_PER_WRITER_CHAR} per writer and letter"] += len(items) - MAX_PER_WRITER_CHAR
            items = [items[index] for index in sorted(rng.choice(len(items), MAX_PER_WRITER_CHAR, replace=False))]
        for strokes in items:
            strokes = thin_strokes(strokes, thinning[writer])
            reason = get_drop_reason(strokes, char)
            if reason:
                drop_reasons[reason] += 1
                continue
            samples.append({"strokes": strokes, "char": char, "writer": writer, "split": letters.split_of[writer],
                            "source": "plucoll-1994"})
    return samples, dict(drop_reasons), {writer: thinning[writer] for writer in sorted(thinning)}


# ---- Omniglot -------------------------------------------------------------------------------------
def load_omniglot_strokes(path: str) -> list[np.ndarray]:
    """[x, y] strokes, y down (the files are y up). Times are dropped (the model has none)."""
    strokes, current = [], []
    with open(path) as file:
        for line in file:
            line = line.strip()
            if line == "START":
                continue
            if line == "BREAK":
                if current:
                    strokes.append(np.array(current))
                current = []
                continue
            x, y, _ = map(float, line.split(","))
            current.append((x, -y))
    if current:
        strokes.append(np.array(current))
    return strokes


def place_on_extent(strokes: list[np.ndarray], extent: tuple[float, float], point_spacing: float) -> list[np.ndarray]:
    """The drawing scaled to span the extent's (top, bottom), left edge at 0, resampled to
    `point_spacing` and smoothed."""
    top, bottom = extent
    points = np.concatenate(strokes)
    scale = (bottom - top) / np.ptp(points[:, 1])
    y_min, x_min = points[:, 1].min(), points[:, 0].min()
    return [smooth_stroke(resample_stroke(np.c_[(stroke[:, 0] - x_min) * scale, (stroke[:, 1] - y_min) * scale + top],
                                          point_spacing)) for stroke in strokes]


def load_omniglot_letters(bank: GlyphBank, point_spacing: float):
    """(samples, drop reasons): Omniglot's Latin and Greek letters, each drawer a writer."""
    drop_reasons = collections.Counter()
    samples = []
    for alphabet, letters, extents in (("Latin", OMNIGLOT_LATIN, measure_own_extents(bank, OMNIGLOT_LATIN)),
                                       ("Greek", OMNIGLOT_GREEK, measure_built_extents(bank, OMNIGLOT_GREEK))):
        folders = sorted(os.listdir(os.path.join(OMNIGLOT_DIR, alphabet)))
        assert len(folders) == len(letters), (alphabet, len(folders))
        for folder, char in zip(folders, letters):
            if char not in extents:
                drop_reasons["no extent"] += 1
                continue
            for path in sorted(glob.glob(os.path.join(OMNIGLOT_DIR, alphabet, folder, "*.txt"))):
                drawer = int(os.path.basename(path)[:-4].split("_")[1])
                strokes = [stroke for stroke in load_omniglot_strokes(path) if len(stroke)]
                if not strokes:
                    drop_reasons["empty"] += 1
                    continue
                if np.ptp(np.concatenate(strokes)[:, 1]) < 1e-6:
                    drop_reasons["flat"] += 1
                    continue
                strokes = place_on_extent(strokes, extents[char], point_spacing)
                if sum(len(stroke) for stroke in strokes) > MAX_POINTS:
                    drop_reasons["too long"] += 1
                    continue
                samples.append({"strokes": strokes, "char": char, "writer": f"omg_{alphabet.lower()}_{drawer:02d}",
                                "split": "train", "source": "omniglot"})
    return samples, dict(drop_reasons)


# ---- build ----------------------------------------------------------------------------------------
def judge_samples(samples: list[dict], device: str):
    """(reading per source, the samples judged extremely bad, is bad per sample): read by the
    audit's fold recognizers, which never saw these writers."""
    from src.pipeline.audit import FoldEnsemble
    ensemble = FoldEnsemble(device)
    images = np.stack([rz.draw_image(sample["strokes"], CAP_HEIGHT) for sample in samples])
    label_probabilities, read_as, is_bad = ensemble.judge_images(images, [sample["char"] for sample in samples])
    reading = {}
    for source in SOURCES:
        is_from_source = np.array([sample["source"] == source for sample in samples])
        if is_from_source.any():
            reading[source] = {
                "samples": int(is_from_source.sum()),
                "strict": round(float(np.mean([read_as[index] == samples[index]["char"]
                                               for index in np.flatnonzero(is_from_source)])), 4),
                "label_group_p_over_half": round(float(np.mean(label_probabilities[is_from_source] >= 0.5)), 4),
                "extremely_bad": int(is_bad[is_from_source].sum())}
    dropped = [{"writer": sample["writer"], "char": sample["char"], "source": sample["source"],
                "p_label": round(float(label_probabilities[index]), 4), "read_as": read_as[index]}
               for index, sample in enumerate(samples) if is_bad[index]]
    return reading, dropped, is_bad


def build(out_npz: str = OUT_NPZ, device: str = "cpu") -> dict:
    """Cut, read and save the extra samples (out_npz and its .json); returns the json's contents."""
    started = time.time()
    bank = GlyphBank()
    point_spacing = measure_uji_point_spacing(bank)
    plucoll, plucoll_drops, plucoll_thinning = cut_plucoll_letters(point_spacing)
    omniglot, omniglot_drops = load_omniglot_letters(bank, point_spacing)
    samples = plucoll + omniglot
    print(f"{len(plucoll)} PluColl letters, {len(omniglot)} Omniglot letters (UJI point spacing {point_spacing:.1f}) "
          f"[{time.time() - started:.0f}s]", flush=True)
    reading, dropped_bad, is_bad = judge_samples(samples, device)
    samples = [sample for index, sample in enumerate(samples) if not is_bad[index]]
    chars, writers, digest = save_labelled_samples([{**sample, "strokes": align_left(sample["strokes"])} for sample in samples],
                                                   out_npz)
    split = {sample["writer"]: sample["split"] for sample in samples}
    by_source_split = collections.Counter((sample["source"], sample["split"]) for sample in samples)
    info = {"manifest": {"built": time.strftime("%Y-%m-%d"), "sources": SOURCES, "samples": len(samples),
                         "npz_sha256": digest,
                         "per_source_split": {f"{source}/{split_name}": count
                                              for (source, split_name), count in sorted(by_source_split.items())},
                         "uji_point_spacing": point_spacing, "plucoll_thinning": plucoll_thinning,
                         "dropped": {"plucoll": plucoll_drops, "omniglot": omniglot_drops,
                                     "extremely_bad": len(dropped_bad)},
                         "reading": reading, "per_writer_char_max": MAX_PER_WRITER_CHAR},
            "chars": chars, "writers": writers, "split": split,
            "source": {writer: next(sample["source"] for sample in samples if sample["writer"] == writer)
                       for writer in writers},
            "extremely_bad": dropped_bad}
    with open(json_path_for(out_npz), "w") as file:
        json.dump(info, file, ensure_ascii=False, indent=1)
    print(f"{len(samples)} samples kept from {len(writers)} writers; read by the fold recognizers: {reading}; "
          f"{dict(by_source_split)} [{time.time() - started:.0f}s]")
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    build(device=parser.parse_args().device)


if __name__ == "__main__":
    main()
