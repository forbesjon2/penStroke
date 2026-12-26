"""PluColl (UNIPEN/NICI/HP, 1994): real online words with human per-letter labels -> word runs.

Source (CC BY 4.0, https://zenodo.org/records/7894283), in data/raw/plucoll/:
  Plucoll-hwr-lbl/<writer>/<set>/<writer>-<set>-<nnn>-<word>.hwr   one row per sample at 100 Hz:
      x y z, tablet units (50 per mm), y up, z 0 = pen up (still sampled), 100 = pen down
  ....lbl   one row per labelled piece: token, first row, row count, confidence. A letter
      written in several strokes (i and its dot, t and its bar) has a row per stroke; "_" and "~"
      mark connecting strokes and noise; a few tokens name two letters ("tt", "ch").
  plucoll/<writer>/*.dat   UNIPEN headers: the writer's self-declared .STYLE, hand, age.

Each kept word becomes a run: points in font units (baseline 0, y down, TARGET_CAP per cap
height), a character index per point, stroke ids, times in seconds. Letters are emitted in text
order: a pen-down stroke that runs on from one letter into the next (cursive) is cut where the
letter changes, and a stroke added to an earlier letter later on (an i dot or t bar made at the
end of the word) is moved to right after that letter. A character changes only at a stroke start,
so a cut stroke becomes a jump of zero length. Line 2.x takes the letters that are whole pen-down
strokes from these runs (src/v2/extra.py).

python -m src.pipeline.parse_plucoll  ->  data/processed/words_plucoll.npz, words_plucoll.json
"""
from __future__ import annotations

import collections
import glob
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from typing import NamedTuple

import numpy as np

from src.paths import PROCESSED_DIR, RAW_DIR, file_sha256
from src.pipeline.normalize import TARGET_CAP, split_writers

PLUCOLL_DIR = os.path.join(RAW_DIR, "plucoll")

SOURCE = {
    "id": "plucoll-1994",
    "url": "https://zenodo.org/records/7894283",
    "license": "CC BY 4.0",
    "tier": "A",
    "kind": "online",
    "citation": "L. Schomaker. PluColl - The UNIPEN/NICI/HP data collection of Summer/Autumn 1994. "
                "Zenodo, doi:10.5281/zenodo.7894283.",
}
SAMPLE_RATE_HZ = 100.0
REORDER_LIFT = 0.15          # seconds between pieces whose order was changed (no real time exists)
MAX_POINTS = 700             # same cap as the composed runs (attention memory is O(T^2))
BASELINE_LETTERS = set("abcdehiklmnorstuvwxz")   # letters that sit on the baseline (f, g, j, p, q, y may not)
ASCENDER_LETTERS = set("bdhkl")
X_HEIGHT_LETTERS = set("acemnorsuvwxz")
LOWERCASE_WORD = re.compile(r"^[a-z]+$")
MIN_LETTERS_FOR_SCALE = 20   # ascender and x-height letters a writer needs to be scaled


def load_hwr_rows(path: str) -> np.ndarray:
    return np.loadtxt(path, dtype=np.float64, ndmin=2)


def load_labels(path: str) -> list[tuple[str, int, int]]:
    """(token, first row, row count) per labelled piece, by first row; empty without a file."""
    labels = []
    if not os.path.exists(path):
        return labels
    with open(path, encoding="latin-1") as file:
        for line in file:
            fields = line.split()
            if len(fields) >= 3:
                labels.append((fields[0], int(fields[1]), int(fields[2])))
    return sorted(labels, key=lambda label: label[1])


def load_writer_styles() -> dict[str, str]:
    """Self-declared .STYLE per writer (lower-case writer name -> CURSIVE / MIXED / PRINT)."""
    styles = {}
    for folder in glob.glob(os.path.join(PLUCOLL_DIR, "plucoll", "*", "")):
        writer = os.path.basename(folder.rstrip(os.sep)).lower()
        for header in sorted(glob.glob(os.path.join(folder, "*.dat"))):
            with open(header, encoding="latin-1") as file:
                for line in file:
                    if line.startswith(".STYLE"):
                        styles[writer] = line.split()[1].upper()
                        break
            if writer in styles:
                break
    return styles


# ---- letters ----------------------------------------------------------------------------------
def list_pen_down_runs(is_down: np.ndarray) -> list[np.ndarray]:
    """The row indices of each pen-down stroke."""
    runs = []
    row, count = 0, len(is_down)
    while row < count:
        if is_down[row]:
            start = row
            while row < count and is_down[row]:
                row += 1
            runs.append(np.arange(start, row))
        else:
            row += 1
    return runs


def get_distance_to_letter(center_x: float, lefts: np.ndarray, rights: np.ndarray, letter: int) -> float:
    return max(lefts[letter] - center_x, center_x - rights[letter], 0.0)


class LetterAssigner:
    """Works out which letter of a word each tablet row belongs to (-1 = pen up), from the
    word's labels."""

    def __init__(self, word: str, rows: np.ndarray):
        self.word, self.rows = word, rows
        self.is_down = rows[:, 2] > 0
        self.owner = np.full(len(rows), -1)
        self.lefts = np.full(len(word), np.inf)
        self.rights = np.full(len(word), -np.inf)
        ys = rows[self.is_down, 1]
        self.half_x_height = max(np.percentile(ys, 90) - np.percentile(ys, 10), 1.0) * 0.5 if len(ys) else 1.0

    def assign(self, labels) -> tuple[np.ndarray | None, str]:
        """Letter index per row, or (None, why the word is dropped)."""
        tokens = [(token, first, count) for token, first, count in labels if token not in ("_", "~")]
        if any(len(token) != 1 for token, _, _ in tokens):
            return None, "two-letter label"
        set_aside, last_letter = self.assign_in_order(tokens)
        if last_letter != len(self.word) - 1:
            return None, "labels don't cover the word"
        reason = self.assign_set_aside(set_aside)
        if reason:
            return None, reason
        if (self.owner[self.is_down] >= 0).mean() < 0.6:
            return None, "under 60% of the ink labelled"
        reason = self.assign_unlabelled()
        if reason:
            return None, reason
        if len(np.unique(self.owner[self.is_down])) != len(self.word):
            return None, "a letter with no ink of its own (overlapping labels)"
        return self.owner, ""

    def assign_in_order(self, tokens) -> tuple[list, int]:
        """Label pieces that fit the word's next letter or the current one; the others are set
        aside (strokes made later). Returns (set aside, the last letter reached)."""
        word, rows, letter = self.word, self.rows, -1
        set_aside = []
        for token, first, count in tokens:
            indices = np.arange(max(first, 0), min(first + count, len(rows)))
            indices = indices[self.is_down[indices]] if len(indices) else indices
            if len(indices) == 0:
                continue
            left, right = rows[indices, 0].min(), rows[indices, 0].max()
            is_next = letter + 1 < len(word) and word[letter + 1] == token
            is_same = letter >= 0 and word[letter] == token
            if is_next and is_same:          # a doubled letter (gg) or a second stroke of this one
                is_new = left > self.rights[letter] - 0.3 * self.half_x_height
            elif is_next:
                is_new = True
            elif is_same:
                is_new = False
            else:
                set_aside.append((token, indices, left, right))
                continue
            if is_new:
                letter += 1
            self.owner[indices] = np.where(self.owner[indices] < 0, letter, self.owner[indices])
            self.lefts[letter], self.rights[letter] = min(self.lefts[letter], left), max(self.rights[letter], right)
        return set_aside, letter

    def assign_set_aside(self, set_aside) -> str:
        """Strokes made later (i dots, t bars): over the nearest such letter. Why not, or ""."""
        for token, indices, left, right in set_aside:
            candidates = [letter for letter in range(len(self.word)) if self.word[letter] == token]
            if not candidates:
                return "label not in word"
            center_x = (left + right) / 2
            nearest = min(candidates, key=lambda letter: get_distance_to_letter(center_x, self.lefts, self.rights, letter))
            self.owner[indices] = np.where(self.owner[indices] < 0, nearest, self.owner[indices])
        return ""

    def assign_unlabelled(self) -> str:
        """Unlabelled pen-down rows: within a stroke, the next labelled letter (a lead-in), else
        the previous one (a tail); a stroke with no label at all goes with the letter it sits
        over. Why not, or ""."""
        owner = self.owner
        for stroke in list_pen_down_runs(self.is_down):
            letters = owner[stroke]
            if (letters >= 0).any():
                next_letter = -1
                for index in range(len(stroke) - 1, -1, -1):
                    if letters[index] >= 0:
                        next_letter = letters[index]
                    elif next_letter >= 0:
                        owner[stroke[index]] = next_letter
                previous_letter = -1
                for index in range(len(stroke)):
                    if owner[stroke[index]] >= 0:
                        previous_letter = owner[stroke[index]]
                    else:
                        owner[stroke[index]] = previous_letter
            else:
                points = self.rows[stroke, :2]
                travel = np.hypot(*np.diff(points, axis=0).T).sum() if len(points) > 1 else 0.0
                if travel > 1.5 * self.half_x_height:
                    return "long unlabelled stroke"
                center_x = points[:, 0].mean()
                owner[stroke] = min(range(len(self.word)),
                                    key=lambda letter: get_distance_to_letter(center_x, self.lefts, self.rights, letter))
        return ""


# ---- runs ---------------------------------------------------------------------------------------
class WordRun(NamedTuple):
    """Points (tablet units, y down), letter per point, piece ids, times, and per point whether its
    piece is a whole pen-down stroke (not cut out of a joined one)."""
    points: np.ndarray
    char_of_point: np.ndarray
    stroke_ids: np.ndarray
    times: np.ndarray
    is_whole: np.ndarray


def list_pieces(is_down: np.ndarray, owner: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """(letter, rows) of each pen-down run of one letter, in writing order."""
    pieces = []
    row, count = 0, len(is_down)
    while row < count:
        if is_down[row]:
            start = row
            while row + 1 < count and is_down[row + 1] and owner[row + 1] == owner[start]:
                row += 1
            pieces.append((int(owner[start]), np.arange(start, row + 1)))
        row += 1
    return pieces


def build_word_run(rows: np.ndarray, owner: np.ndarray) -> WordRun:
    """The word's pieces in text order, timed: real time between pieces that keep their order."""
    is_down = rows[:, 2] > 0
    count = len(rows)
    pieces = list_pieces(is_down, owner)
    order = sorted(range(len(pieces)), key=lambda index: (pieces[index][0], pieces[index][1][0]))
    points, char_of_point, stroke_ids, times, is_whole = [], [], [], [], []
    time_cursor, last_row = 0.0, None
    for new_id, index in enumerate(order):
        letter, indices = pieces[index]
        if last_row is None:
            gap = 0.0
        elif indices[0] > last_row:
            gap = (indices[0] - last_row) / SAMPLE_RATE_HZ            # real time, pen lift included
        else:
            gap = REORDER_LIFT
        piece_times = time_cursor + gap + (indices - indices[0]) / SAMPLE_RATE_HZ
        points.append(np.c_[rows[indices, 0], -rows[indices, 1]])
        char_of_point.append(np.full(len(indices), letter))
        stroke_ids.append(np.full(len(indices), new_id))
        times.append(piece_times)
        is_whole.append(np.full(len(indices), (indices[0] == 0 or not is_down[indices[0] - 1])
                                and (indices[-1] == count - 1 or not is_down[indices[-1] + 1])))
        time_cursor, last_row = piece_times[-1], indices[-1]
    return WordRun(np.concatenate(points), np.concatenate(char_of_point), np.concatenate(stroke_ids),
                   np.concatenate(times), np.concatenate(is_whole))


def fit_baseline(points: np.ndarray, char_of_point: np.ndarray, word: str):
    """Baseline as a line y = offset + slope x (y down) through the bottoms of baseline letters:
    (offset, slope), or None."""
    xs, ys = [], []
    for index, char in enumerate(word):
        if char in BASELINE_LETTERS and (char_of_point == index).any():
            letter_points = points[char_of_point == index]
            xs.append(letter_points[:, 0].mean())
            ys.append(np.percentile(letter_points[:, 1], 92))
    if not xs:
        return None
    xs, ys = np.array(xs), np.array(ys)
    if len(xs) >= 3 and np.ptp(xs) > 0:
        slope, offset = np.polyfit(xs, ys, 1)
        residuals = ys - (offset + slope * xs)
        is_kept = np.abs(residuals) <= max(2.5 * np.median(np.abs(residuals)), 1e-6)
        if is_kept.sum() >= 3:
            slope, offset = np.polyfit(xs[is_kept], ys[is_kept], 1)
        slope = float(np.clip(slope, -0.18, 0.18))
        offset = float(np.median(ys - slope * xs))
    else:
        slope, offset = 0.0, float(np.median(ys))
    return offset, slope


def level_on_baseline(points: np.ndarray, offset: float, slope: float) -> np.ndarray:
    """Rotate so the baseline is horizontal, then put it at y = 0 (y down)."""
    angle = np.arctan(slope)
    cosine, sine = np.cos(-angle), np.sin(-angle)
    x, y = points[:, 0], points[:, 1] - offset
    return np.c_[cosine * x - sine * y, sine * x + cosine * y]


def measure_target_heights() -> tuple[float, float]:
    """Median height above the baseline of ascender letters (b d h k l) and of x-height letters in
    the UJI samples, in font units: PluColl writers are scaled to the same proportions."""
    with open(os.path.join(PROCESSED_DIR, "meta.json")) as file:
        meta = json.load(file)
    points = np.load(os.path.join(PROCESSED_DIR, "dataset.npz"))["pts"]
    ascender_tops, x_height_tops = [], []
    for index, sample in enumerate(meta):
        if sample["source"].startswith("uji") and sample["char"] in ASCENDER_LETTERS | X_HEIGHT_LETTERS:
            sample_points = points[index][~np.isnan(points[index][:, 0])]
            (ascender_tops if sample["char"] in ASCENDER_LETTERS else x_height_tops).append(-sample_points[:, 1].min())
    return float(np.median(ascender_tops)), float(np.median(x_height_tops))


# ---- words ----------------------------------------------------------------------------------------
@dataclass
class ParsedWord:
    writer: str
    set_name: str
    text: str
    run: WordRun             # points levelled on the baseline
    pen_downs: int           # pen-down strokes as written


def parse_word_file(path: str, drop_reasons: collections.Counter) -> ParsedWord | None:
    """One .hwr file's word, or None (the reason counted)."""
    fields = os.path.basename(path)[:-4].split("-", 3)
    if len(fields) != 4:
        drop_reasons["file name"] += 1
        return None
    writer, set_name, _, word = fields
    if not LOWERCASE_WORD.match(word):
        drop_reasons["not a-z"] += 1
        return None
    labels = load_labels(path[:-4] + ".lbl")
    if not labels:
        drop_reasons["no labels"] += 1
        return None
    rows = load_hwr_rows(path)
    if rows.shape[1] < 3 or not (rows[:, 2] > 0).any():
        drop_reasons["no ink"] += 1
        return None
    owner, reason = LetterAssigner(word, rows).assign(labels)
    if owner is None:
        drop_reasons[reason] += 1
        return None
    run = build_word_run(rows, owner)
    baseline = fit_baseline(run.points, run.char_of_point, word)
    if baseline is None:
        drop_reasons["no baseline letters"] += 1
        return None
    is_down = (rows[:, 2] > 0).astype(int)
    return ParsedWord(writer.lower(), set_name, word, run._replace(points=level_on_baseline(run.points, *baseline)),
                      int(is_down[0] + (np.diff(is_down) == 1).sum()))


def measure_letter_top(word: ParsedWord, letter: int) -> float:
    return -np.percentile(word.run.points[word.run.char_of_point == letter, 1], 3)


def mark_capitals(words: list[ParsedWord], drop_reasons: collections.Counter) -> None:
    """The prompts are lower case, but some writers wrote words in capitals (ESSAY) or began
    names with one (Oxford). A letter whose lower case is x-height but whose top reaches the
    writer's ascender height is a capital. (b d h k l can't be told apart by height.)"""
    ascender_median = {}
    for writer in {word.writer for word in words}:
        tops = [measure_letter_top(word, index) for word in words if word.writer == writer
                for index, char in enumerate(word.text) if char in ASCENDER_LETTERS]
        if len(tops) >= MIN_LETTERS_FOR_SCALE:
            ascender_median[writer] = float(np.median(tops))
    for word in words:
        if word.writer not in ascender_median:
            continue
        ascender = ascender_median[word.writer]
        x_height_tops = [(index, measure_letter_top(word, index)) for index, char in enumerate(word.text) if char in X_HEIGHT_LETTERS]
        if not x_height_tops:
            continue
        if np.median([top for _, top in x_height_tops]) > 0.8 * ascender:
            word.text = word.text.upper()
            drop_reasons["kept: written in capitals"] += 1
        elif word.text[0] in X_HEIGHT_LETTERS and x_height_tops[0][0] == 0 and x_height_tops[0][1] > 0.8 * ascender and \
                (len(x_height_tops) < 2 or np.median([top for _, top in x_height_tops[1:]]) < 0.65 * ascender):
            word.text = word.text[0].upper() + word.text[1:]
            drop_reasons["kept: capital first letter"] += 1


def measure_writer_scales(words: list[ParsedWord], targets: tuple[float, float]) -> dict[str, float]:
    """Per writer: the scale that brings their lower-case ascender and x-height letters to the
    UJI proportions (writers with too few such letters are left out)."""
    ascender_target, x_height_target = targets
    tops = collections.defaultdict(lambda: ([], []))
    for word in words:
        for index, char in enumerate(word.text):
            if char in ASCENDER_LETTERS or char in X_HEIGHT_LETTERS:
                tops[word.writer][0 if char in ASCENDER_LETTERS else 1].append(measure_letter_top(word, index))
    scales = {}
    for writer, (ascender_tops, x_height_tops) in tops.items():
        if len(ascender_tops) >= MIN_LETTERS_FOR_SCALE and len(x_height_tops) >= MIN_LETTERS_FOR_SCALE:
            scales[writer] = float(np.sqrt((ascender_target / np.median(ascender_tops)) * (x_height_target / np.median(x_height_tops))))
    return scales


def get_size_problem(points: np.ndarray, text: str) -> str | None:
    """Why a scaled word is dropped (stray ink, too long), or None to keep it."""
    height = np.ptp(points[:, 1])
    if not (0.4 * TARGET_CAP <= height <= 4.5 * TARGET_CAP) or points[:, 0].max() > 1400 * len(text):
        return "outsized (stray ink)"
    if len(points) > MAX_POINTS:
        return f"over {MAX_POINTS} points"
    return None


def scale_words(words: list[ParsedWord], scales: dict, styles: dict, drop_reasons: collections.Counter):
    """(kept runs, their metadata): each word scaled to font units, left edge at 0."""
    split_of = {writer: split for split, writers in split_writers(sorted(scales)).items() for writer in writers}
    kept, meta = [], []
    for word in words:
        if word.writer not in scales:
            drop_reasons["writer too few letters"] += 1
            continue
        points = word.run.points * scales[word.writer]
        points[:, 0] -= points[:, 0].min()
        problem = get_size_problem(points, word.text)
        if problem:
            drop_reasons[problem] += 1
            continue
        run = word.run
        kept.append(WordRun(points.astype(np.float32), run.char_of_point.astype(np.int16), run.stroke_ids.astype(np.int32),
                            run.times.astype(np.float32), run.is_whole))
        meta.append({"text": word.text, "writer": f"plc_{word.writer}", "set": word.set_name, "style": styles.get(word.writer, "?"),
                     "split": split_of[word.writer], "source": SOURCE["id"], "license": SOURCE["license"],
                     "tier": SOURCE["tier"], "kind": SOURCE["kind"], "n_points": len(points),
                     "n_strokes": int(run.stroke_ids.max() + 1), "pen_downs": word.pen_downs, "real_timing": True})
    return kept, meta, split_of


def save_runs(kept: list[WordRun], out_path: str) -> int:
    """Save the runs padded to the longest; its point count."""
    max_points = max(len(run.points) for run in kept)
    count = len(kept)
    points = np.full((count, max_points, 2), np.nan, np.float32)
    char_of_point = np.full((count, max_points), -1, np.int16)
    stroke_ids = np.full((count, max_points), -1, np.int32)
    times = np.full((count, max_points), np.nan, np.float32)
    is_whole = np.zeros((count, max_points), bool)          # the point's piece is a whole pen-down stroke
    for index, run in enumerate(kept):
        length = len(run.points)
        points[index, :length], char_of_point[index, :length] = run.points, run.char_of_point
        stroke_ids[index, :length], times[index, :length], is_whole[index, :length] = run.stroke_ids, run.times, run.is_whole
    np.savez_compressed(out_path, pts=points, char_of_point=char_of_point, stroke_ids=stroke_ids, t=times,
                        whole=is_whole, max_pts=np.array([max_points]))
    return max_points


def build(out_dir: str = PROCESSED_DIR) -> dict:
    """Parse every PluColl word file and save words_plucoll.npz and .json in out_dir; returns the json."""
    styles = load_writer_styles()
    targets = measure_target_heights()
    files = sorted(glob.glob(os.path.join(PLUCOLL_DIR, "Plucoll-hwr-lbl", "*", "*", "*.hwr")))
    drop_reasons = collections.Counter()
    words = [word for word in (parse_word_file(path, drop_reasons) for path in files) if word is not None]
    mark_capitals(words, drop_reasons)
    scales = measure_writer_scales(words, targets)
    writers = sorted(scales)
    kept, meta, split_of = scale_words(words, scales, styles, drop_reasons)
    os.makedirs(out_dir, exist_ok=True)
    max_points = save_runs(kept, os.path.join(out_dir, "words_plucoll.npz"))
    archive = os.path.join(PLUCOLL_DIR, "Plucoll-hwr-lbl.tgz")
    manifest = dict(SOURCE, built=str(datetime.now().astimezone().date()),
                    files={"Plucoll-hwr-lbl.tgz": {"sha256": file_sha256(archive), "bytes": os.path.getsize(archive)}}
                    if os.path.exists(archive) else {},
                    words=len(kept), writers={split: sorted(writer for writer in writers if split_of[writer] == split)
                                              for split in ("train", "val", "test")},
                    scale_targets={"ascender": targets[0], "x_height": targets[1]},
                    pen_downs_per_letter={writer: float(np.median([entry["pen_downs"] / len(entry["text"].replace(" ", ""))
                                                                  for entry in meta if entry["writer"] == f"plc_{writer}"]))
                                          for writer in writers if any(entry["writer"] == f"plc_{writer}" for entry in meta)},
                    writer_scale=scales, dropped=dict(drop_reasons))
    info = {"manifest": manifest, "words": meta}
    with open(os.path.join(out_dir, "words_plucoll.json"), "w") as file:
        json.dump(info, file)
    by_split = collections.Counter(entry["split"] for entry in meta)
    by_style = collections.Counter(entry["style"] for entry in meta)
    print(f"{len(files)} files -> {len(kept)} words kept from {len(writers)} writers "
          f"(train {by_split['train']}, val {by_split['val']}, test {by_split['test']}); styles {dict(by_style)}")
    print("dropped:", dict(drop_reasons.most_common()))
    print(f"points per word: median {int(np.median([entry['n_points'] for entry in meta]))}, max {max_points}; "
          f"scale per writer {min(scales.values()):.3f}-{max(scales.values()):.3f} font units per tablet unit")
    return info


def main() -> None:
    build()


if __name__ == "__main__":
    main()
