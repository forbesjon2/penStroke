"""Spacing: have a writer (the model, or the glyph bank for reference) write short words, split
what it wrote into letters, and measure how the letters sit: neighbours that overlap or run
backwards, the gap between neighbours, letters missing, and whether the judge
(src/eval/recognizer.py) reads each letter as the one intended.

    python -m src.eval.spacing --v2 results/checkpoints/hws-v2.3-large-final.pt    # model + v2 layout
    python -m src.eval.spacing --v2-glyphbank                                      # bank glyphs + v2 layout
    python -m src.eval.spacing --glyphbank                                         # the bank's own compositor

Writers: the test split's letter writers by default (see src/eval/legibility.py; --split val
for tuning).

Letters: each writer places whole characters, so which strokes make which letter is exact.
Writes results/spacing/<name>.json.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

from src.eval.legibility import ScoringSettings, WritingJob
from src.paths import RESULTS_DIR
from src.pipeline.normalize import TARGET_CAP
from src.write_options import WriteOptions

OUT_DIR = os.path.join(RESULTS_DIR, "spacing")
WORDS = ["it", "is", "an", "of", "on", "up", "by", "we", "cat", "dog", "box", "jet", "sun", "map",
         "key", "fix", "quiz", "jump", "five", "word", "Tom", "Ada", "2x", "x4", "10", "37",
         "x is 8", "go up", "a cat", "by 2"]
OVERLAP = 0.25     # neighbours overlap when they share more than this share of the narrower one's width
MIN_WIDTH = 0.15   # cap heights: a letter as narrow as i or 1 counts as at least this wide


def write_words(job: WritingJob):
    """One writer: every word of job.items with every seed, as [(word, letters, stopped)];
    letters = one list of strokes ((k, 2) lists) per non-space character, empty where it got no
    ink. Runs in a worker."""
    import torch
    torch.set_num_threads(1)
    settings = job.settings
    written = []
    for word in job.items:
        for seed in settings.seeds:
            options = WriteOptions(style=job.writer, seed=seed, neatness=settings.neatness,
                                   backend=settings.kind, checkpoint=settings.checkpoint)
            try:
                letters, stopped = split_word_into_letters(word, options)
            except KeyError:
                continue
            written.append((word, letters, stopped))
    return job.writer, written


def split_word_into_letters(word: str, options: WriteOptions) -> tuple[list[list], bool]:
    """(letters, stopped) for one word written with the options: each non-space character's
    strokes as (k, 2) lists, and whether every character ended before its length cap. Raises
    KeyError when the glyph bank's compositor can't write the word."""
    letters: list[list] = [[] for char in word if char != " "]
    if options.backend == "glyphbank":
        from src.glyphbank.compositor import get_compositor
        char_strokes = get_compositor().compose(word, options).char_strokes
        for index, (_, strokes) in enumerate(char_strokes):
            letters[index] = [stroke[:, :2].tolist() for stroke in strokes]
        return letters, True
    from src.v2.layout import compose, get_source_for
    items, _ = compose(word, options)
    chars = [item for item in items if not item.label.startswith("bar:")]
    for index, item in enumerate(chars[:len(letters)]):
        letters[index] = [np.asarray(stroke)[:, :2].tolist() for stroke in item.strokes]
    if options.backend != "v2":
        return letters, True
    return letters, not any(info["capped"] for info in get_source_for(options).last_info)


def measure_extent(strokes) -> tuple[float, float]:
    """The leftmost and rightmost x of the strokes."""
    xs = np.concatenate([np.asarray(stroke, float)[:, 0] for stroke in strokes])
    return float(xs.min()), float(xs.max())


def measure_pair(left_strokes, right_strokes, cap_height: float) -> dict:
    """How two neighbouring letters sit: the gap between them (cap heights), whether they
    overlap, and whether the right one starts left of the left one."""
    (left_a, right_a), (left_b, right_b) = measure_extent(left_strokes), measure_extent(right_strokes)
    width_a = max(right_a - left_a, MIN_WIDTH * cap_height)
    width_b = max(right_b - left_b, MIN_WIDTH * cap_height)
    shared = (min(right_a, right_b) - max(left_a, left_b)) / min(width_a, width_b)
    return {"gap": (left_b - right_a) / cap_height, "overlap": shared > OVERLAP,
            "backwards": left_b + right_b < left_a + right_a}


def score_spacing(settings: ScoringSettings, words=WORDS) -> dict:
    """Every writer of the settings writing every word: per-word rows and a summary."""
    from src.eval.legibility import get_split
    from src.eval.recognizer import Recognizer
    from src.glyphbank.bank import get_bank
    writers = settings.list_writers()
    judge = Recognizer()
    bank = get_bank()
    jobs = [WritingJob(settings, writer, tuple(words)) for writer in writers]
    with mp.get_context("spawn").Pool(min(settings.worker_count, len(jobs))) as pool:
        written = pool.map(write_words, jobs)
    rows = []
    for writer, words_written in written:
        # writers of real words (plc_*) aren't in the glyph bank; their words are scaled to the
        # standard cap height (src/pipeline/parse_plucoll.py)
        cap_height = bank.measure_style(writer).cap_height if writer in bank.writers else TARGET_CAP
        rows += score_words(judge, words_written, cap_height, writer)
    return {"summary": summarize_rows(rows), "rows": rows, "writers": list(writers),
            "splits": {writer: get_split(writer) for writer in writers}, "seeds": list(settings.seeds),
            "neatness": settings.neatness, "words": list(words)}


def score_words(judge, words_written: list[tuple], cap_height: float, writer: str) -> list[dict]:
    """One row per written word of one writer: letters found and read, and how neighbours sit."""
    from src.eval.recognizer import is_read_as_same
    # read every inked letter in one batch
    inked_letters = [(word_index, letter_index) for word_index, (_, letters, _) in enumerate(words_written)
                     for letter_index, strokes in enumerate(letters) if strokes]
    readings = judge.recognize([([np.asarray(stroke)[:, :2] for stroke in words_written[word_index][1][letter_index]],
                                 cap_height) for word_index, letter_index in inked_letters])
    read_as = dict(zip(inked_letters, readings))
    rows = []
    for word_index, (word, letters, stopped) in enumerate(words_written):
        positions = [position for position, char in enumerate(word) if char != " "]
        chars = [word[position] for position in positions]
        is_inked = [bool(strokes) for strokes in letters]
        is_read = [is_inked[index] and is_read_as_same(read_as[(word_index, index)], char)
                   for index, char in enumerate(chars)]
        pairs = [{"space": positions[index + 1] - positions[index] > 1,
                  **measure_pair(letters[index], letters[index + 1], cap_height)}
                 for index in range(len(chars) - 1) if is_inked[index] and is_inked[index + 1]]
        is_misplaced = any(pair["overlap"] or pair["backwards"] for pair in pairs)
        rows.append({"writer": writer, "word": word, "stopped": bool(stopped), "found": sum(is_inked),
                     "letters": len(chars), "read": int(sum(is_read)),
                     "read_as": [read_as.get((word_index, index), "") for index in range(len(chars))],
                     "pairs": pairs,
                     "readable": bool(stopped and all(is_inked) and all(is_read) and not is_misplaced)})
    return rows


def summarize_rows(rows: list[dict]) -> dict:
    pairs = [pair for row in rows for pair in row["pairs"]]
    letter_count = sum(row["letters"] for row in rows)

    def get_gap_quartiles(is_across_space):
        gaps = [pair["gap"] for pair in pairs if pair["space"] == is_across_space]
        return [float(np.percentile(gaps, quantile)) for quantile in (25, 50, 75)] if gaps else None

    def get_share(values):
        return float(np.mean(values)) if values else None
    return {
        "words": len(rows),
        "readable": get_share([row["readable"] for row in rows]),
        "letters_read": sum(row["read"] for row in rows) / max(letter_count, 1),
        "letters_found": sum(row["found"] for row in rows) / max(letter_count, 1),
        "pairs": len(pairs),
        "overlapping": get_share([pair["overlap"] for pair in pairs]),
        "backwards": get_share([pair["backwards"] for pair in pairs]),
        "gap_quartiles": get_gap_quartiles(False),            # cap heights, neighbours in a word
        "space_gap_quartiles": get_gap_quartiles(True),       # neighbours across a space
        "stopped": get_share([row["stopped"] for row in rows]),
    }


def describe_summary(name: str, summary: dict) -> str:
    def format_quartiles(quartiles):
        return f"{quartiles[1]:.2f} [{quartiles[0]:.2f}-{quartiles[2]:.2f}]" if quartiles else "-"

    def format_share(value):
        return f"{value:.1%}" if value is not None else "-"
    return (f"{name}: {summary['words']} words, readable {format_share(summary['readable'])}; letters read "
            f"{format_share(summary['letters_read'])}, found {format_share(summary['letters_found'])}; neighbours "
            f"overlapping {format_share(summary['overlapping'])}, backwards {format_share(summary['backwards'])}; "
            f"gap {format_quartiles(summary['gap_quartiles'])}, across a space "
            f"{format_quartiles(summary['space_gap_quartiles'])} cap heights; stopped {format_share(summary['stopped'])}")


def main():
    parser = argparse.ArgumentParser()
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--v2", help="a v2 checkpoint: its characters, placed by src/v2/layout.py")
    which.add_argument("--v2-glyphbank", action="store_true", help="the glyph bank's characters, placed by src/v2/layout.py")
    which.add_argument("--glyphbank", action="store_true", help="score the glyph bank (reference)")
    parser.add_argument("--split", default="test", help="score this split's letter writers (default test)")
    parser.add_argument("--writers", default=None, help="comma-separated writers (overrides --split)")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()
    started = time.time()
    if args.glyphbank:
        kind, checkpoint = "glyphbank", None
    elif args.v2_glyphbank:
        kind, checkpoint = "v2-glyphbank", None
    else:
        kind, checkpoint = "v2", args.v2
    settings = ScoringSettings(kind, checkpoint, tuple(args.writers.split(",")) if args.writers else None,
                               tuple(int(seed) for seed in args.seeds.split(",")), 0.9, args.workers, args.split)
    results = score_spacing(settings)
    name = args.name or {"glyphbank": "glyphbank", "v2-glyphbank": "glyphbank-layout-v2"}.get(kind) or \
        os.path.basename(checkpoint).replace(".pt", "")
    name += "" if args.name or args.writers else f"-{args.split}"
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, name + ".json"), "w") as file:
        json.dump(results, file, ensure_ascii=False, indent=1)
    print(describe_summary("spacing " + name, results["summary"]) + f"  [{time.time() - started:.0f}s]")


if __name__ == "__main__":
    main()
