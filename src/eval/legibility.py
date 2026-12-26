"""Legibility: have a writer (the model, or the glyph bank for reference) write each character,
let the judge (src/eval/recognizer.py) read it, and count how often it reads the intended one.

This is the number to watch, not the training loss: the loss is measured while the model is fed
the real pen path, and mostly rewards continuing a smooth stroke; legibility is measured on what
the model writes on its own.

    python -m src.eval.legibility --v2 results/checkpoints/hws-v2.3-large-final.pt --split test
    python -m src.eval.legibility --glyphbank

Writers: by default the letter writers (UJI) of the test split, whom neither the models nor the
judge trained on (--split val for tuning; --writers to name them). A v2 model reads their style
from their own samples. src/v2/evaluate.py runs this (and src/eval/spacing.py) for a v2
checkpoint and the glyph bank together, the way the model card's results are made.

Writes results/legibility/<name>.json: strict and lenient accuracy (lenient: a confusion between
look-alikes such as o/O/0 counts as right), stop rate, per group and per character.
"""
from __future__ import annotations

import argparse
import functools
import json
import multiprocessing as mp
import os
import time
from dataclasses import dataclass

import numpy as np

from src.paths import PROCESSED_DIR, RESULTS_DIR

OUT_DIR = os.path.join(RESULTS_DIR, "legibility")


@dataclass(frozen=True)
class ScoringSettings:
    """Who writes and how, for the legibility and spacing checks. kind: "v2" (a checkpoint's
    model), "v2-glyphbank" (the glyph bank's characters placed by v2 layout) or "glyphbank";
    writers: None for the split's letter writers."""
    kind: str
    checkpoint: str | None = None
    writers: tuple | None = None
    seeds: tuple = (0,)
    neatness: float = 0.9
    worker_count: int = 4
    split: str = "test"

    def list_writers(self) -> list[str]:
        return list(self.writers or list_split_writers(self.split))


@dataclass(frozen=True)
class WritingJob:
    """What one worker writes: every one of `items` (characters or words) for one writer."""
    settings: ScoringSettings
    writer: str
    items: tuple


def list_split_writers(split: str = "test", has_letters: bool = True) -> list[str]:
    """The writers of a split (meta.json); has_letters: only those who wrote letters (not Pendigits)."""
    with open(os.path.join(PROCESSED_DIR, "meta.json")) as file:
        samples = json.load(file)
    return sorted({sample["writer"] for sample in samples
                   if sample["split"] == split and (not has_letters or sample["char"].isalpha())})


@functools.lru_cache(maxsize=1)
def _load_splits() -> dict:
    with open(os.path.join(PROCESSED_DIR, "meta.json")) as file:
        return {sample["writer"]: sample["split"] for sample in json.load(file)}


def get_split(writer: str) -> str:
    return _load_splits().get(writer, "unknown")


def write_every_char(job: WritingJob):
    """One writer: every character with every seed, [(char, strokes, stopped)]. Runs in a worker."""
    import torch
    torch.set_num_threads(1)
    settings = job.settings
    if settings.kind == "v2":
        from src.v2.evaluate import write_singles
        return job.writer, write_singles(job)
    from src.glyphbank.compositor import get_compositor
    from src.write_options import WriteOptions
    written = []
    for char in job.items:
        for seed in settings.seeds:
            try:
                run = get_compositor().write(char, WriteOptions(style=job.writer, seed=seed, neatness=settings.neatness))
            except ValueError:
                continue
            written.append((char, run["strokes"], True))
    return job.writer, written


def has_ink(strokes) -> bool:
    return bool(strokes) and sum(len(stroke) for stroke in strokes) > 0


def score_legibility(chars: list[str], settings: ScoringSettings) -> dict:
    """How often the judge (and the broad reader, where it exists) reads what was written as the
    intended character: overall, per group and per character."""
    from src import weights
    from src.eval.recognizer import BROAD_READER_CHECKPOINT, Recognizer
    from src.glyphbank.bank import get_bank
    judge = Recognizer()
    # the broad reader (src/v2/reader.py), where it exists: a second score that doesn't ask for the
    # glyph bank's one design of each symbol
    broad = Recognizer(BROAD_READER_CHECKPOINT) if weights.has_checkpoint(BROAD_READER_CHECKPOINT) else None
    known = set(judge.classes)
    chars = [char for char in chars if char in known]
    writers = settings.list_writers()
    jobs = [WritingJob(settings, writer, tuple(chars)) for writer in writers]
    with mp.get_context("spawn").Pool(min(settings.worker_count, len(jobs))) as pool:
        written = pool.map(write_every_char, jobs)
    bank = get_bank()
    rows = []
    for writer, items in written:
        rows += read_written_chars(writer, items, (judge, broad), bank.measure_style(writer).cap_height)
    return {"overall": summarize_rows(rows, broad is not None), "groups": summarize_groups(rows, broad is not None),
            "per_char": summarize_chars(rows, chars, broad is not None), "writers": writers,
            "splits": {writer: get_split(writer) for writer in writers}, "seeds": list(settings.seeds),
            "neatness": settings.neatness, "judge": {"test_strict": None}}


def read_written_chars(writer: str, items, readers, cap_height: float) -> list[dict]:
    """One row per written character: what the judge (and the broad reader) read it as."""
    from src.eval.recognizer import is_read_as_same
    judge, broad = readers
    inked = [(char, strokes, stopped) for char, strokes, stopped in items if has_ink(strokes)]
    batch = [([np.asarray(stroke)[:, :2] for stroke in strokes], cap_height) for _, strokes, _ in inked]
    readings = judge.recognize(batch)
    broad_readings = broad.recognize(batch) if broad and batch else [None] * len(inked)
    rows = []
    for (char, _, stopped), reading, broad_reading in zip(inked, readings, broad_readings):
        row = {"writer": writer, "char": char, "pred": reading, "stopped": bool(stopped),
               "strict": stopped and reading == char, "lenient": stopped and is_read_as_same(reading, char)}
        if broad:
            row["pred_broad"] = broad_reading
            row["lenient_broad"] = stopped and is_read_as_same(broad_reading, char)
        rows.append(row)
    for char, strokes, stopped in items:
        if not has_ink(strokes):
            rows.append({"writer": writer, "char": char, "pred": "", "stopped": bool(stopped), "strict": False,
                         "lenient": False, **({"pred_broad": "", "lenient_broad": False} if broad else {})})
    return rows


def get_mean(rows: list[dict], key: str) -> float | None:
    return float(np.mean([row[key] for row in rows])) if rows else None


def summarize_rows(rows: list[dict], has_broad: bool) -> dict:
    summary = {"n": len(rows), "strict": get_mean(rows, "strict"), "lenient": get_mean(rows, "lenient"),
               "stopped": get_mean(rows, "stopped")}
    if has_broad:
        summary["lenient_broad"] = get_mean(rows, "lenient_broad")
    return summary


def summarize_groups(rows: list[dict], has_broad: bool) -> dict:
    from src import charset as cs
    by_group = {group: summarize_rows([row for row in rows if cs.get_group_of(row["char"]) == group], has_broad)
                for group in cs.GROUPS}
    return {group: summary for group, summary in by_group.items() if summary["n"]}


def summarize_chars(rows: list[dict], chars: list[str], has_broad: bool) -> dict:
    per_char = {}
    for char in chars:
        char_rows = [row for row in rows if row["char"] == char]
        per_char[char] = {"lenient": get_mean(char_rows, "lenient"), "read_as": [row["pred"] for row in char_rows]}
        if has_broad:
            per_char[char]["lenient_broad"] = get_mean(char_rows, "lenient_broad")
            per_char[char]["read_as_broad"] = [row["pred_broad"] for row in char_rows]
    return per_char


def main():
    parser = argparse.ArgumentParser()
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--v2", help="a v2 checkpoint to score (src/v2)")
    which.add_argument("--glyphbank", action="store_true", help="score the glyph bank (reference)")
    parser.add_argument("--split", default="test", help="score this split's letter writers (default test)")
    parser.add_argument("--writers", default=None, help="comma-separated writers (overrides --split)")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()
    started = time.time()
    from src import charset as cs
    from src import weights
    from src.eval.recognizer import JUDGE_CHECKPOINT
    settings = ScoringSettings("glyphbank" if args.glyphbank else "v2", None if args.glyphbank else args.v2,
                               tuple(args.writers.split(",")) if args.writers else None,
                               tuple(int(seed) for seed in args.seeds.split(",")), worker_count=args.workers,
                               split=args.split)
    result = score_legibility(cs.list_all_chars(), settings)
    result["judge"]["test_strict"] = weights.load_checkpoint(JUDGE_CHECKPOINT).get("test_strict")
    name = args.name or ("glyphbank" if args.glyphbank else os.path.basename(args.v2).replace(".pt", ""))
    name += "" if args.name or args.writers else f"-{args.split}"
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, name + ".json"), "w") as file:
        json.dump(result, file, ensure_ascii=False, indent=1)
    overall = result["overall"]
    print(f"{name}: {overall['n']} samples, legible {overall['lenient']:.1%} (strict {overall['strict']:.1%}), "
          f"stopped {overall['stopped']:.1%}  [{time.time() - started:.0f}s]")
    for group, summary in result["groups"].items():
        print(f"  {group:7s} n={summary['n']:4d}  legible {summary['lenient']:.1%}  strict {summary['strict']:.1%}  "
              f"stopped {summary['stopped']:.1%}")


if __name__ == "__main__":
    main()
