"""More training data for the 2.x model from its own writing, kept only where a recognizer reads
it at least as well as it reads the real data.

    python -m src.v2.selftrain --ckpt results/checkpoints/hws-v2.2-small-final.pt \
        --data data/processed/v2_chars-2.2.npz --target 250000 --out data/processed/v2_gen-2.2.npz
    python -m src.v2.train --data data/processed/v2_chars-2.2.npz --gen data/processed/v2_gen-2.2.npz ...

1. The filter recognizer (the broad reader's filter twin, reader-broad-filter.pt from
   src/v2/reader.py --role filter, which knows the usual handwritten forms of the calculus and
   Greek symbols. It is another design and seed than the judge and the broad reader, which grade
   the evaluations and never filter, so the model is not trained toward the grader) scores every
   train-split sample of the data (src/v2/data.py): its probability for the right character.
   Each character's threshold is the lower quartile of those scores.
2. The model writes, in rounds, every character each train-split writer has in the data (their
   own, and for UJI writers the built ones), in that writer's style (their own samples; writers
   from other sources too, src/v2/extra.py), a little looser than for display (GENERATION_NEATNESS) so
   what is kept still varies. Anything the length cap had to end is dropped.
3. A written character is kept if the filter scores it at or above its character's threshold.
   With --target (train samples in all), rounds go on until enough are kept.

Writes data/processed/v2_gen.npz (the layout of v2_chars.npz; character and writer indices are
v2_chars.json's) and v2_gen.json (thresholds, counts, provenance). Val and test writers are
never written: they stay unseen.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field

import numpy as np

from src.paths import PROCESSED_DIR, PROJECT_ROOT, json_path_for
from src.v2 import charset as cs2
from src.v2 import data as v2_data
from src.v2.char_data import CharData, pack_samples, save_npz_with_digest
from src.v2.encoding import MAX_POINTS

GENERATED_NPZ = os.path.join(PROCESSED_DIR, "v2_gen.npz")
THRESHOLD_QUANTILE = 25
DEFAULT_ROUNDS = 2
GENERATION_NEATNESS = 0.5
WRITERS_PER_GPU_BATCH = 6     # writers per batch on a GPU (src/v2/sample.ModelWriter.write_pairs)
SCORING_CHUNK = 2048          # samples drawn as images at a time
UNKNOWN_WRITER_CAP_HEIGHT = 700.0


class FilterReader:
    """p(the intended character) for strokes in a writer's frame: the broad reader's filter
    twin."""

    def __init__(self):
        from src.eval.recognizer import Recognizer
        from src.v2.reader import FILTER_CHECKPOINT
        self.path = FILTER_CHECKPOINT
        self.recognizer = Recognizer(self.path)
        self._class_index = {char: index for index, char in enumerate(self.recognizer.classes)}

    def is_known(self, char: str) -> bool:
        return char in self._class_index

    def score(self, items: list[tuple[list, float, str]]) -> np.ndarray:
        """items: [(strokes, cap height, intended char)] -> p of the intended char, each."""
        from src.eval.recognizer import draw_images
        scores = []
        for start in range(0, len(items), SCORING_CHUNK):
            chunk = items[start:start + SCORING_CHUNK]
            probabilities = self.recognizer.read_probabilities(draw_images([(strokes, cap) for strokes, cap, _ in chunk]))
            scores.append(probabilities[np.arange(len(chunk)), [self._class_index[char] for _, _, char in chunk]])
        return np.concatenate(scores) if scores else np.zeros(0)


def measure_thresholds(char_data: CharData, filter_reader: FilterReader, bank) -> tuple[dict, dict]:
    """Per character: the lower quartile of the filter's scores on the train-split data of the
    glyph bank's writers (UJI, Pendigits: the data the filter knows; letters from other sources,
    looser hands, would lower the bar), and the median (for the record)."""
    known = set(bank.writers)
    train_writers = {writer_id for writer_id in char_data.list_writers_in("train") if char_data.writers[writer_id] in known}
    indices = [index for index in range(char_data.sample_count)
               if char_data.get_writer_id(index) in train_writers and filter_reader.is_known(char_data.get_char(index))]
    cap_of = {writer_id: bank.measure_style(char_data.writers[writer_id]).cap_height for writer_id in train_writers}
    scores = filter_reader.score([(char_data.get_strokes(index), cap_of[char_data.get_writer_id(index)], char_data.get_char(index))
                                  for index in indices])
    by_char: dict[str, list[float]] = {}
    for index, score in zip(indices, scores):
        by_char.setdefault(char_data.get_char(index), []).append(float(score))
    thresholds = {char: float(np.percentile(values, THRESHOLD_QUANTILE)) for char, values in by_char.items()}
    medians = {char: float(np.median(values)) for char, values in by_char.items()}
    return thresholds, medians


# ---- writing --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class GenerationSettings:
    """target: train samples in all (real + built + generated); without one, `rounds` rounds."""
    checkpoint: str
    data_path: str = v2_data.OUT_NPZ        # the training data the generated characters join
    out_npz: str = GENERATED_NPZ
    worker_count: int = 6
    rounds: int = DEFAULT_ROUNDS
    neatness: float = GENERATION_NEATNESS
    writer_limit: int | None = None
    target: int | None = None
    max_rounds: int = 40
    seed: int = 0
    device: str = "cpu"


@dataclass(frozen=True)
class WritingJob:
    """One writer's characters for one round."""
    settings: GenerationSettings
    writer: str
    chars: tuple
    seed: int


_MODEL_WRITERS: dict = {}


def get_model_writer(settings: GenerationSettings):
    """The settings' ModelWriter, made once per process."""
    from src.v2.sample import ModelWriter
    key = (settings.checkpoint, settings.data_path, settings.device)
    if key not in _MODEL_WRITERS:
        _MODEL_WRITERS[key] = ModelWriter(settings.checkpoint, device=settings.device, data=settings.data_path)
    return _MODEL_WRITERS[key]


def write_job(job: WritingJob):
    """(writer, [(char, strokes, capped)]): one writer's characters. Runs in a CPU worker."""
    import torch
    torch.set_num_threads(2)
    from src.v2.sample import SamplingRequest
    model_writer = get_model_writer(job.settings)
    chars = [char for char in job.chars if model_writer.can_write(char)]
    written = model_writer.write_chars(chars, SamplingRequest(job.writer, job.seed, job.settings.neatness, tag="selftrain"))
    return job.writer, [(char, strokes, info["capped"]) for char, (strokes, info) in zip(chars, written)]


def write_jobs_together(jobs: list[WritingJob]):
    """write_job for several writers at once, as one batch (on a GPU)."""
    from src.v2.sample import SamplingRequest
    first = jobs[0]
    model_writer = get_model_writer(first.settings)
    written = {job.writer: [] for job in jobs}
    pairs = [(char, job.writer) for job in jobs for char in job.chars if model_writer.can_write(char)]
    request = SamplingRequest(seed=first.seed, neatness=first.settings.neatness, tag="selftrain")
    for (char, writer), (strokes, info) in zip(pairs, model_writer.write_pairs(pairs, request)):
        written[writer].append((char, strokes, info["capped"]))
    return list(written.items())


@dataclass
class GenerationCounts:
    written: int = 0
    capped: int = 0
    too_long: int = 0
    candidates: int = 0
    kept: int = 0
    rounds: int = 0
    by_group: dict = field(default_factory=dict)     # group -> [kept, candidates]


class SelfTrainingRun:
    """The model writes rounds of every train writer's characters; the filter keeps the good ones."""

    def __init__(self, settings: GenerationSettings):
        from src.glyphbank.bank import get_bank
        self.settings, self.started = settings, time.time()
        self.bank = get_bank()
        self.char_data = CharData(settings.data_path)
        self.filter_reader = FilterReader()
        self.thresholds, self.medians = measure_thresholds(self.char_data, self.filter_reader, self.bank)
        print(f"thresholds for {len(self.thresholds)} characters: median of the lower quartiles "
              f"{np.median(list(self.thresholds.values())):.3f} [{self.format_elapsed()}]", flush=True)
        all_train_writers = self.char_data.list_writers_in("train")
        self.writer_ids = all_train_writers[:settings.writer_limit]
        is_train_writer = set(all_train_writers)
        self.train_sample_count = sum(1 for index in range(self.char_data.sample_count)
                                      if self.char_data.get_writer_id(index) in is_train_writer)
        self.kept_needed = None if settings.target is None else max(0, settings.target - self.train_sample_count)
        known = set(self.bank.writers)
        self.cap_of = {self.char_data.writers[writer_id]: self.bank.measure_style(self.char_data.writers[writer_id]).cap_height
                       if self.char_data.writers[writer_id] in known else UNKNOWN_WRITER_CAP_HEIGHT
                       for writer_id in self.writer_ids}
        self.counts = GenerationCounts()

    def format_elapsed(self) -> str:
        return f"{time.time() - self.started:.0f}s"

    def list_writer_chars(self) -> list[tuple[str, tuple]]:
        """(writer, the characters of theirs that have a threshold), per train writer."""
        writer_chars = []
        for writer_id in self.writer_ids:
            chars = sorted({self.char_data.chars[char_id] for char_id in self.char_data.get_samples_by_char(writer_id)})
            writer_chars.append((self.char_data.writers[writer_id],
                                 tuple(char for char in chars if char in self.thresholds and char != "√")))
        return writer_chars

    def write_round(self, jobs: list[WritingJob], pool):
        """Every job written: in parallel processes on the CPU, or WRITERS_PER_GPU_BATCH writers'
        characters at a time as one batch on a GPU."""
        if pool:
            return pool.imap_unordered(write_job, jobs)
        return (written for start in range(0, len(jobs), WRITERS_PER_GPU_BATCH)
                for written in write_jobs_together(jobs[start:start + WRITERS_PER_GPU_BATCH]))

    def collect_candidates(self, written_rounds) -> list[tuple]:
        """(writer, char, strokes, cap height) of what was written whole and not too long."""
        candidates = []
        for writer, rows in written_rounds:
            for char, strokes, is_capped in rows:
                self.counts.written += 1
                if is_capped or not strokes:
                    self.counts.capped += 1
                    continue
                if sum(len(stroke) for stroke in strokes) > MAX_POINTS:
                    self.counts.too_long += 1
                    continue
                candidates.append((writer, char, strokes, self.cap_of[writer]))
        return candidates

    def keep_passing(self, candidates: list[tuple], kept: list) -> None:
        """Add the candidates the filter scores at or above their character's threshold to kept."""
        scores = self.filter_reader.score([(strokes, cap, char) for _, char, strokes, cap in candidates])
        for index, (writer, char, strokes, _) in enumerate(candidates):
            group_counts = self.counts.by_group.setdefault(cs2.get_group(char), [0, 0])
            group_counts[1] += 1
            if scores[index] >= self.thresholds[char]:
                group_counts[0] += 1
                kept.append((writer, char, strokes))
        self.counts.candidates += len(candidates)

    def run(self) -> list[tuple]:
        """[(writer, char, strokes)] kept, cut down to what the target needs."""
        settings = self.settings
        writer_chars = self.list_writer_chars()
        print(f"{len(self.writer_ids)} train writers, {sum(len(chars) for _, chars in writer_chars)} writer-character "
              f"pairs per round; train samples {self.train_sample_count}"
              + (f", target {settings.target}: {self.kept_needed} to keep" if settings.target else ""), flush=True)
        kept = []
        rounds = settings.rounds if settings.target is None else settings.max_rounds
        pool = mp.get_context("spawn").Pool(settings.worker_count) if settings.device == "cpu" else None
        try:
            for round_number in range(rounds):
                jobs = [WritingJob(settings, writer, chars, 100 + round_number) for writer, chars in writer_chars]
                candidates = self.collect_candidates(self.write_round(jobs, pool))
                self.keep_passing(candidates, kept)
                self.counts.rounds = round_number + 1
                print(f"round {round_number + 1}: {len(candidates)} written and not capped, kept {len(kept)} so far "
                      f"[{self.format_elapsed()}]", flush=True)
                if self.kept_needed is not None and len(kept) >= self.kept_needed:
                    break
        finally:
            if pool:
                pool.close()
                pool.join()
        if self.kept_needed is not None and len(kept) > self.kept_needed:
            rng = np.random.default_rng(settings.seed)
            kept = [kept[index] for index in sorted(rng.choice(len(kept), self.kept_needed, replace=False))]
        self.counts.kept = len(kept)
        return kept

    def save(self, kept: list[tuple]) -> dict:
        """Save the kept characters (the data's layout and indices) and the record; the record."""
        settings, counts = self.settings, self.counts
        char_ids = {char: index for index, char in enumerate(self.char_data.chars)}
        writer_ids = {writer: index for index, writer in enumerate(self.char_data.writers)}
        points, stroke_ids, point_counts = pack_samples(
            [np.concatenate(strokes) for _, _, strokes in kept],
            [np.repeat(np.arange(len(strokes)), [len(stroke) for stroke in strokes]) for _, _, strokes in kept])
        digest = save_npz_with_digest(settings.out_npz, pts=points, sids=stroke_ids, n=point_counts,
                                      char=np.array([char_ids[char] for _, char, _ in kept], np.int32),
                                      writer=np.array([writer_ids[writer] for writer, _, _ in kept], np.int32),
                                      own=np.zeros(len(kept), bool))
        record = {"built": time.strftime("%Y-%m-%d"), "model": os.path.basename(settings.checkpoint),
                  "filter": f"{os.path.relpath(self.filter_reader.path, PROJECT_ROOT)} (not the judge or the broad reader)",
                  "quantile": THRESHOLD_QUANTILE, "threshold_data": "train-split UJI and Pendigits samples (own and built)",
                  "neatness": settings.neatness, "writers": len(self.writer_ids), "npz_sha256": digest,
                  "target": settings.target, "train_samples_before": self.train_sample_count,
                  "data": self.char_data.get_fingerprint(),
                  "written": counts.written, "capped": counts.capped, "too_long": counts.too_long,
                  "candidates": counts.candidates, "kept": counts.kept, "rounds": counts.rounds,
                  "kept_by_group": {group: {"kept": kept_count, "candidates": candidate_count,
                                            "share": kept_count / max(candidate_count, 1)}
                                    for group, (kept_count, candidate_count) in counts.by_group.items()},
                  "thresholds": self.thresholds, "real_median": self.medians}
        with open(json_path_for(settings.out_npz), "w") as file:
            json.dump(record, file, ensure_ascii=False, indent=1)
        return record


def describe_run(record: dict, elapsed: str) -> str:
    passed = sum(group["kept"] for group in record["kept_by_group"].values())
    lines = [(f"{record['written']} written in {record['rounds']} rounds, {record['capped']} capped, kept {record['kept']} "
              f"({passed / max(record['candidates'], 1):.1%} of those not capped passed) [{elapsed}]")]
    for group, counts in sorted(record["kept_by_group"].items()):
        lines.append(f"  {group:7s} passed {counts['kept']:6d} of {counts['candidates']:6d} ({counts['share']:.1%})")
    return "\n".join(lines)


def build(settings: GenerationSettings) -> dict:
    run = SelfTrainingRun(settings)
    record = run.save(run.run())
    print(describe_run(record, run.format_elapsed()))
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--per", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--neatness", type=float, default=GENERATION_NEATNESS)
    parser.add_argument("--limit", type=int, default=None, help="only the first N train writers (a quick check)")
    parser.add_argument("--out", default=GENERATED_NPZ)
    parser.add_argument("--data", default=v2_data.OUT_NPZ, help="the training data they join (src/v2/data.py --out)")
    parser.add_argument("--target", type=int, default=None,
                        help="train samples in all (real + built + generated): write rounds until enough are kept")
    parser.add_argument("--max-rounds", type=int, default=40)
    parser.add_argument("--device", default="cpu", help="cpu (worker processes) or mps (batched, one process)")
    args = parser.parse_args()
    build(GenerationSettings(checkpoint=args.ckpt, data_path=args.data, out_npz=args.out, worker_count=args.workers,
                             rounds=args.per, neatness=args.neatness, writer_limit=args.limit, target=args.target,
                             max_rounds=args.max_rounds, device=args.device))


if __name__ == "__main__":
    main()
