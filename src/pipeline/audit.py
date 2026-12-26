"""Audit the real samples with a character recognizer and list the extremely bad ones.

Each real sample (UJI, Pendigits) is read by a recognizer that never saw its writer: the writers
are split into FOLD_COUNT groups, a recognizer (the judge's design, src/eval/recognizer.JudgeNet) is trained
on the other groups' samples and the characters the glyph bank builds from them, and it reads the
held-out group's samples as they are (no augmentation). A recognizer trained on a sample would
grade it well whatever it looks like.

A sample is "extremely bad" when that recognizer gives its label's lookalike group
(recognizer.LOOKALIKES: o/O/0, c/C, ... count as one) less than BAD_LABEL_PROBABILITY and puts at least BAD_OTHER_PROBABILITY on
one other group: it is confidently read as something else (a wrong label, a scribble, half a
character), not merely unusual. The flagged samples were looked at (results/audit/excluded.png)
and the good handwriting among them (KEEP: cursive letters, small dots, flat tildes) stays. The list goes to data/processed/excluded.json, which the glyph bank
reads (src/glyphbank/bank.py), so every user of the data (the glyph bank, the 2.x data build, the
recognizers) skips those samples. The judge (results/checkpoints/recognizer.pt) is not retrained, so
earlier scores stay comparable.

    python -m src.pipeline.audit               # train the fold recognizers, score, write the list
    python -m src.pipeline.audit --rescore     # re-apply the thresholds to saved scores
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from dataclasses import dataclass

import numpy as np
import torch

from src.eval import recognizer as rz
from src.paths import PROCESSED_DIR, RESULTS_DIR

EXCLUDED_JSON = os.path.join(PROCESSED_DIR, "excluded.json")
AUDIT_DIR = os.path.join(RESULTS_DIR, "audit")
SCORES_NPZ = os.path.join(AUDIT_DIR, "scores.npz")
FOLD_CHECKPOINT = os.path.join(AUDIT_DIR, "fold{}.pt")   # kept: they read new sources too
FOLD_COUNT = 4
EPOCHS = 6
COPIES = 3
BAD_LABEL_PROBABILITY = 0.02    # the label's lookalike group gets less than this ...
BAD_OTHER_PROBABILITY = 0.6     # ... and one other group at least this

# Flagged by the rule but fine on review of results/audit/excluded.png (2026-12-18): good
# handwriting the recognizer reads poorly. (writer, char, rep) -> why it stays.
KEEP = {
    **{(w, "!", r): "a small dot" for w, r in (("tst_UPV_W30", "01"), ("tst_UPV_W30", "02"), ("tst_UPV_W57", "02"))},
    ("trn_UPV_W40", "0", "02"): "a slashed zero",
    ("tst_UJI_W16", "X", "01"): "cursive", ("tst_UJI_W16", "x", "01"): "cursive",
    **{(w, c, r): "cursive" for w, c, r in (("trn_UJI_W09", "m", "02"), ("tst_UJI_W16", "m", "01"),
                                            ("tst_UJI_W16", "m", "02"), ("trn_UJI_W09", "n", "02"),
                                            ("tst_UJI_W16", "n", "01"), ("tst_UJI_W16", "n", "02"))},
    ("trn_UPV_W35", "m", "01"): "small", ("trn_UPV_W19", "n", "02"): "a plain n",
    ("trn_UPV_W28", "t", "02"): "a cross-shaped t", ("trn_UPV_W23", "t", "02"): "a hooked t",
    ("trn_UPV_W43", "t", "02"): "small",
    **{(w, c, r): "the tilde as a flat stroke" for w, c, r in (("tst_UJI_W14", "Ñ", "02"), ("trn_UPV_W47", "Ñ", "02"),
                                                             ("trn_UPV_W47", "ñ", "01"), ("trn_UPV_W47", "ñ", "02"))},
    **{(w, "Ó", r): "the accent high above" for w, r in (("trn_UPV_W37", "01"), ("trn_UPV_W41", "02"), ("trn_UPV_W49", "01"))},
}


@dataclass(frozen=True)
class BadSampleRule:
    """A sample is bad when its label's look-alike group gets less than label_below and one other
    group at least other_at_least."""
    label_below: float = BAD_LABEL_PROBABILITY
    other_at_least: float = BAD_OTHER_PROBABILITY


@dataclass(frozen=True)
class AuditSettings:
    device: str = "cpu"
    worker_count: int = 4
    epochs: int = EPOCHS
    copies: int = COPIES


def draw_real_images(writer: str):
    """Every real sample of one writer as it is: (writer, sample indices, uint8 images). Runs in
    a worker of a pool made with recognizer.load_worker_bank."""
    bank = rz.get_worker_bank()
    cap_height = bank.measure_style(writer).cap_height
    indices, images = [], []
    for sample_indices in bank.get_samples_by_char(writer).values():
        for index in sample_indices:
            indices.append(index)
            images.append(rz.draw_image(bank.get_sample_strokes(index), cap_height))
    return writer, np.array(indices), np.array(images)


def assign_folds(source_of_writer: dict[str, str], fold_count: int = FOLD_COUNT) -> dict[str, int]:
    """Writers dealt round-robin into fold_count folds, each source spread evenly (sorted, so stable)."""
    fold_of = {}
    for source in sorted(set(source_of_writer.values())):
        writers = sorted(writer for writer, writer_source in source_of_writer.items() if writer_source == source)
        for position, writer in enumerate(writers):
            fold_of[writer] = position % fold_count
    return fold_of


def score_samples(settings: AuditSettings):
    """Every real sample read by the recognizer of the fold its writer is held out of:
    ((samples, classes) probabilities, classes). Saves the scores and the fold recognizers."""
    from src.glyphbank.bank import GlyphBank
    bank = GlyphBank(is_filtered=False)
    fold_of = assign_folds({sample["writer"]: sample["source"] for sample in bank.samples})
    classes, training_images, real_images = draw_audit_images(bank, settings)
    probabilities = np.zeros((len(bank.samples), len(classes)), np.float32)
    is_scored = np.zeros(len(bank.samples), bool)
    for fold in range(FOLD_COUNT):
        training_writers = [writer for writer in bank.writers if fold_of[writer] != fold and len(training_images[writer][0])]
        held_out = [writer for writer in bank.writers if fold_of[writer] == fold]
        indices = np.concatenate([real_images[writer][0] for writer in held_out])
        held_out_images = np.concatenate([real_images[writer][1] for writer in held_out])
        class_index = {char: column for column, char in enumerate(classes)}
        image_sets = {"train": (np.concatenate([training_images[writer][0] for writer in training_writers]),
                                np.concatenate([training_images[writer][1] for writer in training_writers])),
                      "val": (held_out_images, np.array([class_index[bank.samples[index]["char"]] for index in indices]))}
        print(f"fold {fold}: train {len(image_sets['train'][0])} images from {len(training_writers)} writers, "
              f"score {len(indices)} samples of {len(held_out)}", flush=True)
        net = rz.train_recognizer(classes, image_sets, rz.TrainingSettings(epochs=settings.epochs, device=settings.device,
                                                                           seed=100 + fold))
        probabilities[indices] = rz.predict_probabilities(net, held_out_images, settings.device)
        is_scored[indices] = True
        os.makedirs(AUDIT_DIR, exist_ok=True)
        torch.save({"model": net.state_dict(), "classes": classes, "variant": "judge", "fold": fold,
                    "writers": training_writers}, FOLD_CHECKPOINT.format(fold))
    assert is_scored.all(), "every real sample is scored once"
    np.savez_compressed(SCORES_NPZ, probs=probabilities, classes=np.array(classes),
                        fold=np.array([fold_of[sample["writer"]] for sample in bank.samples]))
    return probabilities, classes


def draw_audit_images(bank, settings: AuditSettings):
    """(classes, writer -> (training images, class indices), writer -> (sample indices, real
    images)): the training images are each writer's real and built characters, jittered."""
    from src import charset as cs
    classes = cs.list_all_chars()
    class_index = {char: column for column, char in enumerate(classes)}
    started = time.time()
    jobs = []
    for writer in bank.writers:
        writable = cs.get_writable_chars_by_group(bank, writer)
        jobs.append(rz.WriterImageJob(writer, [char for chars in writable.values() for char in chars if char in class_index],
                                      settings.copies))
    training_images, real_images = {}, {}
    # unfiltered, like the bank this scores: every real sample is read, the listed ones included
    with mp.get_context("spawn").Pool(settings.worker_count, initializer=rz.load_worker_bank, initargs=(False,)) as pool:
        for writer, images, labels in pool.imap_unordered(rz.draw_writer_images, jobs):
            training_images[writer] = (images, np.array([class_index[char] for char in labels]))
        for writer, indices, images in pool.imap_unordered(draw_real_images, bank.writers):
            real_images[writer] = (indices, images)
    print(f"images in {time.time() - started:.0f}s: train {sum(len(images) for images, _ in training_images.values())}, "
          f"real {sum(len(indices) for indices, _ in real_images.values())}", flush=True)
    return classes, training_images, real_images


class FoldEnsemble:
    """The fold recognizers together, averaged: they read samples of writers none of them saw
    (another source), under the same rule as the audit."""

    def __init__(self, device: str = "cpu"):
        self.nets = []
        for fold in range(FOLD_COUNT):
            checkpoint = torch.load(FOLD_CHECKPOINT.format(fold), map_location=device, weights_only=False)
            net = rz.JudgeNet(len(checkpoint["classes"])).to(device)
            net.load_state_dict(checkpoint["model"])
            self.nets.append(net.eval())
        self.classes = list(checkpoint["classes"])
        self.device = device

    def read_probabilities(self, images: np.ndarray) -> np.ndarray:
        return np.mean([rz.predict_probabilities(net, images, self.device) for net in self.nets], 0)

    def judge_images(self, images: np.ndarray, labels: list[str], rule: BadSampleRule = BadSampleRule()):
        """(p of the label's lookalike group, top reading, is bad) per image."""
        probabilities = self.read_probabilities(images)
        group_probabilities, column_of = rz.sum_by_lookalike_group(probabilities, self.classes)
        label_probabilities = rz.get_label_group_probabilities(group_probabilities, column_of, labels)
        others = group_probabilities.copy()
        others[np.arange(len(labels)), [column_of[rz.get_lookalike_group(label)] for label in labels]] = -1
        is_bad = (label_probabilities < rule.label_below) & (others.max(1) >= rule.other_at_least)
        return label_probabilities, [self.classes[column] for column in probabilities.argmax(1)], is_bad


def find_bad_samples(samples: list[dict], scores: tuple[np.ndarray, list[str]], rule: BadSampleRule) -> list[dict]:
    """The samples the rule flags, less those KEEP lists, as the excluded.json entries."""
    probabilities, classes = scores
    group_probabilities, column_of = rz.sum_by_lookalike_group(probabilities, classes)
    bad = []
    for index, sample in enumerate(samples):
        label_column = column_of[rz.get_lookalike_group(sample["char"])]
        label_probability = float(group_probabilities[index, label_column])
        others = group_probabilities[index].copy()
        others[label_column] = -1
        best_other = int(others.argmax())
        is_kept = (sample["writer"], sample["char"], sample.get("rep")) in KEEP
        if label_probability < rule.label_below and others[best_other] >= rule.other_at_least and not is_kept:
            bad.append({"index": index, "writer": sample["writer"], "char": sample["char"], "rep": sample.get("rep"),
                        "source": sample["source"], "p_label": round(label_probability, 4),
                        "read_as": classes[int(probabilities[index].argmax())],
                        "p_read": round(float(others[best_other]), 3)})
    return bad


def save_bad_sample_sheet(bank, bad: list[dict], path: str):
    """A contact sheet of the bad samples, 16 to a row, each titled with its label and reading."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    columns = 16
    rows = max(1, -(-len(bad) // columns))
    figure, axes = plt.subplots(rows, columns, figsize=(columns * 1.0, rows * 1.25))
    axes = np.atleast_2d(axes)
    for axis in axes.flat:
        axis.axis("off")
    for axis, entry in zip(axes.flat, bad):
        points, stroke_ids = bank.get_sample_points(entry["index"]), bank.get_sample_stroke_ids(entry["index"])
        for stroke in range(int(stroke_ids.max()) + 1):
            stroke_points = points[stroke_ids == stroke]
            axis.plot(stroke_points[:, 0], -stroke_points[:, 1], "k-", lw=0.9)
            if len(stroke_points) == 1:
                axis.plot(stroke_points[:, 0], -stroke_points[:, 1], "k.", ms=2)
        axis.axhline(0, color="#bbb", lw=0.4)
        axis.axhline(bank.measure_style(entry["writer"]).cap_height, color="#ddd", lw=0.4)
        axis.set_aspect("equal")
        axis.set_title(f"{entry['char']}→{entry['read_as']} {entry['p_label']:.3f}\n{entry['writer'][-7:]}", fontsize=5.5)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(figure)


def print_reading_summary(samples: list[dict], scores: tuple[np.ndarray, list[str]]):
    """How well the out-of-fold recognizers read the real samples overall."""
    probabilities, classes = scores
    group_probabilities, column_of = rz.sum_by_lookalike_group(probabilities, classes)
    label_probabilities = rz.get_label_group_probabilities(group_probabilities, column_of, [sample["char"] for sample in samples])
    top_readings = np.array([classes[column] for column in probabilities.argmax(1)])
    strict = float(np.mean([reading == sample["char"] for reading, sample in zip(top_readings, samples)]))
    print(f"out-of-fold reading of the real samples: top guess right {strict:.1%}, label group p >= 0.5 "
          f"{float(np.mean(label_probabilities >= 0.5)):.1%}; p(label group) quartiles "
          f"{np.percentile(label_probabilities, [1, 5, 25, 50]).round(3).tolist()} (1st, 5th, 25th, 50th pct)")


def save_excluded_list(bad: list[dict], rule: BadSampleRule, sample_count: int):
    with open(EXCLUDED_JSON, "w") as file:
        json.dump({"rule": f"out-of-fold recognizer ({FOLD_COUNT} writer folds, judge design): p(label lookalike group) < "
                           f"{rule.label_below} and another group >= {rule.other_at_least}",
                   "kept_on_review": [{"writer": writer, "char": char, "rep": rep, "why": why}
                                      for (writer, char, rep), why in KEEP.items()],
                   "n_samples": sample_count, "excluded": bad}, file, ensure_ascii=False, indent=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--copies", type=int, default=COPIES)
    parser.add_argument("--rescore", action="store_true", help="reuse results/audit/scores.npz")
    parser.add_argument("--bad-p", type=float, default=BAD_LABEL_PROBABILITY)
    parser.add_argument("--bad-top", type=float, default=BAD_OTHER_PROBABILITY)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    from src.glyphbank.bank import GlyphBank
    bank = GlyphBank(is_filtered=False)
    if args.rescore:
        saved = np.load(SCORES_NPZ)
        scores = (saved["probs"], list(saved["classes"]))
    else:
        scores = score_samples(AuditSettings(args.device, args.workers, args.epochs, args.copies))
    print_reading_summary(bank.samples, scores)
    rule = BadSampleRule(args.bad_p, args.bad_top)
    bad = find_bad_samples(bank.samples, scores, rule)
    count_by_source = {}
    for entry in bad:
        count_by_source[entry["source"]] = count_by_source.get(entry["source"], 0) + 1
    print(f"extremely bad: {len(bad)} of {len(bank.samples)} ({len(bad) / len(bank.samples):.2%}) {count_by_source}")
    save_excluded_list(bad, rule, len(bank.samples))
    os.makedirs(AUDIT_DIR, exist_ok=True)
    sheet_path = os.path.join(AUDIT_DIR, "excluded.png")
    save_bad_sample_sheet(bank, sorted(bad, key=lambda entry: (entry["source"], entry["char"])), sheet_path)
    print(f"wrote {EXCLUDED_JSON} and {sheet_path}")


if __name__ == "__main__":
    main()
