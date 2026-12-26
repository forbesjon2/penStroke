"""Can the OCRs read Greek and calculus symbols, or only the glyph bank's version of them?

Both recognizers (the judge, results/checkpoints/recognizer.pt, and the audit's fold recognizers,
results/audit/fold*.pt) learned every symbol from the glyph bank: real UJI/Pendigits samples for
letters and digits, and for everything else the bank's built characters, which are one Hershey
design each, drawn with the writer's strokes. No real handwritten ∫, ∂, φ or ψ was in their
training data. This reads four kinds of samples of the same characters with both:

* omniglot: real handwriting, unfiltered (src/v2/extra.load_omniglot_letters, before the audit drops any):
  20 people's Greek lower-case letters, and their Latin ones as a control.
* hand: pen paths written here as a person would write the symbol (not the Hershey design),
  fitted to the character's usual extent, with random slant, width and wobble.
* bank: the glyph bank's built characters, for the 2.x test writers.
* model: what a 2.x checkpoint writes for the test writers.

Per set and character: how often the OCR's top reading is in the label's look-alike group
(recognizer.LOOKALIKES), the mean p of that group, and what it reads instead. The broad reader
(src/v2/reader.py) is read too once it exists; HAND is not in its training data.

    python -m src.v2.ocr_check --checkpoint results/checkpoints/hws-v2.1-small-final.pt
"""
from __future__ import annotations

import argparse
import collections
import json
import os
from dataclasses import dataclass

import numpy as np

from src.eval import recognizer as rz
from src.glyphbank.bank import GlyphBank
from src.glyphbank.symbols import GlyphRequest
from src.paths import CHECKPOINT_DIR, PROCESSED_DIR, V2_RESULTS_DIR
from src.v2 import extra
from src.v2.reader import (
    INTEGRAL,
    FormDrawer,
    list_ellipse_points,
    measure_form_extents,
    shift_points,
)

OUT_PATH = os.path.join(V2_RESULTS_DIR, "ocr-check.json")
SHEET_PATH = os.path.join(V2_RESULTS_DIR, "ocr-check.png")
CAP_HEIGHT = 700.0
TARGETS = "∫∬∮∂∉ΠΨψφϕδγμηλπθΣ"
VARIANTS = 40
REPEATS = 4               # per test writer: the bank's and the model's characters, seeds 0-3
NEATNESS = 0.7


# ---- hand-written pen paths ----------------------------------------------------------------------
# Per character: (width / height, strokes); a stroke is ("c", points) for a smooth curve through
# the points or ("p", points) for straight segments. Points in a unit box: x right, y down, (0, 0)
# the top left of the character's usual extent, (1, 1) its bottom right (src/v2/reader.FormDrawer).
HAND = {
    "∫": (0.42, [("c", INTEGRAL)]),
    "∬": (0.75, [("c", shift_points(INTEGRAL, 0, 0.55)), ("c", shift_points(INTEGRAL, 0.45, 0.55))]),
    "∮": (0.6, [("c", shift_points(INTEGRAL, 0.2, 0.6)), ("c", list_ellipse_points((0.5, 0.5), (0.42, 0.14)))]),
    "∂": (0.7, [("c", [(0.15, 0.2), (0.35, 0.03), (0.6, 0.0), (0.8, 0.12), (0.88, 0.4), (0.8, 0.72), (0.6, 0.95),
                       (0.35, 1.0), (0.15, 0.88), (0.12, 0.68), (0.3, 0.52), (0.6, 0.5), (0.85, 0.6)])]),
    "∉": (0.75, [("c", [(0.9, 0.12), (0.6, 0.08), (0.3, 0.18), (0.15, 0.5), (0.3, 0.82), (0.6, 0.92), (0.9, 0.88)]),
                 ("p", [(0.15, 0.5), (0.8, 0.5)]), ("p", [(0.75, -0.05), (0.3, 1.05)])]),
    "Π": (0.85, [("p", [(0.0, 0.05), (1.0, 0.03)]), ("p", [(0.22, 0.05), (0.2, 1.0)]), ("p", [(0.78, 0.04), (0.8, 1.0)])]),
    "Ψ": (0.85, [("c", [(0.0, 0.1), (0.08, 0.45), (0.3, 0.62), (0.5, 0.65), (0.7, 0.62), (0.92, 0.45), (1.0, 0.1)]),
                 ("p", [(0.5, 0.0), (0.5, 1.0)])]),
    "ψ": (0.8, [("c", [(0.0, 0.3), (0.08, 0.3), (0.12, 0.5), (0.2, 0.68), (0.5, 0.76), (0.8, 0.68), (0.92, 0.45), (0.95, 0.3)]),
                ("p", [(0.5, 0.0), (0.5, 1.0)])]),
    "φ": (0.8, [("c", list_ellipse_points((0.5, 0.5), (0.45, 0.22))), ("p", [(0.5, 0.0), (0.5, 1.0)])]),
    "ϕ": (0.8, [("c", [(0.3, 0.25), (0.1, 0.45), (0.2, 0.68), (0.5, 0.72), (0.85, 0.6), (0.9, 0.38), (0.7, 0.25),
                       (0.5, 0.35), (0.45, 0.6), (0.4, 1.0)])]),
    "δ": (0.6, [("c", [(0.85, 0.08), (0.6, 0.0), (0.35, 0.05), (0.3, 0.2), (0.55, 0.38), (0.85, 0.6), (0.85, 0.85),
                       (0.55, 1.0), (0.2, 0.9), (0.12, 0.65), (0.35, 0.45), (0.55, 0.38)])]),
    "γ": (0.7, [("c", [(0.0, 0.05), (0.15, 0.0), (0.3, 0.15), (0.5, 0.55), (0.4, 0.9), (0.5, 1.0), (0.6, 0.9), (0.5, 0.55),
                       (0.75, 0.15), (0.95, 0.0)])]),
    "μ": (0.7, [("p", [(0.1, 0.0), (0.1, 1.0)]),
                ("c", [(0.1, 0.35), (0.3, 0.6), (0.6, 0.55), (0.85, 0.3)]), ("c", [(0.85, 0.0), (0.86, 0.5), (0.97, 0.6)])]),
    "η": (0.6, [("c", [(0.0, 0.08), (0.12, 0.0), (0.15, 0.15), (0.15, 0.6)]),
                ("c", [(0.15, 0.2), (0.35, 0.03), (0.65, 0.0), (0.82, 0.15), (0.82, 1.0)])]),
    "λ": (0.7, [("c", [(0.1, 0.0), (0.3, 0.05), (0.55, 0.5), (0.9, 1.0)]), ("p", [(0.5, 0.4), (0.1, 1.0)])]),
    "π": (0.9, [("c", [(0.0, 0.15), (0.2, 0.02), (1.0, 0.0)]), ("p", [(0.3, 0.03), (0.25, 1.0)]),
                ("c", [(0.7, 0.02), (0.72, 0.8), (0.85, 1.0)])]),
    "θ": (0.6, [("c", list_ellipse_points((0.5, 0.5), (0.48, 0.5), count=11)), ("p", [(0.05, 0.5), (0.95, 0.5)])]),
    "Σ": (0.8, [("p", [(0.95, 0.05), (0.0, 0.0), (0.55, 0.5), (0.0, 1.0), (1.0, 0.95)])]),
}


# ---- samples -----------------------------------------------------------------------------------
@dataclass(frozen=True)
class CheckSettings:
    checkpoint: str
    data_path: str
    device: str = "cpu"


def list_test_writers(data_path: str) -> list[str]:
    with open(data_path) as file:
        return sorted(writer for writer, split in json.load(file)["split"].items() if split == "test")


def build_sample_sets(bank: GlyphBank, settings: CheckSettings) -> dict[str, list[tuple[str, list[np.ndarray]]]]:
    """name -> [(char, strokes)]: Omniglot's Greek and Latin (unfiltered), HAND's pen paths, and
    the glyph bank's and the model's characters for the test writers."""
    from src.v2.data import draw_bank_glyph
    from src.v2.sample import ModelWriter, SamplingRequest
    rng = np.random.default_rng(0)
    point_spacing = extra.measure_uji_point_spacing(bank)
    omniglot, _ = extra.load_omniglot_letters(bank, point_spacing)
    sets = {"omniglot-greek": [(sample["char"], sample["strokes"]) for sample in omniglot if sample["writer"].startswith("omg_greek")],
            "omniglot-latin": [(sample["char"], sample["strokes"]) for sample in omniglot if sample["writer"].startswith("omg_latin")]}
    extents = measure_form_extents(bank, TARGETS)
    drawer = FormDrawer(point_spacing, rng)
    sets["hand"] = [(char, drawer.draw(HAND[char], extents[char])) for char in TARGETS for _ in range(VARIANTS)]
    sets["bank"], sets["model"] = [], []
    writer = ModelWriter(settings.checkpoint, device=settings.device)
    for style in list_test_writers(settings.data_path):
        for repeat in range(REPEATS):
            for char in TARGETS:
                try:
                    request = GlyphRequest(writer=style, position=repeat, seed=repeat, neatness=NEATNESS)
                    sets["bank"].append((char, draw_bank_glyph(bank, request, char)))
                except KeyError:
                    pass
            chars = [char for char in TARGETS if writer.can_write(char)]
            try:
                written = writer.write_chars(chars, SamplingRequest(style, repeat, NEATNESS))
            except (KeyError, ValueError):
                continue
            sets["model"] += [(char, strokes) for char, (strokes, _) in zip(chars, written) if strokes]
    return sets


# ---- reading -----------------------------------------------------------------------------------
def summarize_readings(probabilities: np.ndarray, classes: list[str], labels: list[str]) -> dict:
    """Per character: how often the top reading is in the label's look-alike group, the mean p of
    that group, and the four commonest other readings."""
    group_probabilities, column_of = rz.sum_by_lookalike_group(probabilities, classes)
    per_char = collections.defaultdict(lambda: {"n": 0, "read": 0, "p": 0.0, "as": collections.Counter()})
    for index, label in enumerate(labels):
        top_reading = classes[int(probabilities[index].argmax())]
        counts = per_char[label]
        counts["n"] += 1
        counts["read"] += int(rz.is_read_as_same(top_reading, label))
        counts["p"] += float(group_probabilities[index, column_of[rz.get_lookalike_group(label)]])
        if not rz.is_read_as_same(top_reading, label):
            counts["as"][top_reading] += 1
    return {char: {"n": counts["n"], "read": round(counts["read"] / counts["n"], 3), "p": round(counts["p"] / counts["n"], 3),
                   "read_as": "".join(reading for reading, _ in counts["as"].most_common(4))}
            for char, counts in per_char.items()}


def get_overall_read_share(summary: dict) -> float:
    return round(sum(row["n"] * row["read"] for row in summary.values()) / max(1, sum(row["n"] for row in summary.values())), 3)


def load_readers(device: str) -> dict:
    """name -> a reader with .classes and .read_probabilities(images): the fold recognizers, the
    judge, and the broad reader once it exists."""
    from src import weights
    from src.pipeline.audit import FoldEnsemble
    readers = {"fold": FoldEnsemble(device), "judge": rz.Recognizer(device=device)}
    if weights.has_checkpoint(rz.BROAD_READER_CHECKPOINT):
        readers["broad"] = rz.Recognizer(rz.BROAD_READER_CHECKPOINT, device)
    return readers


def read_sample_sets(sets: dict, readers: dict) -> dict:
    """name -> {"samples", <reader>: per-character summary, <reader>_overall: share read}."""
    results = {}
    for name, items in sets.items():
        labels = [char for char, _ in items]
        images = np.stack([rz.draw_image(strokes, CAP_HEIGHT) for _, strokes in items])
        results[name] = {"samples": len(items)}
        for reader_name, reader in readers.items():
            results[name][reader_name] = summarize_readings(reader.read_probabilities(images), reader.classes, labels)
        for reader_name in readers:
            results[name][f"{reader_name}_overall"] = get_overall_read_share(results[name][reader_name])
        print(f"{name}: {len(items)} samples; read (look-alike group) fold {results[name]['fold_overall']:.1%}, "
              f"judge {results[name]['judge_overall']:.1%}"
              + (f", broad reader {results[name]['broad_overall']:.1%}" if "broad" in readers else ""), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=os.path.join(CHECKPOINT_DIR, "hws-v2.1-small-final.pt"))
    parser.add_argument("--data", default=os.path.join(PROCESSED_DIR, "v2_chars-2.1.json"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    settings = CheckSettings(args.checkpoint, args.data, args.device)
    sets = build_sample_sets(GlyphBank(), settings)
    results = {"checkpoint": os.path.basename(args.checkpoint), "test_writers": list_test_writers(args.data),
               "sets": read_sample_sets(sets, load_readers(args.device))}
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as file:
        json.dump(results, file, ensure_ascii=False, indent=1)
    save_sheet(sets, results, SHEET_PATH)
    print(f"-> {OUT_PATH}, {SHEET_PATH}")


def save_sheet(sets: dict, results: dict, path: str) -> None:
    """Four samples of each target from each set, with what the judge (and broad reader) read."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    per_set = 4
    names = ["omniglot-greek", "hand", "bank", "model"]
    figure, axes = plt.subplots(len(TARGETS), per_set * len(names), figsize=(per_set * len(names) * 0.8, len(TARGETS) * 0.9))
    for row, char in enumerate(TARGETS):
        for column, name in enumerate(names):
            samples = [strokes for label, strokes in sets[name] if label == char][:per_set]
            for slot in range(per_set):
                axis = axes[row, column * per_set + slot]
                axis.axis("off")
                if slot < len(samples):
                    for stroke in samples[slot]:
                        axis.plot(stroke[:, 0], -stroke[:, 1], "k-", lw=1)
                    axis.set_aspect("equal")
                if slot == 0 and column == 0:
                    axis.set_title(char, loc="left", fontsize=9)
                if row == 0 and slot == 0:
                    axis.text(0, 1.6, name, transform=axis.transAxes, fontsize=8)
    set_results = results["sets"]
    for row, char in enumerate(TARGETS):
        parts = []
        for name in names:
            judged = set_results[name]["judge"].get(char)
            broad = set_results[name].get("broad", {}).get(char)
            parts.append((f"{name} {judged['read']:.0%}" + (f"/{broad['read']:.0%}" if broad else "")) if judged else f"{name} -")
        readers = "judge/broad" if "broad" in set_results["hand"] else "judge"
        axes[row, -1].text(1.05, 0.5, f"{readers}: " + ", ".join(parts), transform=axes[row, -1].transAxes, fontsize=7, va="center")
    figure.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
