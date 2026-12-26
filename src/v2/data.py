"""Training data for the 2.x model: single characters, each with a few of its writer's samples
of other characters as the style to write it in.

    python -m src.v2.data        # writes data/processed/v2_chars.npz and v2_chars.json

Every writer of the glyph bank (UJI Pen Characters v2 and Pendigits, CC BY 4.0; train, val and
test splits, kept apart by writer) contributes:

* their own samples, every repetition, as recorded (scaled to the common cap height);
* for letter writers (UJI), the characters the glyph bank builds from their strokes
  (src/glyphbank/symbols.py: math symbols, Greek, accented letters), BUILT_VARIANTS copies each
  with different pieces of the writer's own ink and different noise.

Training (src/v2/char_data.TrainingSampler) picks a group of characters by its share
(src/v2/charset.GROUP_SHARES), a
character of that group, a train writer who can write it, and one of their samples of it; the
style is STYLE_SAMPLE_COUNT of that writer's own samples of other characters. The same small random slant,
size and turn is applied to the target and its style samples, so the style says how to write it.

Each character's length cap (points) is set here from the data, for sampling.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field

import numpy as np

from src.glyphbank import symbols
from src.glyphbank.bank import GlyphBank
from src.paths import PROCESSED_DIR, json_path_for
from src.seeds import make_rng
from src.strokes import align_left, augment_points, join_strokes
from src.v2 import charset as cs2
from src.v2.char_data import pack_samples, save_npz_with_digest
from src.v2.encoding import CAP_FACTOR, CAP_MIN, MAX_POINTS, measure_density

OUT_NPZ = os.path.join(PROCESSED_DIR, "v2_chars.npz")
BUILT_VARIANTS = 3
BUILD_NEATNESS = 0.5


# ---- one glyph as the glyph bank writes it ----------------------------------------------------------
def draw_check_mark(bank: GlyphBank, request: symbols.GlyphRequest) -> list[np.ndarray]:
    """The radical's fixed part, the check mark (src/v2/charset.CHECK_MARK), drawn with the
    writer's own dash like the glyph bank's other built symbols. It ends at its top right."""
    builder = symbols.SymbolBuilder(bank, request, symbols.make_symbol_rng(request, "√check"))
    stroke = builder.finish_glyph([builder.draw_polyline(cs2.CHECK_MARK, 0)])[0]
    # the check is one stroke that must end at the top, where the bar starts
    return [stroke[::-1] if stroke[-1, 1] > stroke[0, 1] else stroke]


def draw_bank_glyph(bank: GlyphBank, request: symbols.GlyphRequest, char: str) -> list[np.ndarray]:
    """One character as the glyph bank writes it, as strokes ((n, 2) arrays, font units, baseline
    0, y down, ink left at x = 0): one of the writer's samples, augmented, or built. Raises
    KeyError if the writer can't write it."""
    try:
        if char == "√":
            strokes = draw_check_mark(bank, request)
        elif bank.has_sample(request.writer, char):
            strokes = _draw_own_sample(bank, request, char)
        else:
            strokes = symbols.build_symbol(bank, request, char)
    except (KeyError, ValueError) as error:
        raise KeyError(str(error)) from None
    return align_left([np.asarray(stroke, float) for stroke in strokes if len(stroke)])


def _draw_own_sample(bank: GlyphBank, request: symbols.GlyphRequest, char: str) -> list[np.ndarray]:
    indices = bank.get_sample_indices(request.writer, char)
    index = indices[(request.position + request.seed) % len(indices)]
    rng = make_rng(request.seed, request.writer, char, request.position)
    points = augment_points(bank.get_sample_points(index).astype(np.float64), rng, request.neatness)
    stroke_ids = bank.get_sample_stroke_ids(index)
    return [points[stroke_ids == stroke] for stroke in range(int(stroke_ids.max()) + 1) if (stroke_ids == stroke).any()]


# ---- building the data file ---------------------------------------------------------------------------
@dataclass
class CollectedSamples:
    """The samples gathered so far, one entry per sample in each list, and what was left out."""
    points: list = field(default_factory=list)
    stroke_ids: list = field(default_factory=list)
    chars: list = field(default_factory=list)
    writers: list = field(default_factory=list)
    is_own: list = field(default_factory=list)
    dropped: dict = field(default_factory=lambda: {"too_long": 0, "cannot_build": 0})

    def add(self, sample: tuple[np.ndarray, np.ndarray], char: str, writer: str, is_own: bool):
        points, stroke_ids = sample
        self.points.append(points.astype(np.float32))
        self.stroke_ids.append(stroke_ids.astype(np.int16))
        self.chars.append(char)
        self.writers.append(writer)
        self.is_own.append(is_own)


def build(out_npz: str = OUT_NPZ, extra: str | None = None, derived: str | None = None) -> dict:
    """Write the data file pair at out_npz; returns its .json contents.
    extra: more writers' own samples (src/v2/extra.py: v2_extra.npz), added as they are.
    derived: characters made from the writers' pen paths (src/v2/derive.py: v2_derived.npz),
    added as built samples (never style samples)."""
    started = time.time()
    bank = GlyphBank()
    split_of = {sample["writer"]: sample["split"] for sample in bank.samples}
    vocabulary = cs2.list_model_chars()
    collected = CollectedSamples()
    for writer in bank.writers:
        collect_writer_samples(bank, writer, vocabulary, collected)
    extra_info = derived_info = None
    if extra:
        extra_info = add_extra_samples(extra, set(vocabulary), collected)
        split_of.update(extra_info.pop("split"))
    if derived:
        derived_info = add_derived_samples(derived, set(vocabulary), collected)
    char_list, writer_list = sorted(set(collected.chars)), sorted(set(collected.writers))
    points, stroke_ids, counts = pack_samples(collected.points, collected.stroke_ids)
    char_ids = number_items(collected.chars, char_list)
    writer_ids = number_items(collected.writers, writer_list)
    is_own = np.array(collected.is_own, bool)
    char_median, density, caps = measure_length_caps(collected, counts)
    digest = save_npz_with_digest(out_npz, pts=points, sids=stroke_ids, n=counts, char=char_ids,
                                  writer=writer_ids, own=is_own)
    manifest = {
        "built": time.strftime("%Y-%m-%d"),
        "sources": "glyph bank: UJI Pen Characters v2 + Pendigits (CC BY 4.0, tier A); built symbols "
                   "from the same writers' strokes and Hershey designs (src/glyphbank/symbols.py)",
        "samples": len(counts), "own": int(is_own.sum()), "built_samples": int((~is_own).sum()),
        "built_variants": BUILT_VARIANTS, "build_neatness": BUILD_NEATNESS, "max_points": MAX_POINTS,
        "dropped": collected.dropped, "npz_sha256": digest,
        "excluded_by_audit": len(bank.excluded_indices), "extra": extra_info, "derived": derived_info,
        "composed_by_layout": "superscripts, subscripts, vulgar fractions, ∛ ∜, accented letters, "
                              "look-alikes (src/v2/charset.composed_by_layout): not in the data",
        "cap_rule": f"cap(char, writer) = clip(ceil(caps[char] * density(writer)), {CAP_MIN}, {MAX_POINTS}); "
                    f"caps[char] = {CAP_FACTOR} * p99 of the char's lengths over their writers' density",
        "font_units": {"baseline": 0, "y_axis": "down", "cap_height": 700.0},
    }
    info = {"manifest": manifest, "chars": char_list, "writers": writer_list,
            "split": {writer: split_of[writer] for writer in writer_list}, "caps": caps,
            "char_median": char_median, "density": density}
    with open(json_path_for(out_npz), "w") as file:
        json.dump(info, file, ensure_ascii=False, indent=1)
    print(f"{len(counts)} samples ({manifest['own']} own, {manifest['built_samples']} built), {len(char_list)} "
          f"characters, {len(writer_list)} writers; dropped {collected.dropped} [{time.time() - started:.0f}s]")
    return info


def collect_writer_samples(bank: GlyphBank, writer: str, vocabulary: list[str], collected: CollectedSamples):
    """The writer's own samples of the vocabulary, every repetition as recorded, and, for a
    letter writer, BUILT_VARIANTS built copies of each character they never wrote."""
    own_chars = bank.list_own_chars(writer)
    is_letter_writer = any(char.isalpha() for char in own_chars)
    for char in vocabulary:
        if char in own_chars:
            for index in bank.get_sample_indices(writer, char):
                if bank.samples[index]["n_points"] > MAX_POINTS:
                    collected.dropped["too_long"] += 1
                    continue
                points = bank.get_sample_points(index).astype(np.float32)
                points[:, 0] -= points[:, 0].min()
                collected.add((points, bank.get_sample_stroke_ids(index)), char, writer, True)
        elif is_letter_writer:
            collect_built_variants(bank, writer, char, collected)


def collect_built_variants(bank: GlyphBank, writer: str, char: str, collected: CollectedSamples):
    for variant in range(BUILT_VARIANTS):
        try:
            strokes = draw_bank_glyph(bank, symbols.GlyphRequest(writer, variant, variant, BUILD_NEATNESS), char)
        except KeyError:
            collected.dropped["cannot_build"] += variant == 0
            return
        points, stroke_ids = join_strokes(strokes)
        if len(points) > MAX_POINTS:
            collected.dropped["too_long"] += 1
            continue
        collected.add((points, stroke_ids), char, writer, False)


def load_sample_file(npz_path: str) -> tuple[dict, dict]:
    """(arrays, .json contents) of a data file pair such as v2_extra or v2_derived."""
    with np.load(npz_path) as arrays:
        loaded = {key: arrays[key] for key in ("pts", "sids", "n", "char", "writer")}
    with open(json_path_for(npz_path)) as file:
        return loaded, json.load(file)


def add_extra_samples(extra: str, vocabulary: set, collected: CollectedSamples) -> dict:
    """Add src/v2/extra.py's samples as own samples; returns the manifest entry, plus "split"."""
    arrays, info = load_sample_file(extra)
    collected.dropped["extra_not_in_vocab"] = 0
    for row in range(len(arrays["n"])):
        char, count = info["chars"][arrays["char"][row]], int(arrays["n"][row])
        if char not in vocabulary:
            collected.dropped["extra_not_in_vocab"] += 1
            continue
        if count > MAX_POINTS:
            collected.dropped["too_long"] += 1
            continue
        collected.add((arrays["pts"][row, :count], arrays["sids"][row, :count]), char,
                      info["writers"][arrays["writer"][row]], True)
    return {"file": os.path.basename(extra), "npz_sha256": info["manifest"]["npz_sha256"],
            "samples": len(arrays["n"]), "sources": info["manifest"]["sources"],
            "per_source_split": info["manifest"]["per_source_split"], "split": info["split"]}


def add_derived_samples(derived: str, vocabulary: set, collected: CollectedSamples) -> dict:
    """Add src/v2/derive.py's characters as built samples of writers already in; returns the
    manifest entry."""
    arrays, info = load_sample_file(derived)
    known_writers = set(collected.writers)
    collected.dropped["derived_not_in_vocab"] = collected.dropped["derived_unknown_writer"] = 0
    for row in range(len(arrays["n"])):
        char, writer = info["chars"][arrays["char"][row]], info["writers"][arrays["writer"][row]]
        count = int(arrays["n"][row])
        if char not in vocabulary:
            collected.dropped["derived_not_in_vocab"] += 1
            continue
        if writer not in known_writers:
            collected.dropped["derived_unknown_writer"] += 1
            continue
        collected.add((arrays["pts"][row, :count], arrays["sids"][row, :count]), char, writer, False)
    return {"file": os.path.basename(derived), "npz_sha256": info["manifest"]["npz_sha256"],
            "samples": len(arrays["n"]), "keep_rule": info["manifest"]["keep_rule"]}


def number_items(items: list[str], names: list[str]) -> np.ndarray:
    """Each item's index in names, as int32."""
    index_of = {name: index for index, name in enumerate(names)}
    return np.array([index_of[item] for item in items], np.int32)


def measure_length_caps(collected: CollectedSamples, counts: np.ndarray) -> tuple[dict, dict, dict]:
    """(median length of each character's own samples, each writer's point density, each
    character's length cap before density). Tablets and writers differ ~3x in how densely they
    sample a stroke, so a cap is set on lengths relative to the writer's density."""
    char_list, writer_list = sorted(set(collected.chars)), sorted(set(collected.writers))
    char_ids, writer_ids = number_items(collected.chars, char_list), number_items(collected.writers, writer_list)
    is_own = np.array(collected.is_own, bool)
    char_median = {char: float(np.median(counts[(char_ids == char_id) & is_own]))
                   for char_id, char in enumerate(char_list) if ((char_ids == char_id) & is_own).any()}
    density = {writer: measure_density([(collected.chars[row], counts[row])
                                        for row in np.flatnonzero((writer_ids == writer_id) & is_own)], char_median)
               for writer_id, writer in enumerate(writer_list)}
    relative = counts / np.array([density[writer] for writer in collected.writers])
    caps = {char: float(max(CAP_MIN / 2, CAP_FACTOR * np.percentile(relative[char_ids == char_id], 99)))
            for char_id, char in enumerate(char_list)}
    return char_median, density, caps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=OUT_NPZ, help="the .npz to write (its .json alongside)")
    parser.add_argument("--extra", default=None, help="more writers' samples, from src/v2/extra.py")
    parser.add_argument("--derived", default=None, help="characters made from pen paths, from src/v2/derive.py")
    args = parser.parse_args()
    build(args.out, args.extra, args.derived)


if __name__ == "__main__":
    main()
