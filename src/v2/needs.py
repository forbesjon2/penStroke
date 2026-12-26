"""Which characters need more data: real samples per character in a 2.x data file's train split,
against how well a checkpoint writes them on held-out writers (src/v2/evaluate.py's per-character
results) and how well the glyph bank does.

    python -m src.v2.needs --data data/processed/v2_chars-2.2.npz \
        --eval results/v2/hws-v2.1-small-val.json --out results/v2/char_needs-val.csv

Per-character rates rest on 12 samples (6 writers x 2 seeds): about +-14 points.

The "focus" column marks what the model writes itself (not what layout composes) and writes
legibly less often than --focus-below, by the judge or by the broad reader (src/v2/reader.py)
where the evaluation has it: the characters src/v2/train.py --focus trains on far more
often. Pick them on the val split (--eval ...-val.json), so the test split stays a fair test.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json

import numpy as np

from src.paths import json_path_for
from src.v2 import charset as cs2

KINDS = ("letter", "digit", "punct", "math", "greek", "latin")


def count_train_samples(data_path: str):
    """(chars of the file, real samples per char, real writers per char, built samples per char)
    in the data file's train split."""
    with open(json_path_for(data_path)) as file:
        info = json.load(file)
    arrays = np.load(data_path)
    chars = np.array(info["chars"])[arrays["char"]]
    writers = np.array(info["writers"])[arrays["writer"]]
    is_own = arrays["own"]
    is_train = np.array([info["split"][writer] == "train" for writer in writers])
    real_counts = collections.Counter(chars[is_own & is_train])
    real_writers = collections.defaultdict(set)
    for char, writer in zip(chars[is_own & is_train], writers[is_own & is_train]):
        real_writers[char].add(writer)
    return info["chars"], real_counts, real_writers, collections.Counter(chars[~is_own & is_train])


def get_char_kind(char: str) -> str:
    """letter, digit or punct for the core characters, else the character's group."""
    group = cs2.get_group(char)
    if group == "core":
        return "letter" if char.isalpha() else "digit" if char.isdigit() else "punct"
    return group


def is_focus_char(char: str, legibility: dict, focus_below: float) -> bool:
    """Written by the model itself and read under focus_below by the judge or the broad reader."""
    return (min(legibility["lenient"], legibility.get("lenient_broad", 1.0)) < focus_below
            and not cs2.is_composed_by_layout(char) and not cs2.is_assembled_by_layout(char))


def build_need_rows(data_path: str, evaluation: dict, focus_below: float) -> list[dict]:
    """One row per character the evaluation scored: its samples, legibility and focus mark."""
    chars, real_counts, real_writers, built_counts = count_train_samples(data_path)
    model_per_char = evaluation["v2"]["chars"]["per_char"]
    bank_per_char = evaluation.get("glyphbank", {}).get("chars", {}).get("per_char", {})
    rows = []
    for char in chars:
        if char not in model_per_char:
            continue
        legibility = model_per_char[char]
        commonest_readings = collections.Counter(legibility["read_as"]).most_common(2)
        rows.append({"char": char, "group": get_char_kind(char), "real": real_counts.get(char, 0),
                     "real_writers": len(real_writers.get(char, ())), "built": built_counts.get(char, 0),
                     "v2": round(legibility["lenient"], 3),
                     "v2_broad": round(legibility.get("lenient_broad", float("nan")), 3),
                     "bank": round(bank_per_char.get(char, {}).get("lenient", float("nan")), 3),
                     "v2_reads_as": " ".join(f"{reading}×{count}" for reading, count in commonest_readings),
                     "focus": int(is_focus_char(char, legibility, focus_below))})
    return rows


def save_rows(rows: list[dict], path: str) -> None:
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def describe_needs(rows: list[dict], checkpoint: str, focus_below: float) -> str:
    """By group: chars without or with few real samples and legibility; then the weak and focus ones."""
    lines = ["group      chars  no-real  <50real  v2-legible(mean)  bank(mean)  chars<50%legible"]
    for kind in KINDS:
        kind_rows = [row for row in rows if row["group"] == kind]
        lines.append(f"{kind:9s} {len(kind_rows):6d} {sum(row['real'] == 0 for row in kind_rows):8d} "
                     f"{sum(0 < row['real'] < 50 for row in kind_rows):8d} {np.mean([row['v2'] for row in kind_rows]):15.1%} "
                     f"{np.nanmean([row['bank'] for row in kind_rows]):11.1%} {sum(row['v2'] < 0.5 for row in kind_rows):10d}")
    lines.append("")
    weak = sorted([row for row in rows if row["v2"] < 0.5], key=lambda row: (row["real"] > 0, row["v2"]))
    lines.append(f"{len(weak)} of {len(rows)} characters written legibly under half the time by {checkpoint}:")
    for kind in KINDS:
        kind_rows = [row for row in weak if row["group"] == kind]
        if kind_rows:
            lines.append(f"  {kind} ({len(kind_rows)}): " + " ".join(
                f"{row['char']}[{row['real']}r {row['v2']:.0%}]" for row in sorted(kind_rows, key=lambda row: row["v2"])))
    focus = [row["char"] for row in rows if row["focus"]]
    lines.append(f"\nfocus (legible under {focus_below:.0%}, written by the model): {len(focus)}: {''.join(focus)}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/v2_chars-2.2.npz")
    parser.add_argument("--eval", default="results/v2/hws-v2.1-small-val.json")
    parser.add_argument("--out", default="results/v2/char_needs-val.csv")
    parser.add_argument("--focus-below", type=float, default=0.75, help="legibility under which a character is a focus one")
    args = parser.parse_args()
    with open(args.eval) as file:
        evaluation = json.load(file)
    rows = build_need_rows(args.data, evaluation, args.focus_below)
    save_rows(rows, args.out)
    print(describe_needs(rows, evaluation["checkpoint"], args.focus_below))


if __name__ == "__main__":
    main()
