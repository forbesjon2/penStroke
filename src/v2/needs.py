"""Which characters need more data: real samples per character in a 2.x data file's train split,
against how well a checkpoint writes them on held-out writers (src/v2/evaluate.py's per-character
results) and how well the glyph bank does.

    python -m src.v2.needs --data data/processed/v2_chars-2.2.npz \
        --eval results/v2/hws-v2.1-small-val.json --out results/v2/char_needs-val.csv

Per-character rates rest on 12 samples (6 writers x 2 seeds): about +-14 points.

The "focus" column marks what the model writes itself (not what layout composes) and writes
legibly less often than --focus-below, by the judge or by the broad reader (src/v2/reader.py)
where the evaluation has it: the characters src/v2/train.py --focus trains on far more often. Pick them on the val split (--eval ...-val.json), so the test split stays a fair test.
"""
import argparse
import collections
import csv
import json

import numpy as np

from src.v2 import charset as cs2

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/processed/v2_chars-2.2.npz")
ap.add_argument("--eval", default="results/v2/hws-v2.1-small-val.json")
ap.add_argument("--out", default="results/v2/char_needs-val.csv")
ap.add_argument("--focus-below", type=float, default=0.75, help="legibility under which a character is a focus one")
args = ap.parse_args()

with open(args.data.replace(".npz", ".json")) as f:
    m = json.load(f)
z = np.load(args.data)
ch = np.array(m["chars"])[z["char"]]
wr = np.array(m["writers"])[z["writer"]]
own = z["own"]
tr = np.array([m["split"][w] == "train" for w in wr])
real = collections.Counter(ch[own & tr])
real_w = collections.defaultdict(set)
for c, w in zip(ch[own & tr], wr[own & tr]):
    real_w[c].add(w)
built = collections.Counter(ch[~own & tr])
with open(args.eval) as f:
    ev = json.load(f)
v2 = ev["v2"]["chars"]["per_char"]
gb = ev.get("glyphbank", {}).get("chars", {}).get("per_char", {})

def kind(c):
    g = cs2.group_of(c)
    if g == "core":
        return "letter" if c.isalpha() else "digit" if c.isdigit() else "punct"
    return g

rows = []
for c in m["chars"]:
    if c not in v2:
        continue
    reads = collections.Counter(v2[c]["read_as"]).most_common(2)
    rows.append({"char": c, "group": kind(c), "real": real.get(c, 0), "real_writers": len(real_w.get(c, ())),
                 "built": built.get(c, 0), "v2": round(v2[c]["lenient"], 3),
                 "v2_broad": round(v2[c].get("lenient_broad", float("nan")), 3),
                 "bank": round(gb.get(c, {}).get("lenient", float("nan")), 3),
                 "v2_reads_as": " ".join(f"{a}×{n}" for a, n in reads),
                 "focus": int(min(v2[c]["lenient"], v2[c].get("lenient_broad", 1.0)) < args.focus_below
                              and not cs2.composed_by_layout(c) and c != "√")})
with open(args.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

# by group: real count buckets and legibility
print("group      chars  no-real  <50real  v2-legible(mean)  bank(mean)  chars<50%legible")
for g in ("letter", "digit", "punct", "math", "greek", "latin"):
    r = [x for x in rows if x["group"] == g]
    print(f"{g:9s} {len(r):6d} {sum(x['real'] == 0 for x in r):8d} {sum(0 < x['real'] < 50 for x in r):8d} "
          f"{np.mean([x['v2'] for x in r]):15.1%} {np.nanmean([x['bank'] for x in r]):11.1%} {sum(x['v2'] < 0.5 for x in r):10d}")
print()
need = sorted([x for x in rows if x["v2"] < 0.5], key=lambda x: (x["real"] > 0, x["v2"]))
print(f"{len(need)} of {len(rows)} characters written legibly under half the time by {ev['checkpoint']}:")
for g in ("letter", "digit", "punct", "math", "greek", "latin"):
    r = [x for x in need if x["group"] == g]
    if r:
        print(f"  {g} ({len(r)}): " + " ".join(f"{x['char']}[{x['real']}r {x['v2']:.0%}]" for x in sorted(r, key=lambda x: x['v2'])))
focus = [x["char"] for x in rows if x["focus"]]
print(f"\nfocus (legible under {args.focus_below:.0%}, written by the model): {len(focus)}: {''.join(focus)}")
