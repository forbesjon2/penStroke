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

from src.pipeline.normalize import TARGET_CAP

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "spacing")
WORDS = ["it", "is", "an", "of", "on", "up", "by", "we", "cat", "dog", "box", "jet", "sun", "map",
         "key", "fix", "quiz", "jump", "five", "word", "Tom", "Ada", "2x", "x4", "10", "37",
         "x is 8", "go up", "a cat", "by 2"]
OVERLAP = 0.25     # neighbours overlap when they share more than this share of the narrower one's width
MIN_WIDTH = 0.15   # cap heights: a letter as narrow as i or 1 counts as at least this wide


def _write_words(args):
    """One writer: write every word; return [(word, letters, stopped)], letters = one list of
    strokes ((k, 2) lists) per non-space character of the word, empty where it got no ink."""
    kind, ckpt, writer, words, seeds, neatness = args
    import torch
    torch.set_num_threads(1)
    out = []
    for word in words:
        n_letters = sum(c != " " for c in word)
        for sd in seeds:
            letters: list[list] = [[] for _ in range(n_letters)]
            if kind in ("v2", "v2-glyphbank"):
                from src.v2.layout import compose
                items, _ = compose(word, writer, sd, neatness, source="model" if kind == "v2" else "glyphbank",
                                   checkpoint=ckpt)
                chars_ = [it for it in items if not it.label.startswith("bar:")]
                for k, it in enumerate(chars_[:n_letters]):
                    letters[k] = [np.asarray(q)[:, :2].tolist() for q in it.strokes]
                stopped = True
                if kind == "v2":
                    from src.v2.layout import get_source
                    stopped = not any(i["capped"] for i in get_source("model", ckpt).last_info)
            else:
                from src.glyphbank.bank import get_bank
                try:
                    _, groups, _ = get_bank()._compose(word, writer, sd, neatness)
                except KeyError:
                    continue
                for k, (_, grp) in enumerate(groups):
                    letters[k] = [g[:, :2].tolist() for g in grp]
                stopped = True
            out.append((word, letters, stopped))
    return writer, out


def _extent(strokes) -> tuple[float, float]:
    xs = np.concatenate([np.asarray(s, float)[:, 0] for s in strokes])
    return float(xs.min()), float(xs.max())


def score(kind: str, ckpt: str | None, words=WORDS, writers=None, seeds=(0,), neatness=0.9,
          workers: int = 4, split: str = "test") -> dict:
    from src.eval.legibility import split_of, writers_of
    from src.eval.recognizer import Recognizer, lenient_group
    from src.glyphbank.bank import get_bank
    writers = list(writers or writers_of(split))
    judge = Recognizer()
    bank = get_bank()
    jobs = [(kind, ckpt, w, list(words), list(seeds), neatness) for w in writers]
    with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        written = pool.map(_write_words, jobs)
    rows = []
    for w, items in written:
        # writers of real words (plc_*) aren't in the glyph bank; their words are scaled to the
        # standard cap height (src/pipeline/parse_plucoll.py)
        cap = bank.style_metrics(w).cap_height if w in bank.writers else TARGET_CAP
        # read every inked letter in one batch
        flat = [(i, k) for i, (_, L, _) in enumerate(items) for k, s in enumerate(L) if s]
        preds = judge.recognize([([np.asarray(s)[:, :2] for s in items[i][1][k]], cap) for i, k in flat])
        read = dict(zip(flat, preds))
        for i, (word, L, stopped) in enumerate(items):
            pos = [j for j, c in enumerate(word) if c != " "]
            chars = [word[j] for j in pos]
            inked = [bool(s) for s in L]
            ok = [inked[k] and lenient_group(read[(i, k)]) == lenient_group(c) for k, c in enumerate(chars)]
            pairs = []
            for k in range(len(chars) - 1):
                if not (inked[k] and inked[k + 1]):
                    continue
                (la, ra), (lb, rb) = _extent(L[k]), _extent(L[k + 1])
                wa, wb = max(ra - la, MIN_WIDTH * cap), max(rb - lb, MIN_WIDTH * cap)
                shared = (min(ra, rb) - max(la, lb)) / min(wa, wb)
                pairs.append({"space": pos[k + 1] - pos[k] > 1, "gap": (lb - ra) / cap,
                              "overlap": shared > OVERLAP, "backwards": lb + rb < la + ra})
            bad = any(p["overlap"] or p["backwards"] for p in pairs)
            rows.append({"writer": w, "word": word, "stopped": bool(stopped), "found": sum(inked),
                         "letters": len(chars), "read": int(sum(ok)),
                         "read_as": [read.get((i, k), "") for k in range(len(chars))],
                         "pairs": pairs,
                         "readable": bool(stopped and all(inked) and all(ok) and not bad)})
    pairs = [p for r in rows for p in r["pairs"]]
    n_letters = sum(r["letters"] for r in rows)

    def gaps(space):
        g = [p["gap"] for p in pairs if p["space"] == space]
        return [float(np.percentile(g, q)) for q in (25, 50, 75)] if g else None
    summary = {
        "words": len(rows),
        "readable": float(np.mean([r["readable"] for r in rows])) if rows else None,
        "letters_read": sum(r["read"] for r in rows) / max(n_letters, 1),
        "letters_found": sum(r["found"] for r in rows) / max(n_letters, 1),
        "pairs": len(pairs),
        "overlapping": float(np.mean([p["overlap"] for p in pairs])) if pairs else None,
        "backwards": float(np.mean([p["backwards"] for p in pairs])) if pairs else None,
        "gap_quartiles": gaps(False),            # cap heights, neighbours in a word
        "space_gap_quartiles": gaps(True),       # neighbours across a space
        "stopped": float(np.mean([r["stopped"] for r in rows])) if rows else None,
    }
    return {"summary": summary, "rows": rows, "writers": list(writers),
            "splits": {w: split_of(w) for w in writers}, "seeds": list(seeds),
            "neatness": neatness, "words": list(words)}


def describe(name: str, s: dict) -> str:
    g, sg = s["gap_quartiles"], s["space_gap_quartiles"]

    def q(v):
        return f"{v[1]:.2f} [{v[0]:.2f}-{v[2]:.2f}]" if v else "-"

    def pct(v):
        return f"{v:.1%}" if v is not None else "-"
    return (f"{name}: {s['words']} words, readable {pct(s['readable'])}; letters read {pct(s['letters_read'])}, "
            f"found {pct(s['letters_found'])}; neighbours overlapping {pct(s['overlapping'])}, "
            f"backwards {pct(s['backwards'])}; gap {q(g)}, across a space {q(sg)} cap heights; "
            f"stopped {pct(s['stopped'])}")


def main():
    ap = argparse.ArgumentParser()
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--v2", help="a v2 checkpoint: its characters, placed by src/v2/layout.py")
    which.add_argument("--v2-glyphbank", action="store_true", help="the glyph bank's characters, placed by src/v2/layout.py")
    which.add_argument("--glyphbank", action="store_true", help="score the glyph bank (reference)")
    ap.add_argument("--split", default="test", help="score this split's letter writers (default test)")
    ap.add_argument("--writers", default=None, help="comma-separated writers (overrides --split)")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    t0 = time.time()
    if args.glyphbank:
        kind, ckpt = "glyphbank", None
    elif args.v2_glyphbank:
        kind, ckpt = "v2-glyphbank", None
    else:
        kind, ckpt = "v2", args.v2
    res = score(kind, ckpt, writers=args.writers.split(",") if args.writers else None,
                seeds=[int(s) for s in args.seeds.split(",")], workers=args.workers, split=args.split)
    name = args.name or {"glyphbank": "glyphbank", "v2-glyphbank": "glyphbank-layout-v2"}.get(kind) or \
        os.path.basename(ckpt).replace(".pt", "")
    name += "" if args.name or args.writers else f"-{args.split}"
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(describe("spacing " + name, res["summary"]) + f"  [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
