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

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "legibility")


def writers_of(split: str = "test", letters: bool = True) -> list[str]:
    """The writers of a split (meta.json); letters: only those who wrote letters (not Pendigits)."""
    with open(os.path.join(ROOT, "data", "processed", "meta.json")) as f:
        meta = json.load(f)
    out = {m["writer"] for m in meta if m["split"] == split and (not letters or m["char"].isalpha())}
    return sorted(out)


@functools.lru_cache(maxsize=1)
def _splits() -> dict:
    with open(os.path.join(ROOT, "data", "processed", "meta.json")) as f:
        return {m["writer"]: m["split"] for m in json.load(f)}


def split_of(writer: str) -> str:
    return _splits().get(writer, "unknown")


def _write_all(args):
    """One writer: write every character, return [(char, strokes, stopped)]."""
    kind, ckpt, writer, chars, seeds, neatness = args
    import torch
    torch.set_num_threads(1)
    out = []
    if kind == "v2":
        from src.v2.evaluate import write_singles
        out = write_singles(ckpt, writer, chars, seeds, neatness)
    else:
        from src.glyphbank.bank import get_bank
        bank = get_bank()
        for c in chars:
            for sd in seeds:
                try:
                    o = bank.write(c, style=writer, seed=sd, neatness=neatness)
                except ValueError:
                    continue
                out.append((c, o["strokes"], True))
    return writer, out


def score(kind: str, ckpt: str | None, chars: list[str], writers=None, seeds=(0,), neatness=0.9,
          workers: int = 4, split: str = "test") -> dict:
    from src import charset as cs
    from src.eval.recognizer import BROAD_CKPT, Recognizer, lenient_group
    from src.glyphbank.bank import get_bank
    judge = Recognizer()
    # the broad reader (src/v2/reader.py), where it exists: a second score that doesn't ask for the
    # glyph bank's one design of each symbol
    from src import weights
    broad = Recognizer(BROAD_CKPT) if weights.exists(BROAD_CKPT) else None
    known = set(judge.classes)
    chars = [c for c in chars if c in known]
    bank = get_bank()
    writers = list(writers or writers_of(split))
    jobs = [(kind, ckpt, w, chars, list(seeds), neatness) for w in writers]
    with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        written = pool.map(_write_all, jobs)
    rows = []
    for w, items in written:
        cap = bank.style_metrics(w).cap_height
        good = [(c, S, st) for c, S, st in items if S and sum(len(s) for s in S) > 0]
        batch = [([np.asarray(s)[:, :2] for s in S], cap) for _, S, _ in good]
        preds = judge.recognize(batch)
        preds_b = broad.recognize(batch) if broad and batch else [None] * len(good)
        for (c, S, stopped), p, pb in zip(good, preds, preds_b):
            r = {"writer": w, "char": c, "pred": p, "stopped": bool(stopped),
                 "strict": stopped and p == c,
                 "lenient": stopped and lenient_group(p) == lenient_group(c)}
            if broad:
                r["pred_broad"] = pb
                r["lenient_broad"] = stopped and lenient_group(pb) == lenient_group(c)
            rows.append(r)
        for c, S, stopped in items:
            if not S or sum(len(s) for s in S) == 0:
                rows.append({"writer": w, "char": c, "pred": "", "stopped": bool(stopped), "strict": False, "lenient": False,
                             **({"pred_broad": "", "lenient_broad": False} if broad else {})})
    group_of = {}
    for g, (cs_chars, _) in cs.GROUPS.items():
        for c in cs_chars:
            group_of.setdefault(c, g)

    def summary(rs):
        out = {"n": len(rs), "strict": float(np.mean([r["strict"] for r in rs])) if rs else None,
               "lenient": float(np.mean([r["lenient"] for r in rs])) if rs else None,
               "stopped": float(np.mean([r["stopped"] for r in rs])) if rs else None}
        if broad:
            out["lenient_broad"] = float(np.mean([r["lenient_broad"] for r in rs])) if rs else None
        return out
    by_group = {g: summary([r for r in rows if group_of.get(r["char"]) == g]) for g in cs.GROUPS}
    per_char = {}
    for c in chars:
        rs = [r for r in rows if r["char"] == c]
        per_char[c] = {"lenient": float(np.mean([r["lenient"] for r in rs])) if rs else None,
                       "read_as": [r["pred"] for r in rs]}
        if broad:
            per_char[c]["lenient_broad"] = float(np.mean([r["lenient_broad"] for r in rs])) if rs else None
            per_char[c]["read_as_broad"] = [r["pred_broad"] for r in rs]
    return {"overall": summary(rows), "groups": {g: v for g, v in by_group.items() if v["n"]},
            "per_char": per_char, "writers": list(writers), "splits": {w: split_of(w) for w in writers},
            "seeds": list(seeds), "neatness": neatness,
            "judge": {"test_strict": None}}


def main():
    ap = argparse.ArgumentParser()
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--v2", help="a v2 checkpoint to score (src/v2)")
    which.add_argument("--glyphbank", action="store_true", help="score the glyph bank (reference)")
    ap.add_argument("--split", default="test", help="score this split's letter writers (default test)")
    ap.add_argument("--writers", default=None, help="comma-separated writers (overrides --split)")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    t0 = time.time()
    from src import charset as cs
    kind, ckpt = ("glyphbank", None) if args.glyphbank else ("v2", args.v2)
    res = score(kind, ckpt, cs.all_chars(), writers=args.writers.split(",") if args.writers else None,
                seeds=[int(s) for s in args.seeds.split(",")], workers=args.workers, split=args.split)
    from src import weights
    from src.eval.recognizer import CKPT
    res["judge"]["test_strict"] = weights.load(CKPT).get("test_strict")
    name = args.name or ("glyphbank" if args.glyphbank else os.path.basename(args.v2).replace(".pt", ""))
    name += "" if args.name or args.writers else f"-{args.split}"
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    o = res["overall"]
    print(f"{name}: {o['n']} samples, legible {o['lenient']:.1%} (strict {o['strict']:.1%}), "
          f"stopped {o['stopped']:.1%}  [{time.time() - t0:.0f}s]")
    for g, v in res["groups"].items():
        print(f"  {g:7s} n={v['n']:4d}  legible {v['lenient']:.1%}  strict {v['strict']:.1%}  stopped {v['stopped']:.1%}")


if __name__ == "__main__":
    main()
