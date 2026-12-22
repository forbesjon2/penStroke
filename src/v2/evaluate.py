"""Compare a 2.x model with the glyph bank on writers neither has trained on.

    python -m src.v2.evaluate --ckpt results/checkpoints/hws-v2.3-large-final.pt      # test split
    python -m src.v2.evaluate --ckpt ... --split val                                  # for tuning

1. Single characters (src/eval/legibility.py): each writer writes every character the judge
   knows, and the judge (src/eval/recognizer.py, trained on train-split writers only) reads it;
   so does the broad reader (src/v2/reader.py: "broad"), which knows more than the glyph bank's
   one design of each symbol.
   The v2 model writes its own characters directly; what layout composes (superscripts,
   subscripts, vulgar fractions, roots, accented letters, look-alikes such as Χ = X) goes
   through layout, as it would in use. Characters not in the 2.x set (charset.REMOVED) aren't
   scored for it.
2. Words (src/eval/spacing.py): the spacing words, placed by v2 layout with the model's
   characters, with the glyph bank's characters, and by the glyph bank's own compositor.
3. Math through layout: every character the judge can read inside fractions, roots, scripts
   and overlines; and how the spanning strokes sit (each bar measured against what it covers).
4. A sheet of samples: results/v2/<name>-sheet.png.

The glyph bank's characters are the writer's own samples (and what it builds from them); the
v2 model has only 16 of those samples to go on, so on the core characters the bank is the
ceiling. Writes results/v2/<name>-<split>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "v2")

MATH = [r"\frac{3}{4}", r"\sqrt{x+1}", r"\frac{\sqrt{3}}{2}", r"x^{2} + y^{2} = r^{2}", r"\overline{AB}",
        r"\sqrt[3]{27} = 3", r"a_{n+1} = 2a_n", r"\frac{x - 1}{x + 2}", "√2 ≈ 1.41", "½ + ¼ = ¾",
        r"\sqrt{b^2 - 4ac}", r"\frac{\pi}{6}", r"A̅B̅ ⊥ \overline{CD}", r"y = \frac{1}{\sqrt{x}}"]
SHEET = ["quiz jump five", "Ada 37 x4", r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}", r"\sqrt{x+1} + \overline{AB}",
         "α + β = γ, ∑ ≤ ∞"]


# ---- the legibility harness's v2 writer (run in its worker processes) ---------------------------
def write_singles(ckpt: str, writer: str, chars: list[str], seeds, neatness: float) -> list[tuple]:
    """[(char, strokes, stopped)] for src/eval/legibility.py: one per character and seed.
    stopped is False when the length cap ended the character."""
    from src.v2 import charset as cs2
    from src.v2.layout import compose, get_source
    src = get_source("model", ckpt)
    chars = [c for c in chars if not cs2.removed(c)]           # not in the 2.x set: not scored
    direct = [c for c in chars if src.w.can_write(c) and not cs2.composed_by_layout(c) and c != "√"]
    via_layout = [c for c in chars if c not in direct and (cs2.composed_by_layout(c) or c == "√")]
    out = []
    for sd in seeds:
        res = src.w.write_chars(direct, writer, sd, neatness, tag="singles")
        out += [(c, S, not info["capped"]) for c, (S, info) in zip(direct, res)]
        for c in via_layout:
            text = c
            try:
                items, _ = compose(text, writer, sd, neatness, source=src)
            except (ValueError, KeyError):
                continue
            S = [s for it in items for s in it.strokes]
            out.append((c, S, not any(i["capped"] for i in src.last_info)))
    return out


# ---- math through layout ------------------------------------------------------------------------
def _math_one(args):
    source, ckpt, writer, exprs, seeds, neatness = args
    import torch
    torch.set_num_threads(1)
    from src.v2.layout import compose
    out = []
    for e in exprs:
        for sd in seeds:
            items, m = compose(e, writer, sd, neatness, source=source, checkpoint=ckpt)
            out.append((e, sd, [(it.label, [np.asarray(s) for s in it.strokes], it.scale, it.base, it.span)
                                 for it in items], m["cap_height"]))
    return writer, out


def bar_checks(items, cap: float) -> list[dict]:
    """How each spanning stroke sits on what layout drew it to cover (Item.span): from x0 to x1
    or past both ends, and above it (root, overline) or between numerator and denominator
    (fraction). Measured on the drawn points, wobble included. items: [(label, strokes, span)]."""
    out = []
    for lab, S, span in items:
        if not lab.startswith("bar:") or span is None:
            continue
        b = np.concatenate([np.asarray(s, float) for s in S])
        x0, y0, x1, _y1 = span
        rec = {"kind": lab[4:], "covers": bool(b[:, 0].min() <= x0 + 0.01 * cap and b[:, 0].max() >= x1 - 0.01 * cap),
               "overhang": float((b[:, 0].max() - x1) / cap)}
        if lab in ("bar:root", "bar:over"):
            rec["clear"] = bool(b[:, 1].max() < y0)
        elif lab == "bar:frac":
            pts = [p for lab2, S2, _ in items if not lab2.startswith("bar:") for s in S2 for p in s
                   if x0 <= p[0] <= x1]
            by = b[:, 1].mean()
            rec["clear"] = bool(any(p[1] < by for p in pts) and any(p[1] > by for p in pts))
        out.append(rec)
    return out


def math_score(source: str, ckpt: str | None, writers, seeds=(0,), neatness=0.9, workers=4) -> dict:
    import multiprocessing as mp

    from src.eval.recognizer import Recognizer, lenient_group
    judge = Recognizer()
    known = set(judge.classes)
    jobs = [(source, ckpt, w, MATH, list(seeds), neatness) for w in writers]
    with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        written = pool.map(_math_one, jobs)
    reads, checks = [], []
    for w, rows in written:
        for e, _, items, cap in rows:
            # a character drawn smaller or off the line (script, fraction) is read in its own frame
            chars = [(lab, S, sc, base) for lab, S, sc, base, _ in items if lab in known and lab != "√"]
            preds = judge.recognize([([(s - np.array([0.0, base])) / sc for s in S], cap) for _, S, sc, base in chars]) if chars else []
            for (lab, *_), p in zip(chars, preds):
                reads.append({"writer": w, "expr": e, "char": lab, "pred": p,
                              "ok": lenient_group(p) == lenient_group(lab)})
            checks += [{"writer": w, "expr": e, **c} for c in bar_checks([(lab, S, sp) for lab, S, _, _, sp in items], cap)]
    def share(kind, key):
        v = [c[key] for c in checks if c["kind"] == kind]
        return float(np.mean(v)) if v else None
    return {"chars": len(reads), "chars_read": float(np.mean([r["ok"] for r in reads])) if reads else None,
            "bars": {k: {"n": sum(c["kind"] == k for c in checks), "covers": share(k, "covers"),
                         "clear": share(k, "clear")} for k in ("root", "frac", "over")},
            "reads": reads, "checks": checks}


# ---- sheet --------------------------------------------------------------------------------------
def sheet(ckpt: str, writers: list[str], path: str, seed: int = 0, neatness: float = 0.9) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.glyphbank.bank import get_bank
    from src.v2.layout import compose
    rows = []
    for w in writers:
        for t in SHEET:
            for src in ("glyphbank", "model"):
                try:
                    items, _ = compose(t, w, seed, neatness, source=src, checkpoint=ckpt)
                    items = [(it.label, it.strokes) for it in items]
                except (ValueError, KeyError) as e:
                    items = []
                    print("sheet:", w, t, src, e)
                rows.append((f"{w}  {'glyph bank' if src == 'glyphbank' else 'v2 model'} + v2 layout", items))
            if "\\" not in t:
                try:
                    bw = get_bank().write(t, style=w, seed=seed, neatness=neatness)
                    rows.append((f"{w}  glyph bank (its own compositor)", [("", [np.asarray(s)[:, :2] for s in bw["strokes"]])]))
                except ValueError:
                    pass
    fig, axes = plt.subplots(len(rows), 1, figsize=(12, 1.25 * len(rows)))
    for ax, (title, items) in zip(axes, rows):
        for lab, S in items:
            for s in S:
                s = np.asarray(s)
                ax.plot(s[:, 0], s[:, 1], "-", color="#b5332e" if lab.startswith("bar:") else "#1a1a2e",
                        lw=1.4, solid_capstyle="round")
        ax.axhline(0, color="#ccc", lw=0.5, ls="--")
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor="white")
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--neatness", type=float, default=0.9)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-bank", action="store_true", help="reuse the glyph bank's scores from an earlier run")
    args = ap.parse_args()
    from src import charset as cs
    from src.eval import legibility, spacing
    t0 = time.time()
    writers = legibility.writers_of(args.split)
    seeds = [int(s) for s in args.seeds.split(",")]
    name = re.sub(r"(-final)?\.(pt|safetensors)$", "", os.path.basename(args.ckpt))
    os.makedirs(OUT, exist_ok=True)
    out_path = os.path.join(OUT, f"{name}-{args.split}.json")
    bank_path = os.path.join(OUT, f"glyphbank-{args.split}.json")
    res = {"checkpoint": args.ckpt, "split": args.split, "writers": writers, "seeds": seeds,
           "neatness": args.neatness}
    chars = cs.all_chars()

    def leg(kind, ckpt):
        r = legibility.score(kind, ckpt, chars, writers=writers, seeds=seeds, neatness=args.neatness,
                             workers=args.workers, split=args.split)
        return {"overall": r["overall"], "groups": r["groups"], "per_char": r["per_char"]}

    def spc(kind, ckpt):
        r = spacing.score(kind, ckpt, writers=writers, seeds=seeds, neatness=args.neatness,
                          workers=args.workers, split=args.split)
        return r["summary"]

    res["v2"] = {"chars": leg("v2", args.ckpt), "words": spc("v2", args.ckpt),
                 "math": math_score("model", args.ckpt, writers, seeds, args.neatness, args.workers)}
    print(f"v2 done [{time.time() - t0:.0f}s]", flush=True)
    if args.skip_bank and os.path.exists(bank_path):
        with open(bank_path) as f:
            res["glyphbank"] = json.load(f)
    else:
        res["glyphbank"] = {"chars": leg("glyphbank", None), "words": spc("glyphbank", None),
                            "words_layout_v2": spc("v2-glyphbank", None),
                            "math_layout_v2": math_score("glyphbank", None, writers, seeds, args.neatness, args.workers)}
        with open(bank_path, "w") as f:
            json.dump(res["glyphbank"], f, ensure_ascii=False, indent=1)
    print(f"glyph bank done [{time.time() - t0:.0f}s]", flush=True)
    with open(out_path, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    res["sheet"] = sheet(args.ckpt, writers[:2], os.path.join(OUT, f"{name}-{args.split}-sheet.png"))
    print(summary(res))
    print(f"wrote {out_path} [{time.time() - t0:.0f}s]")


def summary(res: dict) -> str:
    def pct(v):
        return f"{v:.1%}" if isinstance(v, float) else "-"
    lines = [f"split {res['split']}: {len(res['writers'])} writers, seeds {res['seeds']}, neatness {res['neatness']}",
             (f"{'':28s} {'chars legible':>13s} {'broad':>6s} {'core':>6s} {'math':>6s} {'supsub':>6s} {'greek':>6s} {'latin':>6s} "
             f"{'stopped':>7s} | {'words: letters read':>19s} {'readable':>8s} {'overlap':>7s}")]
    for key, label in (("v2", "v2 model"), ("glyphbank", "glyph bank")):
        if key not in res:
            continue
        c, w = res[key]["chars"], res[key]["words"]
        g = c["groups"]
        lines.append(f"{label:28s} {pct(c['overall']['lenient']):>13s} {pct(c['overall'].get('lenient_broad')):>6s} "
                     + " ".join(f"{pct(g.get(k, {}).get('lenient')):>6s}" for k in ("core", "math", "supsub", "greek", "latin"))
                     + f" {pct(c['overall']['stopped']):>7s} | {pct(w['letters_read']):>19s} {pct(w['readable']):>8s} "
                       f"{pct(w['overlapping']):>7s}")
    if "words_layout_v2" in res.get("glyphbank", {}):
        w = res["glyphbank"]["words_layout_v2"]
        lines.append(f"{'glyph bank + v2 layout':28s} {'':>13s} {'':>48s} | {pct(w['letters_read']):>19s} "
                     f"{pct(w['readable']):>8s} {pct(w['overlapping']):>7s}")
    for key, mk in (("v2", "math"), ("glyphbank", "math_layout_v2")):
        m = res.get(key, {}).get(mk)
        if m:
            b = m["bars"]
            lines.append(f"math via v2 layout, {key:10s}: chars read {pct(m['chars_read'])} ({m['chars']}); bars covering "
                         f"what they span / clear of it: root {pct(b['root']['covers'])} / {pct(b['root']['clear'])}, "
                         f"fraction {pct(b['frac']['covers'])} / {pct(b['frac']['clear'])}, overline "
                         f"{pct(b['over']['covers'])} / {pct(b['over']['clear'])}")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
