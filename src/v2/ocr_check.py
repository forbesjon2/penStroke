"""Can the OCRs read Greek and calculus symbols, or only the glyph bank's version of them?

Both recognizers (the judge, results/checkpoints/recognizer.pt, and the audit's fold recognizers,
results/audit/fold*.pt) learned every symbol from the glyph bank: real UJI/Pendigits samples for
letters and digits, and for everything else the bank's built characters, which are one Hershey
design each, drawn with the writer's strokes. No real handwritten ∫, ∂, φ or ψ was in their
training data. This reads four kinds of samples of the same characters with both:

* omniglot: real handwriting, unfiltered (src/v2/extra.omniglot, before the audit drops any):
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

import numpy as np

from src.eval import recognizer as rz
from src.glyphbank.bank import GlyphBank
from src.v2 import data as D
from src.v2 import extra as X
from src.v2 import reader as R

ROOT = D.ROOT
OUT = os.path.join(ROOT, "results", "v2", "ocr-check.json")
SHEET = os.path.join(ROOT, "results", "v2", "ocr-check.png")
CAP = 700.0
TARGETS = "∫∬∮∂∉ΠΨψφϕδγμηλπθΣ"
VARIANTS = 40


# ---- hand-written pen paths ----------------------------------------------------------------------
# Per character: (width / height, strokes); a stroke is ("c", points) for a smooth curve through
# the points or ("p", points) for straight segments. Points in a unit box: x right, y down, (0, 0)
# the top left of the character's usual extent, (1, 1) its bottom right (src/v2/reader.pen_path).
_INT = [(0.95, 0.06), (0.8, 0.0), (0.62, 0.04), (0.55, 0.2), (0.5, 0.5), (0.45, 0.8), (0.38, 0.96), (0.2, 1.0), (0.05, 0.94)]
HAND = {
    "∫": (0.42, [("c", _INT)]),
    "∬": (0.75, [("c", [(x * 0.55, y) for x, y in _INT]), ("c", [(0.45 + x * 0.55, y) for x, y in _INT])]),
    "∮": (0.6, [("c", [(0.2 + x * 0.6, y) for x, y in _INT]), ("c", R.ellipse(0.5, 0.5, 0.42, 0.14))]),
    "∂": (0.7, [("c", [(0.15, 0.2), (0.35, 0.03), (0.6, 0.0), (0.8, 0.12), (0.88, 0.4), (0.8, 0.72), (0.6, 0.95),
                       (0.35, 1.0), (0.15, 0.88), (0.12, 0.68), (0.3, 0.52), (0.6, 0.5), (0.85, 0.6)])]),
    "∉": (0.75, [("c", [(0.9, 0.12), (0.6, 0.08), (0.3, 0.18), (0.15, 0.5), (0.3, 0.82), (0.6, 0.92), (0.9, 0.88)]),
                 ("p", [(0.15, 0.5), (0.8, 0.5)]), ("p", [(0.75, -0.05), (0.3, 1.05)])]),
    "Π": (0.85, [("p", [(0.0, 0.05), (1.0, 0.03)]), ("p", [(0.22, 0.05), (0.2, 1.0)]), ("p", [(0.78, 0.04), (0.8, 1.0)])]),
    "Ψ": (0.85, [("c", [(0.0, 0.1), (0.08, 0.45), (0.3, 0.62), (0.5, 0.65), (0.7, 0.62), (0.92, 0.45), (1.0, 0.1)]),
                 ("p", [(0.5, 0.0), (0.5, 1.0)])]),
    "ψ": (0.8, [("c", [(0.0, 0.3), (0.08, 0.3), (0.12, 0.5), (0.2, 0.68), (0.5, 0.76), (0.8, 0.68), (0.92, 0.45), (0.95, 0.3)]),
                ("p", [(0.5, 0.0), (0.5, 1.0)])]),
    "φ": (0.8, [("c", R.ellipse(0.5, 0.5, 0.45, 0.22)), ("p", [(0.5, 0.0), (0.5, 1.0)])]),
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
    "θ": (0.6, [("c", R.ellipse(0.5, 0.5, 0.48, 0.5, n=11)), ("p", [(0.05, 0.5), (0.95, 0.5)])]),
    "Σ": (0.8, [("p", [(0.95, 0.05), (0.0, 0.0), (0.55, 0.5), (0.0, 1.0), (1.0, 0.95)])]),
}
# ---- reading -----------------------------------------------------------------------------------
def read(P: np.ndarray, classes: list[str], labels: list[str]) -> dict:
    from src.pipeline.audit import group_probs
    G, _groups, g2i = group_probs(P, classes)
    per = collections.defaultdict(lambda: {"n": 0, "read": 0, "p": 0.0, "as": collections.Counter()})
    for i, c in enumerate(labels):
        g = g2i[rz.lenient_group(c)]
        top = classes[int(P[i].argmax())]
        r = per[c]
        r["n"] += 1
        r["read"] += int(rz.lenient_group(top) == rz.lenient_group(c))
        r["p"] += float(G[i, g])
        if rz.lenient_group(top) != rz.lenient_group(c):
            r["as"][top] += 1
    return {c: {"n": r["n"], "read": round(r["read"] / r["n"], 3), "p": round(r["p"] / r["n"], 3),
                "read_as": "".join(k for k, _ in r["as"].most_common(4))} for c, r in per.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "results", "checkpoints", "hws-v2.1-small-final.pt"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "processed", "v2_chars-2.1.json"))
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    import torch

    from src.pipeline.audit import FoldEnsemble
    from src.v2.sample import V2Writer
    rng = np.random.default_rng(0)
    bank = GlyphBank()
    step = X.uji_step(bank)
    ens = FoldEnsemble(args.device)
    judge = rz.Recognizer(device=args.device)
    jnet = judge.net
    from src import weights
    broad = R.Reader(device=args.device) if weights.exists(R.CKPT) else None
    with open(args.data) as f:
        test_writers = sorted(w for w, s in json.load(f)["split"].items() if s == "test")
    sets: dict[str, list[tuple[str, list[np.ndarray]]]] = {}
    # real: Omniglot, unfiltered
    omg, _ = X.omniglot(bank, step)
    sets["omniglot-greek"] = [(s["char"], s["strokes"]) for s in omg if s["writer"].startswith("omg_greek")]
    sets["omniglot-latin"] = [(s["char"], s["strokes"]) for s in omg if s["writer"].startswith("omg_latin")]
    # hand-written pen paths
    ext = R.extents(bank, TARGETS)
    sets["hand"] = [(c, R.pen_path(HAND[c], ext[c], step, rng)) for c in TARGETS for _ in range(VARIANTS)]
    # the glyph bank's built characters and the model's, for the test writers
    sets["bank"], sets["model"] = [], []
    writer = V2Writer(args.checkpoint, device=args.device)
    for w in test_writers:
        for rep in range(4):
            for c in TARGETS:
                try:
                    sets["bank"].append((c, D.bank_glyph(bank, w, c, rep, rep, 0.7)))
                except KeyError:
                    pass
            chars = [c for c in TARGETS if writer.can_write(c)]
            try:
                res = writer.write_chars(chars, w, seed=rep, neatness=0.7)
            except (KeyError, ValueError):
                continue
            sets["model"] += [(c, S) for c, (S, _) in zip(chars, res) if S]
    out = {"checkpoint": os.path.basename(args.checkpoint), "test_writers": test_writers, "sets": {}}
    for name, items in sets.items():
        labels = [c for c, _ in items]
        imgs = np.stack([(rz.rasterise(S, CAP) * 255).astype(np.uint8) for _, S in items])
        from src.pipeline.audit import softmax
        Pf = ens.probs(imgs)
        Pj = softmax(jnet, imgs, args.device)
        out["sets"][name] = {"samples": len(items), "fold": read(Pf, ens.classes, labels), "judge": read(Pj, judge.classes, labels)}
        if broad:
            out["sets"][name]["broad"] = read(broad.probs(imgs), broad.classes, labels)
        for who in ("fold", "judge", "broad")[: 3 if broad else 2]:
            r = out["sets"][name][who]
            tot = sum(v["n"] * v["read"] for v in r.values()) / max(1, sum(v["n"] for v in r.values()))
            out["sets"][name][f"{who}_overall"] = round(tot, 3)
        print(f"{name}: {len(items)} samples; read (look-alike group) fold {out['sets'][name]['fold_overall']:.1%}, "
              f"judge {out['sets'][name]['judge_overall']:.1%}"
              + (f", broad reader {out['sets'][name]['broad_overall']:.1%}" if broad else ""), flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    draw(sets, out, SHEET)
    del torch
    print(f"-> {OUT}, {SHEET}")


def draw(sets, out, path, per: int = 4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [c for c in TARGETS]
    names = ["omniglot-greek", "hand", "bank", "model"]
    fig, axes = plt.subplots(len(rows), per * len(names), figsize=(per * len(names) * 0.8, len(rows) * 0.9))
    for r, c in enumerate(rows):
        for k, name in enumerate(names):
            items = [S for ch, S in sets[name] if ch == c][:per]
            for j in range(per):
                ax = axes[r, k * per + j]
                ax.axis("off")
                if j < len(items):
                    for s in items[j]:
                        ax.plot(s[:, 0], -s[:, 1], "k-", lw=1)
                    ax.set_aspect("equal")
                if j == 0 and k == 0:
                    ax.set_title(c, loc="left", fontsize=9)
                if r == 0 and j == 0:
                    ax.text(0, 1.6, name, transform=ax.transAxes, fontsize=8)
    for r, c in enumerate(rows):
        bits = []
        for name in names:
            v = out["sets"][name]["judge"].get(c)
            b = out["sets"][name].get("broad", {}).get(c)
            bits.append((f"{name} {v['read']:.0%}" + (f"/{b['read']:.0%}" if b else "")) if v else f"{name} -")
        who = "judge/broad" if "broad" in out["sets"]["hand"] else "judge"
        axes[r, -1].text(1.05, 0.5, f"{who}: " + ", ".join(bits), transform=axes[r, -1].transAxes, fontsize=7, va="center")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
