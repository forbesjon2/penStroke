"""Audit the real samples with a character recognizer and list the extremely bad ones.

Each real sample (UJI, Pendigits) is read by a recognizer that never saw its writer: the writers
are split into FOLDS groups, a recognizer (the judge's design, src/eval/recognizer.Net) is trained
on the other groups' samples and the characters the glyph bank builds from them, and it reads the
held-out group's samples as they are (no augmentation). A recognizer trained on a sample would
grade it well whatever it looks like.

A sample is "extremely bad" when that recognizer gives its label's lookalike group
(recognizer.LOOKALIKES: o/O/0, c/C, ... count as one) less than BAD_P and puts at least BAD_TOP on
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

import numpy as np
import torch

from src.eval import recognizer as rz

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(PROC, "excluded.json")
SCORES = os.path.join(ROOT, "results", "audit", "scores.npz")
FOLD_CKPT = os.path.join(ROOT, "results", "audit", "fold{}.pt")   # kept: they read new sources too
FOLDS = 4
EPOCHS = 6
COPIES = 3
BAD_P = 0.02          # the label's lookalike group gets less than this ...
BAD_TOP = 0.6         # ... and one other group at least this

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


def _real_images(args):
    """Every real sample of one writer as it is: (sample indices, uint8 images)."""
    writer, = args
    bank = rz._BANK
    cap = bank.style_metrics(writer).cap_height
    idx, imgs = [], []
    for (w, _ch), ii in bank.index.items():
        if w != writer:
            continue
        for i in ii:
            p = bank._sample_pts(i)
            sids = bank.stroke_ids[i, : bank.meta[i]["n_points"]]
            S = [p[sids == s] for s in range(int(sids.max()) + 1) if (sids == s).any()]
            idx.append(i)
            imgs.append((rz.rasterise(S, cap) * 255).astype(np.uint8))
    return writer, np.array(idx), np.array(imgs)


def folds_of(source_of: dict[str, str], k: int = FOLDS) -> dict[str, int]:
    """Writers dealt round-robin into k folds, each source spread evenly (sorted, so stable)."""
    out = {}
    for src in sorted(set(source_of.values())):
        for j, w in enumerate(sorted(w for w, s in source_of.items() if s == src)):
            out[w] = j % k
    return out


def score(device: str, workers: int, epochs: int, copies: int):
    from src import charset as cs
    from src.glyphbank.bank import GlyphBank
    classes = cs.all_chars()
    c2i = {c: i for i, c in enumerate(classes)}
    bank = GlyphBank(exclude=False)
    writers = bank.writers
    fold = folds_of({m["writer"]: m["source"] for m in bank.meta})
    t0 = time.time()
    # training images per writer (real + built, jittered) and the raw real samples per writer
    jobs = []
    for w in writers:
        pools = cs.writer_pools(bank, w)
        jobs.append((w, [c for g in pools.values() for c in g if c in c2i], copies))
    train_imgs, real = {}, {}
    with mp.get_context("spawn").Pool(workers, initializer=rz._init_worker) as pool:
        for w, X, y in pool.imap_unordered(rz._writer_images, jobs):
            train_imgs[w] = (X, np.array([c2i[c] for c in y]))
        for w, idx, X in pool.imap_unordered(_real_images, [(w,) for w in writers]):
            real[w] = (idx, X)
    print(f"images in {time.time() - t0:.0f}s: train {sum(len(v[0]) for v in train_imgs.values())}, "
          f"real {sum(len(v[0]) for v in real.values())}", flush=True)
    n = len(bank.meta)
    probs = np.zeros((n, len(classes)), np.float32)
    seen = np.zeros(n, bool)
    for f in range(FOLDS):
        tr = [w for w in writers if fold[w] != f and len(train_imgs[w][0])]
        ho = [w for w in writers if fold[w] == f]
        Xtr = np.concatenate([train_imgs[w][0] for w in tr])
        ytr = np.concatenate([train_imgs[w][1] for w in tr])
        idx = np.concatenate([real[w][0] for w in ho])
        Xho = np.concatenate([real[w][1] for w in ho])
        yho = np.array([c2i[bank.meta[i]["char"]] for i in idx])
        print(f"fold {f}: train {len(Xtr)} images from {len(tr)} writers, score {len(idx)} samples of {len(ho)}", flush=True)
        net = rz.train(classes, {"train": (Xtr, ytr), "val": (Xho, yho)}, epochs=epochs, device=device, seed=100 + f)
        probs[idx] = softmax(net, Xho, device)
        seen[idx] = True
        os.makedirs(os.path.dirname(SCORES), exist_ok=True)
        torch.save({"model": net.state_dict(), "classes": classes, "variant": "judge", "fold": f,
                    "writers": tr}, FOLD_CKPT.format(f))
    assert seen.all(), "every real sample is scored once"
    np.savez_compressed(SCORES, probs=probs, classes=np.array(classes), fold=np.array([fold[m["writer"]] for m in bank.meta]))
    return probs, classes


@torch.no_grad()
def softmax(net, X, device, batch: int = 1024) -> np.ndarray:
    net.eval()
    out = []
    for i in range(0, len(X), batch):
        x = torch.from_numpy(X[i: i + batch]).float().div(255).unsqueeze(1).to(device)
        out.append(torch.softmax(net(x), 1).cpu().numpy())
    return np.concatenate(out)


class FoldEnsemble:
    """The fold recognizers together, averaged: they read samples of writers none of them saw
    (another source), under the same rule as the audit."""

    def __init__(self, device: str = "cpu"):
        self.nets = []
        for f in range(FOLDS):
            ck = torch.load(FOLD_CKPT.format(f), map_location=device, weights_only=False)
            net = rz.Net(len(ck["classes"])).to(device)
            net.load_state_dict(ck["model"])
            self.nets.append(net.eval())
        self.classes = list(ck["classes"])
        self.device = device

    def probs(self, images: np.ndarray) -> np.ndarray:
        return np.mean([softmax(n, images, self.device) for n in self.nets], 0)

    def verdicts(self, images: np.ndarray, labels: list[str], bad_p: float = BAD_P, bad_top: float = BAD_TOP):
        """(p of the label's lookalike group, top reading, bad?) per image."""
        P = self.probs(images)
        G, _groups, g2i = group_probs(P, self.classes)
        own = np.array([G[i, g2i[rz.lenient_group(c)]] for i, c in enumerate(labels)])
        other = G.copy()
        other[np.arange(len(labels)), [g2i[rz.lenient_group(c)] for c in labels]] = -1
        bad = (own < bad_p) & (other.max(1) >= bad_top)
        return own, [self.classes[k] for k in P.argmax(1)], bad


def group_probs(probs: np.ndarray, classes: list[str]):
    """Per sample: the probability of each lookalike group (columns: sorted group names)."""
    groups = sorted({rz.lenient_group(c) for c in classes})
    g2i = {g: i for i, g in enumerate(groups)}
    M = np.zeros((len(classes), len(groups)), np.float32)
    for i, c in enumerate(classes):
        M[i, g2i[rz.lenient_group(c)]] = 1
    return probs @ M, groups, g2i


def judge(meta, probs, classes, bad_p=BAD_P, bad_top=BAD_TOP) -> list[dict]:
    G, _groups, g2i = group_probs(probs, classes)
    out = []
    for i, m in enumerate(meta):
        g = g2i[rz.lenient_group(m["char"])]
        p_own = float(G[i, g])
        other = G[i].copy()
        other[g] = -1
        j = int(other.argmax())
        top_char = classes[int(probs[i].argmax())]
        if p_own < bad_p and other[j] >= bad_top and (m["writer"], m["char"], m.get("rep")) not in KEEP:
            out.append({"index": i, "writer": m["writer"], "char": m["char"], "rep": m.get("rep"),
                        "source": m["source"], "p_label": round(p_own, 4), "read_as": top_char,
                        "p_read": round(float(other[j]), 3)})
    return out


def sheet(bank, bad: list[dict], path: str, cols: int = 16):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = max(1, -(-len(bad) // cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.0, rows * 1.25))
    axes = np.atleast_2d(axes)
    for ax in axes.flat:
        ax.axis("off")
    for ax, b in zip(axes.flat, bad):
        i = b["index"]
        p = bank._sample_pts(i)
        sids = bank.stroke_ids[i, : bank.meta[i]["n_points"]]
        for s in range(int(sids.max()) + 1):
            q = p[sids == s]
            ax.plot(q[:, 0], -q[:, 1], "k-", lw=0.9)
            if len(q) == 1:
                ax.plot(q[:, 0], -q[:, 1], "k.", ms=2)
        cap = bank.style_metrics(b["writer"]).cap_height
        ax.axhline(0, color="#bbb", lw=0.4)
        ax.axhline(cap, color="#ddd", lw=0.4)
        ax.set_aspect("equal")
        ax.set_title(f"{b['char']}→{b['read_as']} {b['p_label']:.3f}\n{b['writer'][-7:]}", fontsize=5.5)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--copies", type=int, default=COPIES)
    ap.add_argument("--rescore", action="store_true", help="reuse results/audit/scores.npz")
    ap.add_argument("--bad-p", type=float, default=BAD_P)
    ap.add_argument("--bad-top", type=float, default=BAD_TOP)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    from src.glyphbank.bank import GlyphBank
    bank = GlyphBank(exclude=False)
    if args.rescore:
        z = np.load(SCORES)
        probs, classes = z["probs"], list(z["classes"])
    else:
        probs, classes = score(args.device, args.workers, args.epochs, args.copies)
    G, _groups, g2i = group_probs(probs, classes)
    own = np.array([G[i, g2i[rz.lenient_group(m["char"])]] for i, m in enumerate(bank.meta)])
    top1 = np.array([classes[k] for k in probs.argmax(1)])
    strict = float(np.mean([t == m["char"] for t, m in zip(top1, bank.meta)]))
    print(f"out-of-fold reading of the real samples: top guess right {strict:.1%}, label group p >= 0.5 {float(np.mean(own >= 0.5)):.1%}; "
          f"p(label group) quartiles {np.percentile(own, [1, 5, 25, 50]).round(3).tolist()} (1st, 5th, 25th, 50th pct)")
    bad = judge(bank.meta, probs, classes, args.bad_p, args.bad_top)
    by_src = {}
    for b in bad:
        by_src[b["source"]] = by_src.get(b["source"], 0) + 1
    print(f"extremely bad: {len(bad)} of {len(bank.meta)} ({len(bad) / len(bank.meta):.2%}) {by_src}")
    with open(OUT, "w") as f:
        json.dump({"rule": f"out-of-fold recognizer ({FOLDS} writer folds, judge design): p(label lookalike group) < "
                           f"{args.bad_p} and another group >= {args.bad_top}",
                   "kept_on_review": [{"writer": w, "char": c, "rep": r, "why": y} for (w, c, r), y in KEEP.items()],
                   "n_samples": len(bank.meta), "excluded": bad}, f, ensure_ascii=False, indent=0)
    os.makedirs(os.path.join(ROOT, "results", "audit"), exist_ok=True)
    png = os.path.join(ROOT, "results", "audit", "excluded.png")
    sheet(bank, sorted(bad, key=lambda b: (b["source"], b["char"])), png)
    print(f"wrote {OUT} and {png}")


if __name__ == "__main__":
    main()
