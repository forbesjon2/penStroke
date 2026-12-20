r"""More open data for line 2.x: single characters from sources beyond the glyph bank's (all Tier A).

* PluColl letters (CC BY 4.0, https://zenodo.org/records/7894283). Letters cut from the real words
  of data/processed/words_plucoll.npz (src/pipeline/parse_plucoll.py), only where the letter is
  whole pen-down strokes, not a piece cut out of a joined (cursive) stroke: printed letters as
  they come in words, at their real size and height on the word's baseline. The tablet sampled
  at 100 Hz, several times denser than the UJI tablet, so each writer's points are thinned to the
  UJI writers' spacing. Every whole letter is kept, many per writer: training picks a writer
  first and then one of their samples (src/v2/data.CharData.sample_group), so a writer with many
  samples gets more variety, not more weight. The writers keep their PluColl split (train, val);
  the test-split writers are left out.
* Omniglot (MIT, https://github.com/brendenlake/omniglot). 20 people each drew the 24 Greek and
  the 26 Latin lower-case letters with a mouse, copying a printed model. The drawer number is
  the same person across an alphabet (it explains 30-84% of the variance in size, time and point
  count against ~6% by chance), so each drawer is a writer. There is no baseline: each drawing
  is placed on its character's median extent in the data (Latin: the UJI writers; Greek: the
  glyph bank's built Greek). Mouse paths are stair-stepped: resampled to the UJI spacing and
  lightly smoothed. All are train writers.

Every sample is read by the audit's fold recognizers (src/pipeline/audit.FoldEnsemble; none saw
these writers) and dropped under the audit's rule for "extremely bad".

    python -m src.v2.extra      # -> data/processed/v2_extra.npz, v2_extra.json
"""
from __future__ import annotations

import collections
import glob
import hashlib
import json
import os
import time

import numpy as np

from src.eval import recognizer as rz
from src.glyphbank.bank import GlyphBank, stable_hash
from src.v2 import data as D

ROOT = D.ROOT
PROC = D.PROC
OUT_NPZ = os.path.join(PROC, "v2_extra.npz")
OUT_JSON = os.path.join(PROC, "v2_extra.json")
OMNIGLOT = os.path.join(ROOT, "data", "raw", "omniglot", "x", "strokes_background")

SOURCES = {
    "plucoll-1994": {"url": "https://zenodo.org/records/7894283", "license": "CC BY 4.0", "tier": "A",
                     "kind": "online", "citation": "L. Schomaker, PluColl - The UNIPEN/NICI/HP data collection "
                     "of Summer/Autumn 1994, Zenodo, doi:10.5281/zenodo.7894283"},
    "omniglot": {"url": "https://github.com/brendenlake/omniglot", "license": "MIT", "tier": "A",
                 "kind": "online (mouse)", "citation": "B. M. Lake, R. Salakhutdinov, J. B. Tenenbaum, "
                 "Human-level concept learning through probabilistic program induction, Science 350, 2015"},
}
PER_WC: int | None = None     # most samples of one letter per writer (None: all)
GREEK = "αβγδεζηθικλμνξοπρστυφχψω"          # Omniglot's Greek character01..24
LATIN = "abcdefghijklmnopqrstuvwxyz"         # Omniglot's Latin character01..26
CAP = 700.0


# ---- shared ---------------------------------------------------------------------------------------
def uji_step(bank: GlyphBank) -> float:
    """Median distance between pen-down points of the UJI writers (font units)."""
    return float(np.median([bank.writer_step(w) for w in bank.writers if "UJI" in w or "UPV" in w]))


def thin(S: list[np.ndarray], k: int) -> list[np.ndarray]:
    """Every k-th point of each stroke, its last point always kept."""
    if k <= 1:
        return S
    out = []
    for s in S:
        keep = np.zeros(len(s), bool)
        keep[::k] = True
        keep[-1] = True
        out.append(s[keep])
    return out


def resample(s: np.ndarray, step: float) -> np.ndarray:
    """Evenly spaced points along a stroke (at least its two ends)."""
    if len(s) < 2:
        return s
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(s, axis=0).T))]
    if d[-1] < 1e-6:
        return s[:1]
    n = max(2, round(d[-1] / step) + 1)
    u = np.linspace(0, d[-1], n)
    return np.c_[np.interp(u, d, s[:, 0]), np.interp(u, d, s[:, 1])]


def smooth(s: np.ndarray, passes: int = 2) -> np.ndarray:
    """[1 2 1] / 4 on the inner points, ends fixed: takes the stair steps off a mouse path."""
    s = s.copy()
    for _ in range(passes):
        if len(s) > 2:
            s[1:-1] = 0.25 * s[:-2] + 0.5 * s[1:-1] + 0.25 * s[2:]
    return s


def extents(bank: GlyphBank, chars: str, own: bool) -> dict[str, tuple[float, float]]:
    """Median (top, bottom) of each character in cap-700 units: from the writers' own samples
    (own=True) or from the glyph bank's built characters (own=False, v2_chars.npz)."""
    tops = collections.defaultdict(list)
    if own:
        for (w, c), ii in bank.index.items():
            if c in chars:
                cap = bank.style_metrics(w).cap_height
                for i in ii:
                    p = bank._sample_pts(i)
                    tops[c].append((p[:, 1].min() * CAP / cap, p[:, 1].max() * CAP / cap))
    else:
        with np.load(D.OUT_NPZ) as z:                # read each array once (NpzFile reloads on access)
            d = {k: z[k] for k in ("own", "char", "writer", "pts", "n")}
        with open(D.OUT_JSON) as f:
            meta = json.load(f)
        for k in np.flatnonzero(~d["own"]):
            c = meta["chars"][d["char"][k]]
            if c in chars:
                w = meta["writers"][d["writer"][k]]
                p = d["pts"][k, : d["n"][k]]
                cap = bank.style_metrics(w).cap_height
                tops[c].append((p[:, 1].min() * CAP / cap, p[:, 1].max() * CAP / cap))
    return {c: tuple(np.median(np.array(v), axis=0)) for c, v in tops.items()}


# ---- PluColl letters ------------------------------------------------------------------------------
def plucoll_letters(step: float, seed: int = 0):
    with np.load(os.path.join(PROC, "words_plucoll.npz")) as d:
        P, C, S, W = d["pts"], d["char_of_point"], d["stroke_ids"], d["whole"]
    with open(os.path.join(PROC, "words_plucoll.json")) as f:
        words = json.load(f)["words"]
    why = collections.Counter()
    found = collections.defaultdict(list)            # (writer, char) -> [strokes]
    gaps = collections.defaultdict(list)             # writer -> point spacing
    for i, m in enumerate(words):
        if m["split"] == "test":
            continue
        n = m["n_points"]
        for j, ch in enumerate(m["text"]):
            mask = C[i, :n] == j
            if not mask.any():
                continue
            if not W[i, :n][mask].all():
                why["cut from a joined stroke"] += 1
                continue
            p, s = P[i, :n][mask].astype(np.float64), S[i, :n][mask]
            strokes = [p[s == k] for k in dict.fromkeys(s.tolist())]
            found[(m["writer"], ch)].append(strokes)
            for q in strokes:
                if len(q) > 1:
                    gaps[m["writer"]] += np.hypot(*np.diff(q, axis=0).T).tolist()
    factor = {w: max(1, round(float(step / max(np.median([g for g in v if g > 0]), 1e-6)))) for w, v in gaps.items()}
    split = {m["writer"]: m["split"] for m in words}
    out = []
    for (w, ch), items in sorted(found.items()):
        rng = np.random.default_rng([seed, stable_hash(w, ch, "plc-letters")])
        if PER_WC and len(items) > PER_WC:
            why[f"over {PER_WC} per writer and letter"] += len(items) - PER_WC
            items = [items[k] for k in sorted(rng.choice(len(items), PER_WC, replace=False))]
        for strokes in items:
            strokes = thin(strokes, factor[w])
            pts = np.concatenate(strokes)
            h, wd = np.ptp(pts[:, 1]), np.ptp(pts[:, 0])
            if h < 0.05 * CAP and ch not in "-.":
                why["too small"] += 1
                continue
            if wd > 2.0 * CAP or h > 2.2 * CAP:
                why["too big"] += 1
                continue
            if len(pts) > D.MAX_POINTS:
                why["too long"] += 1
                continue
            out.append({"strokes": strokes, "char": ch, "writer": w, "split": split[w], "source": "plucoll-1994"})
    return out, dict(why), {w: factor[w] for w in sorted(factor)}


# ---- Omniglot -------------------------------------------------------------------------------------
def read_omniglot(path: str) -> list[np.ndarray]:
    """[x, y] strokes, y down (the files are y up). Times are dropped (the model has none)."""
    S, cur = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line == "START":
                continue
            if line == "BREAK":
                if cur:
                    S.append(np.array(cur))
                cur = []
                continue
            x, y, _t = map(float, line.split(","))
            cur.append((x, -y))
    if cur:
        S.append(np.array(cur))
    return S


def omniglot(bank: GlyphBank, step: float):
    why = collections.Counter()
    out = []
    for alpha, letters, own in (("Latin", LATIN, True), ("Greek", GREEK, False)):
        ext = extents(bank, letters, own)
        folders = sorted(os.listdir(os.path.join(OMNIGLOT, alpha)))
        assert len(folders) == len(letters), (alpha, len(folders))
        for folder, ch in zip(folders, letters):
            if ch not in ext:
                why["no extent"] += 1
                continue
            top, bottom = ext[ch]
            for f in sorted(glob.glob(os.path.join(OMNIGLOT, alpha, folder, "*.txt"))):
                drawer = int(os.path.basename(f)[:-4].split("_")[1])
                S = [s for s in read_omniglot(f) if len(s)]
                if not S:
                    why["empty"] += 1
                    continue
                pts = np.concatenate(S)
                h = np.ptp(pts[:, 1])
                if h < 1e-6:
                    why["flat"] += 1
                    continue
                k = (bottom - top) / h
                y0, x0 = pts[:, 1].min(), pts[:, 0].min()
                S = [smooth(resample(np.c_[(s[:, 0] - x0) * k, (s[:, 1] - y0) * k + top], step)) for s in S]
                if sum(len(s) for s in S) > D.MAX_POINTS:
                    why["too long"] += 1
                    continue
                out.append({"strokes": S, "char": ch, "writer": f"omg_{alpha.lower()}_{drawer:02d}",
                            "split": "train", "source": "omniglot"})
    return out, dict(why)


# ---- build ----------------------------------------------------------------------------------------
def build(out_npz: str = OUT_NPZ, out_json: str = OUT_JSON, device: str = "cpu") -> dict:
    from src.pipeline.audit import FoldEnsemble
    t0 = time.time()
    bank = GlyphBank()
    step = uji_step(bank)
    plc, plc_why, plc_factor = plucoll_letters(step)
    omg, omg_why = omniglot(bank, step)
    samples = plc + omg
    print(f"{len(plc)} PluColl letters, {len(omg)} Omniglot letters (UJI point spacing {step:.1f}) "
          f"[{time.time() - t0:.0f}s]", flush=True)
    # read by recognizers that never saw these writers
    ens = FoldEnsemble(device)
    imgs = np.stack([(rz.rasterise(s["strokes"], CAP) * 255).astype(np.uint8) for s in samples])
    p_own, read_as, bad = ens.verdicts(imgs, [s["char"] for s in samples])
    reading = {}
    for src in SOURCES:
        m = np.array([s["source"] == src for s in samples])
        if m.any():
            reading[src] = {"samples": int(m.sum()),
                            "strict": round(float(np.mean([read_as[k] == samples[k]["char"] for k in np.flatnonzero(m)])), 4),
                            "label_group_p_over_half": round(float(np.mean(p_own[m] >= 0.5)), 4),
                            "extremely_bad": int(bad[m].sum())}
    dropped_bad = [{"writer": s["writer"], "char": s["char"], "source": s["source"], "p_label": round(float(p_own[k]), 4),
                    "read_as": read_as[k]} for k, s in enumerate(samples) if bad[k]]
    samples = [s for k, s in enumerate(samples) if not bad[k]]
    N = len(samples)
    P = np.zeros((N, D.MAX_POINTS, 2), np.float32)
    SI = np.full((N, D.MAX_POINTS), -1, np.int16)
    n = np.zeros(N, np.int32)
    for k, s in enumerate(samples):
        p = np.concatenate(s["strokes"])
        p[:, 0] -= p[:, 0].min()
        n[k] = len(p)
        P[k, : n[k]] = p
        SI[k, : n[k]] = np.repeat(np.arange(len(s["strokes"])), [len(q) for q in s["strokes"]])
    chars = sorted({s["char"] for s in samples})
    writers = sorted({s["writer"] for s in samples})
    c2i, w2i = {c: i for i, c in enumerate(chars)}, {w: i for i, w in enumerate(writers)}
    np.savez_compressed(out_npz, pts=P, sids=SI, n=n,
                        char=np.array([c2i[s["char"]] for s in samples], np.int32),
                        writer=np.array([w2i[s["writer"]] for s in samples], np.int32))
    with open(out_npz, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    split = {s["writer"]: s["split"] for s in samples}
    by = collections.Counter((s["source"], s["split"]) for s in samples)
    meta = {"manifest": {"built": time.strftime("%Y-%m-%d"), "sources": SOURCES, "samples": N, "npz_sha256": digest,
                         "per_source_split": {f"{a}/{b}": v for (a, b), v in sorted(by.items())},
                         "uji_point_spacing": step, "plucoll_thinning": plc_factor,
                         "dropped": {"plucoll": plc_why, "omniglot": omg_why, "extremely_bad": len(dropped_bad)},
                         "reading": reading, "per_writer_char_max": PER_WC},
            "chars": chars, "writers": writers, "split": split,
            "source": {w: next(s["source"] for s in samples if s["writer"] == w) for w in writers},
            "extremely_bad": dropped_bad}
    with open(out_json, "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"{N} samples kept from {len(writers)} writers; read by the fold recognizers: {reading}; "
          f"{dict(by)} [{time.time() - t0:.0f}s]")
    return meta


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    build(device=ap.parse_args().device)
