"""PluColl (UNIPEN/NICI/HP, 1994): real online words with human per-letter labels -> word runs.

Source (CC BY 4.0, https://zenodo.org/records/7894283), in data/raw/plucoll/:
  Plucoll-hwr-lbl/<writer>/<set>/<writer>-<set>-<nnn>-<word>.hwr   one row per sample at 100 Hz:
      x y z, tablet units (50 per mm), y up, z 0 = pen up (still sampled), 100 = pen down
  ....lbl   one row per labelled piece: token, first row, row count, confidence. A letter
      written in several strokes (i and its dot, t and its bar) has a row per stroke; "_" and "~"
      mark connecting strokes and noise; a few tokens name two letters ("tt", "ch").
  plucoll/<writer>/*.dat   UNIPEN headers: the writer's self-declared .STYLE, hand, age.

Each kept word becomes a run: points in font units (baseline 0, y down, TARGET_CAP per cap
height), a character index per point, stroke ids, times in seconds. Letters are emitted in text
order: a pen-down stroke that runs on from one letter into the next (cursive) is cut where the
letter changes, and a stroke added to an earlier letter later on (an i dot or t bar made at the
end of the word) is moved to right after that letter. A character changes only at a stroke start,
so a cut stroke becomes a jump of zero length. Line 2.x takes the letters that are whole pen-down
strokes from these runs (src/v2/extra.py).

python -m src.pipeline.parse_plucoll  ->  data/processed/words_plucoll.npz, words_plucoll.json
"""
from __future__ import annotations

import collections
import glob
import hashlib
import json
import os
import re
from datetime import datetime

import numpy as np

from src.pipeline.normalize import TARGET_CAP, writer_split

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "data", "raw", "plucoll")
PROC = os.path.join(ROOT, "data", "processed")

SOURCE = {
    "id": "plucoll-1994",
    "url": "https://zenodo.org/records/7894283",
    "license": "CC BY 4.0",
    "tier": "A",
    "kind": "online",
    "citation": "L. Schomaker. PluColl - The UNIPEN/NICI/HP data collection of Summer/Autumn 1994. "
                "Zenodo, doi:10.5281/zenodo.7894283.",
}
HZ = 100.0
REORDER_LIFT = 0.15          # seconds between pieces whose order was changed (no real time exists)
MAX_POINTS = 700             # same cap as the composed runs (attention memory is O(T^2))
BASE = set("abcdehiklmnorstuvwxz")   # letters that sit on the baseline (f, g, j, p, q, y may not)
ASC = set("bdhkl")
XH = set("acemnorsuvwxz")
LETTERS = re.compile(r"^[a-z]+$")


def read_hwr(path: str) -> np.ndarray:
    return np.loadtxt(path, dtype=np.float64, ndmin=2)


def read_lbl(path: str) -> list[tuple[str, int, int]]:
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="latin-1") as f:
        for line in f:
            p = line.split()
            if len(p) >= 3:
                out.append((p[0], int(p[1]), int(p[2])))
    return sorted(out, key=lambda r: r[1])


def writer_styles() -> dict[str, str]:
    """Self-declared .STYLE per writer (lower-case writer name -> CURSIVE / MIXED / PRINT)."""
    out = {}
    for d in glob.glob(os.path.join(RAW, "plucoll", "*", "")):
        for dat in sorted(glob.glob(os.path.join(d, "*.dat"))):
            with open(dat, encoding="latin-1") as fh:
                for line in fh:
                    if line.startswith(".STYLE"):
                        out[os.path.basename(d.rstrip(os.sep)).lower()] = line.split()[1].upper()
                        break
            if os.path.basename(d.rstrip(os.sep)).lower() in out:
                break
    return out


def assign(word: str, rows: np.ndarray, labels) -> tuple[np.ndarray | None, str]:
    """Letter index per row (-1 = pen up), or (None, reason)."""
    down = rows[:, 2] > 0
    n = len(rows)
    L = len(word)
    tokens = [(t, a, c) for t, a, c in labels if t not in ("_", "~")]
    if any(len(t) != 1 for t, _, _ in tokens):
        return None, "two-letter label"
    owner = np.full(n, -1)
    lo = np.full(L, np.inf)
    hi = np.full(L, -np.inf)
    ys = rows[down, 1]
    xh = max(np.percentile(ys, 90) - np.percentile(ys, 10), 1.0) * 0.5 if len(ys) else 1.0
    aside = []
    k = -1
    for t, a, c in tokens:
        idx = np.arange(max(a, 0), min(a + c, n))
        idx = idx[down[idx]] if len(idx) else idx
        if len(idx) == 0:
            continue
        x0, x1 = rows[idx, 0].min(), rows[idx, 0].max()
        nxt = k + 1 < L and word[k + 1] == t
        same = k >= 0 and word[k] == t
        if nxt and same:          # a doubled letter (gg) or a second stroke of this one
            new = x0 > hi[k] - 0.3 * xh
        elif nxt:
            new = True
        elif same:
            new = False
        else:
            aside.append((t, idx, x0, x1))
            continue
        if new:
            k += 1
        owner[idx] = np.where(owner[idx] < 0, k, owner[idx])
        lo[k], hi[k] = min(lo[k], x0), max(hi[k], x1)
    if k != L - 1:
        return None, "labels don't cover the word"
    for t, idx, x0, x1 in aside:   # strokes made later (i dots, t bars): over the nearest such letter
        cand = [j for j in range(L) if word[j] == t]
        if not cand:
            return None, "label not in word"
        cx = (x0 + x1) / 2
        j = min(cand, key=lambda j: max(lo[j] - cx, cx - hi[j], 0.0))
        owner[idx] = np.where(owner[idx] < 0, j, owner[idx])
    if (owner[down] >= 0).mean() < 0.6:
        return None, "under 60% of the ink labelled"
    # unlabelled pen-down rows: within a stroke, the next labelled letter (a lead-in), else the
    # previous one (a tail); a stroke with no label at all goes with the letter it sits over
    strokes = []
    r = 0
    while r < n:
        if down[r]:
            s = r
            while r < n and down[r]:
                r += 1
            strokes.append(np.arange(s, r))
        else:
            r += 1
    for st in strokes:
        lab = owner[st]
        if (lab >= 0).any():
            nxt_lab = -1
            for i in range(len(st) - 1, -1, -1):
                if lab[i] >= 0:
                    nxt_lab = lab[i]
                elif nxt_lab >= 0:
                    owner[st[i]] = nxt_lab
            prev = -1
            for i in range(len(st)):
                if owner[st[i]] >= 0:
                    prev = owner[st[i]]
                else:
                    owner[st[i]] = prev
        else:
            p = rows[st, :2]
            travel = np.hypot(*np.diff(p, axis=0).T).sum() if len(p) > 1 else 0.0
            if travel > 1.5 * xh:
                return None, "long unlabelled stroke"
            cx = p[:, 0].mean()
            owner[st] = min(range(L), key=lambda j: max(lo[j] - cx, cx - hi[j], 0.0))
    if len(np.unique(owner[down])) != L:
        return None, "a letter with no ink of its own (overlapping labels)"
    return owner, ""


def build_run(word: str, rows: np.ndarray, owner: np.ndarray):
    """Pieces in text order -> pts (tablet units, y down), letter per point, piece ids, times, and
    per point whether its piece is a whole pen-down stroke (not cut out of a joined one)."""
    down = rows[:, 2] > 0
    pieces = []                                       # (letter, rows)
    r, n = 0, len(rows)
    while r < n:
        if down[r]:
            s = r
            while r + 1 < n and down[r + 1] and owner[r + 1] == owner[s]:
                r += 1
            pieces.append((int(owner[s]), np.arange(s, r + 1)))
        r += 1
    order = sorted(range(len(pieces)), key=lambda i: (pieces[i][0], pieces[i][1][0]))
    pts, cop, sid, ts, whole = [], [], [], [], []
    t_cursor, last_row = 0.0, None
    for new_id, i in enumerate(order):
        letter, idx = pieces[i]
        if last_row is None:
            gap = 0.0
        elif idx[0] > last_row:
            gap = (idx[0] - last_row) / HZ            # real time, pen lift included
        else:
            gap = REORDER_LIFT
        t = t_cursor + gap + (idx - idx[0]) / HZ
        pts.append(np.c_[rows[idx, 0], -rows[idx, 1]])
        cop.append(np.full(len(idx), letter))
        sid.append(np.full(len(idx), new_id))
        ts.append(t)
        whole.append(np.full(len(idx), (idx[0] == 0 or not down[idx[0] - 1]) and
                             (idx[-1] == n - 1 or not down[idx[-1] + 1])))
        t_cursor, last_row = t[-1], idx[-1]
    return (np.concatenate(pts), np.concatenate(cop), np.concatenate(sid), np.concatenate(ts),
            np.concatenate(whole))


def baseline_fit(pts: np.ndarray, cop: np.ndarray, word: str):
    """Baseline as a line y = a + b x (y down) through the bottoms of baseline letters."""
    xs, ys = [], []
    for j, ch in enumerate(word):
        if ch in BASE and (cop == j).any():
            p = pts[cop == j]
            xs.append(p[:, 0].mean())
            ys.append(np.percentile(p[:, 1], 92))
    if not xs:
        return None
    xs, ys = np.array(xs), np.array(ys)
    if len(xs) >= 3 and np.ptp(xs) > 0:
        b, a = np.polyfit(xs, ys, 1)
        resid = ys - (a + b * xs)
        keep = np.abs(resid) <= max(2.5 * np.median(np.abs(resid)), 1e-6)
        if keep.sum() >= 3:
            b, a = np.polyfit(xs[keep], ys[keep], 1)
        b = float(np.clip(b, -0.18, 0.18))
        a = float(np.median(ys - b * xs))
    else:
        b, a = 0.0, float(np.median(ys))
    return a, b


def level(pts: np.ndarray, a: float, b: float) -> np.ndarray:
    """Rotate so the baseline is horizontal, then put it at y = 0 (y down)."""
    th = np.arctan(b)
    c, s = np.cos(-th), np.sin(-th)
    x, y = pts[:, 0], pts[:, 1] - a
    return np.c_[c * x - s * y, s * x + c * y]


def target_heights() -> tuple[float, float]:
    """Median height above the baseline of ascender letters (b d h k l) and of x-height letters in
    the UJI samples, in font units: PluColl writers are scaled to the same proportions."""
    with open(os.path.join(PROC, "meta.json")) as f:
        meta = json.load(f)
    pts = np.load(os.path.join(PROC, "dataset.npz"))["pts"]
    asc, xh = [], []
    for i, m in enumerate(meta):
        if m["source"].startswith("uji") and m["char"] in ASC | XH:
            p = pts[i][~np.isnan(pts[i][:, 0])]
            (asc if m["char"] in ASC else xh).append(-p[:, 1].min())
    return float(np.median(asc)), float(np.median(xh))


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    styles = writer_styles()
    asc_target, xh_target = target_heights()
    files = sorted(glob.glob(os.path.join(RAW, "Plucoll-hwr-lbl", "*", "*", "*.hwr")))
    why = collections.Counter()
    words = []                                         # (writer, set, word, pts_tablet_levelled, cop, sid, t)
    lifts = []                                         # per word: how many times the pen went down
    for f in files:
        name = os.path.basename(f)[:-4]
        parts = name.split("-", 3)
        if len(parts) != 4:
            why["file name"] += 1
            continue
        writer, wset, _, word = parts
        if not LETTERS.match(word):
            why["not a-z"] += 1
            continue
        labels = read_lbl(f[:-4] + ".lbl")
        if not labels:
            why["no labels"] += 1
            continue
        rows = read_hwr(f)
        if rows.shape[1] < 3 or not (rows[:, 2] > 0).any():
            why["no ink"] += 1
            continue
        owner, reason = assign(word, rows, labels)
        if owner is None:
            why[reason] += 1
            continue
        pts, cop, sid, t, whole = build_run(word, rows, owner)
        fit = baseline_fit(pts, cop, word)
        if fit is None:
            why["no baseline letters"] += 1
            continue
        words.append([writer.lower(), wset, word, level(pts, *fit), cop, sid, t, whole])
        down = (rows[:, 2] > 0).astype(int)
        lifts.append(int(down[0] + (np.diff(down) == 1).sum()))   # pen-down strokes as written

    # capitals: the prompts are lower case, but some writers wrote words in capitals (ESSAY) or
    # began names with one (Oxford). A letter whose lower case is x-height but whose top reaches
    # the writer's ascender height is a capital. (b d h k l can't be told apart by height.)
    def top_of(pts, cop, j):
        return -np.percentile(pts[cop == j, 1], 3)

    asc_med = {}
    for writer in {w[0] for w in words}:
        a = [top_of(p, c, j) for w, _, word, p, c, *_ in words if w == writer
             for j, ch in enumerate(word) if ch in ASC]
        if len(a) >= 20:
            asc_med[writer] = float(np.median(a))
    for item in words:
        writer, _, word, pts, cop, *_ = item
        if writer not in asc_med:
            continue
        xt = [(j, top_of(pts, cop, j)) for j, ch in enumerate(word) if ch in XH]
        if not xt:
            continue
        if np.median([t for _, t in xt]) > 0.8 * asc_med[writer]:
            item[2] = word.upper()
            why["kept: written in capitals"] += 1
        elif word[0] in XH and xt[0][0] == 0 and xt[0][1] > 0.8 * asc_med[writer] and \
                (len(xt) < 2 or np.median([t for _, t in xt[1:]]) < 0.65 * asc_med[writer]):
            item[2] = word[0].upper() + word[1:]
            why["kept: capital first letter"] += 1

    # per-writer scale: lower-case ascender and x-height letters to the UJI proportions
    tops = collections.defaultdict(lambda: ([], []))
    for writer, _, word, pts, cop, *_ in words:
        for j, ch in enumerate(word):
            if ch in ASC or ch in XH:
                tops[writer][0 if ch in ASC else 1].append(top_of(pts, cop, j))
    scale = {}
    for w, (a, x) in tops.items():
        if len(a) >= 20 and len(x) >= 20:
            scale[w] = float(np.sqrt((asc_target / np.median(a)) * (xh_target / np.median(x))))

    writers = sorted(scale)
    split_of = {w: s for s, ws in writer_split(writers).items() for w in ws}
    kept, meta = [], []
    for (writer, wset, word, pts, cop, sid, t, whole), n_down in zip(words, lifts):
        if writer not in scale:
            why["writer too few letters"] += 1
            continue
        p = pts * scale[writer]
        p[:, 0] -= p[:, 0].min()
        h = np.ptp(p[:, 1])
        if not (0.4 * TARGET_CAP <= h <= 4.5 * TARGET_CAP) or p[:, 0].max() > 1400 * len(word):
            why["outsized (stray ink)"] += 1
            continue
        if len(p) > MAX_POINTS:
            why[f"over {MAX_POINTS} points"] += 1
            continue
        kept.append((p.astype(np.float32), cop.astype(np.int16), sid.astype(np.int32), t.astype(np.float32), whole))
        wid = f"plc_{writer}"
        meta.append({"text": word, "writer": wid, "set": wset, "style": styles.get(writer, "?"),
                     "split": split_of[writer], "source": SOURCE["id"], "license": SOURCE["license"],
                     "tier": SOURCE["tier"], "kind": SOURCE["kind"], "n_points": len(p),
                     "n_strokes": int(sid.max() + 1), "pen_downs": n_down, "real_timing": True})

    max_pts = max(len(k[0]) for k in kept)
    N = len(kept)
    P = np.full((N, max_pts, 2), np.nan, np.float32)
    C = np.full((N, max_pts), -1, np.int16)
    S = np.full((N, max_pts), -1, np.int32)
    T = np.full((N, max_pts), np.nan, np.float32)
    W = np.zeros((N, max_pts), bool)          # the point's piece is a whole pen-down stroke
    for i, (p, c, s, t, w) in enumerate(kept):
        n = len(p)
        P[i, :n], C[i, :n], S[i, :n], T[i, :n], W[i, :n] = p, c, s, t, w
    os.makedirs(PROC, exist_ok=True)
    np.savez_compressed(os.path.join(PROC, "words_plucoll.npz"), pts=P, char_of_point=C, stroke_ids=S, t=T,
                        whole=W, max_pts=np.array([max_pts]))
    archive = os.path.join(RAW, "Plucoll-hwr-lbl.tgz")
    manifest = dict(SOURCE, built=str(datetime.now().astimezone().date()),
                    files={"Plucoll-hwr-lbl.tgz": {"sha256": sha256(archive), "bytes": os.path.getsize(archive)}}
                    if os.path.exists(archive) else {},
                    words=N, writers={s: sorted(w for w in writers if split_of[w] == s)
                                      for s in ("train", "val", "test")},
                    scale_targets={"ascender": asc_target, "x_height": xh_target},
                    pen_downs_per_letter={w: float(np.median([m["pen_downs"] / len(m["text"].replace(" ", ""))
                                                             for m in meta if m["writer"] == f"plc_{w}"]))
                                          for w in writers if any(m["writer"] == f"plc_{w}" for m in meta)},
                    writer_scale=scale, dropped=dict(why))
    with open(os.path.join(PROC, "words_plucoll.json"), "w") as fh:
        json.dump({"manifest": manifest, "words": meta}, fh)

    by_split = collections.Counter(m["split"] for m in meta)
    by_style = collections.Counter(m["style"] for m in meta)
    print(f"{len(files)} files -> {N} words kept from {len(writers)} writers "
          f"(train {by_split['train']}, val {by_split['val']}, test {by_split['test']}); styles {dict(by_style)}")
    print("dropped:", dict(why.most_common()))
    print(f"points per word: median {int(np.median([m['n_points'] for m in meta]))}, max {max_pts}; "
          f"scale per writer {min(scale.values()):.3f}-{max(scale.values()):.3f} font units per tablet unit")


if __name__ == "__main__":
    main()
