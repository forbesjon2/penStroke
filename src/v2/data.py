"""Training data for the 2.x model: single characters, each with a few of its writer's samples
of other characters as the style to write it in.

    python -m src.v2.data        # writes data/processed/v2_chars.npz and v2_chars.json

Every writer of the glyph bank (UJI Pen Characters v2 and Pendigits, CC BY 4.0; train, val and
test splits, kept apart by writer) contributes:

* their own samples, every repetition, as recorded (scaled to the common cap height);
* for letter writers (UJI), the characters the glyph bank builds from their strokes
  (src/glyphbank/symbols.py: math symbols, Greek, accented letters), BUILT_VARIANTS copies each
  with different pieces of the writer's own ink and different noise.

Training (CharBatches) picks a group of characters by its share (src/v2/charset.SHARES), a
character of that group, a train writer who can write it, and one of their samples of it; the
style is REFS of that writer's own samples of other characters. The same small random slant,
size and turn is applied to the target and its style samples, so the style says how to write it.

Each character's length cap (points) is set here from the data, for sampling.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time

import numpy as np

from src.glyphbank import symbols
from src.glyphbank.bank import GlyphBank, stable_hash
from src.v2 import charset as cs2

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROC = os.path.join(ROOT, "data", "processed")
OUT_NPZ = os.path.join(PROC, "v2_chars.npz")
OUT_JSON = os.path.join(PROC, "v2_chars.json")

MAX_POINTS = 256          # longer samples are dropped (own samples: 99.9th percentile is ~225)
BUILT_VARIANTS = 3
BUILD_NEATNESS = 0.5
REFS = 8                  # style samples per character
REF_POINTS = 96           # style samples are cut down to this many points
CAP_FACTOR = 1.25         # length cap: this times the 99th percentile of the character's lengths
CAP_MIN = 24


def check_mark(bank: GlyphBank, writer: str, pos: int, seed: int, neatness: float,
               lower: float = 1.0) -> list[np.ndarray]:
    """The radical's fixed part, the check mark (src/v2/charset.CHECK), drawn with the writer's
    own dash like the glyph bank's other built symbols. It ends at its top right."""
    rng = np.random.default_rng([seed, stable_hash(writer, "sym", "√check", pos)])
    b = symbols.SymbolBuilder(bank, writer, pos, seed, neatness, lower, rng)
    S = b.finish([b.polyline(cs2.CHECK, 0)])
    # the check is one stroke that must end at the top, where the bar starts
    s = S[0]
    if s[-1, 1] > s[0, 1]:
        s = s[::-1]
    return [s]


def bank_glyph(bank: GlyphBank, writer: str, ch: str, pos: int, seed: int, neatness: float,
               augment: bool = True) -> list[np.ndarray]:
    """One character as the glyph bank writes it, as strokes ((n, 2) arrays, font units, baseline
    0, y down, ink left at x = 0). Raises KeyError if the writer can't write it."""
    if ch == "√":
        try:
            S = check_mark(bank, writer, pos, seed, neatness)
        except symbols.CannotBuild as e:
            raise KeyError(str(e)) from None
    elif (writer, ch) in bank.index:
        idxs = sorted(bank.index[(writer, ch)])
        i = idxs[(pos + seed) % len(idxs)]
        n = bank.meta[i]["n_points"]
        p = bank.pts[i, :n].astype(np.float64)
        if augment:
            rng = np.random.default_rng([seed, stable_hash(writer, ch, pos)])
            p = bank._augment(p, rng, neatness)
        sids = bank.stroke_ids[i, :n]
        S = [p[sids == k] for k in range(int(sids.max()) + 1) if (sids == k).any()]
    else:
        try:
            S = bank._build(writer, ch, pos, seed, neatness, 1.0)
        except (symbols.CannotBuild, ValueError) as e:
            raise KeyError(str(e)) from None
    S = [np.asarray(s, float) for s in S if len(s)]
    x0 = min(s[:, 0].min() for s in S)
    return [s - np.array([x0, 0.0]) for s in S]


def _flat(S):
    p = np.concatenate(S)
    sids = np.repeat(np.arange(len(S)), [len(s) for s in S])
    return p, sids


def build(out_npz: str = OUT_NPZ, out_json: str = OUT_JSON, extra: str | None = None,
          derived: str | None = None) -> dict:
    """extra: more writers' own samples (src/v2/extra.py: v2_extra.npz), added as they are.
    derived: characters made from the writers' pen paths (src/v2/derive.py: v2_derived.npz),
    added as built samples (never style samples)."""
    t0 = time.time()
    bank = GlyphBank()
    split = {m["writer"]: m["split"] for m in bank.meta}
    vocab = cs2.model_chars()
    pts, sids, ns, chars, writers, own = [], [], [], [], [], []
    dropped = {"too_long": 0, "cannot_build": 0}
    for w in bank.writers:
        mine = {c for (ww, c) in bank.index if ww == w}
        letters = any(c.isalpha() for c in mine)
        for c in vocab:
            if c in mine:
                # every repetition, as recorded
                for i in sorted(bank.index[(w, c)]):
                    n = bank.meta[i]["n_points"]
                    if n > MAX_POINTS:
                        dropped["too_long"] += 1
                        continue
                    p = bank.pts[i, :n].astype(np.float32)
                    p[:, 0] -= p[:, 0].min()
                    pts.append(p); sids.append(bank.stroke_ids[i, :n].astype(np.int16)); ns.append(n)
                    chars.append(c); writers.append(w); own.append(True)
            elif letters:
                for v in range(BUILT_VARIANTS):
                    try:
                        S = bank_glyph(bank, w, c, v, v, BUILD_NEATNESS)
                    except KeyError:
                        dropped["cannot_build"] += v == 0
                        break
                    p, s = _flat(S)
                    if len(p) > MAX_POINTS:
                        dropped["too_long"] += 1
                        continue
                    pts.append(p.astype(np.float32)); sids.append(s.astype(np.int16)); ns.append(len(p))
                    chars.append(c); writers.append(w); own.append(False)
    extra_info = None
    if extra:
        with np.load(extra) as z:
            e = {k: z[k] for k in ("pts", "sids", "n", "char", "writer")}
        with open(extra.replace(".npz", ".json")) as f:
            em = json.load(f)
        known = set(vocab)
        dropped["extra_not_in_vocab"] = 0
        for k in range(len(e["n"])):
            c, n = em["chars"][e["char"][k]], int(e["n"][k])
            if c not in known:
                dropped["extra_not_in_vocab"] += 1
                continue
            if n > MAX_POINTS:
                dropped["too_long"] += 1
                continue
            pts.append(e["pts"][k, :n].astype(np.float32)); sids.append(e["sids"][k, :n].astype(np.int16)); ns.append(n)
            chars.append(c); writers.append(em["writers"][e["writer"][k]]); own.append(True)
        split.update(em["split"])
        extra_info = {"file": os.path.basename(extra), "npz_sha256": em["manifest"]["npz_sha256"],
                      "samples": len(e["n"]), "sources": em["manifest"]["sources"],
                      "per_source_split": em["manifest"]["per_source_split"]}
    derived_info = None
    if derived:
        with np.load(derived) as z:
            e = {k: z[k] for k in ("pts", "sids", "n", "char", "writer")}
        with open(derived.replace(".npz", ".json")) as f:
            dm = json.load(f)
        known, have = set(vocab), set(writers)
        dropped["derived_not_in_vocab"] = dropped["derived_unknown_writer"] = 0
        for k in range(len(e["n"])):
            c, w, n = dm["chars"][e["char"][k]], dm["writers"][e["writer"][k]], int(e["n"][k])
            if c not in known:
                dropped["derived_not_in_vocab"] += 1
                continue
            if w not in have:
                dropped["derived_unknown_writer"] += 1
                continue
            pts.append(e["pts"][k, :n].astype(np.float32)); sids.append(e["sids"][k, :n].astype(np.int16)); ns.append(n)
            chars.append(c); writers.append(w); own.append(False)
        derived_info = {"file": os.path.basename(derived), "npz_sha256": dm["manifest"]["npz_sha256"],
                        "samples": len(e["n"]), "keep_rule": dm["manifest"]["keep_rule"]}
    N = len(ns)
    P = np.zeros((N, MAX_POINTS, 2), np.float32)
    SI = np.full((N, MAX_POINTS), -1, np.int16)
    for k in range(N):
        P[k, :ns[k]] = pts[k]
        SI[k, :ns[k]] = sids[k]
    char_list = sorted(set(chars))
    writer_list = sorted(set(writers))
    c2i = {c: i for i, c in enumerate(char_list)}
    w2i = {w: i for i, w in enumerate(writer_list)}
    ci = np.array([c2i[c] for c in chars], np.int32)
    wi = np.array([w2i[w] for w in writers], np.int32)
    n_arr = np.array(ns, np.int32)
    own_arr = np.array(own, bool)
    # length caps. Tablets and writers differ ~3x in how densely they sample a stroke, so a cap
    # is set on lengths relative to the writer's density: a writer's density is the median, over
    # their own samples, of a sample's length over the median length of that character.
    med = {c: float(np.median(n_arr[(ci == c2i[c]) & own_arr])) for c in char_list if ((ci == c2i[c]) & own_arr).any()}
    density = {}
    for w in writer_list:
        r = [n_arr[k] / med[chars[k]] for k in np.flatnonzero((wi == w2i[w]) & own_arr) if chars[k] in med]
        density[w] = float(np.median(r)) if r else 1.0
    rel = n_arr / np.array([density[w] for w in writers])
    caps = {c: float(max(CAP_MIN / 2, CAP_FACTOR * np.percentile(rel[ci == c2i[c]], 99))) for c in char_list}
    np.savez_compressed(out_npz, pts=P, sids=SI, n=n_arr, char=ci, writer=wi, own=own_arr)
    with open(out_npz, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    manifest = {
        "built": time.strftime("%Y-%m-%d"),
        "sources": "glyph bank: UJI Pen Characters v2 + Pendigits (CC BY 4.0, tier A); built symbols "
                   "from the same writers' strokes and Hershey designs (src/glyphbank/symbols.py)",
        "samples": N, "own": int(own_arr.sum()), "built_samples": int((~own_arr).sum()),
        "built_variants": BUILT_VARIANTS, "build_neatness": BUILD_NEATNESS, "max_points": MAX_POINTS,
        "dropped": dropped, "npz_sha256": digest,
        "excluded_by_audit": len(bank.excluded), "extra": extra_info, "derived": derived_info,
        "composed_by_layout": "superscripts, subscripts, vulgar fractions, ∛ ∜, accented letters, "
                              "look-alikes (src/v2/charset.composed_by_layout): not in the data",
        "cap_rule": f"cap(char, writer) = clip(ceil(caps[char] * density(writer)), {CAP_MIN}, {MAX_POINTS}); "
                    f"caps[char] = {CAP_FACTOR} * p99 of the char's lengths over their writers' density",
        "font_units": {"baseline": 0, "y_axis": "down", "cap_height": 700.0},
    }
    meta = {"manifest": manifest, "chars": char_list, "writers": writer_list,
            "split": {w: split[w] for w in writer_list}, "caps": caps, "char_median": med,
            "density": density}
    with open(out_json, "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"{N} samples ({manifest['own']} own, {manifest['built_samples']} built), {len(char_list)} characters, "
          f"{len(writer_list)} writers; dropped {dropped} [{time.time() - t0:.0f}s]")
    return meta


# ---- training batches ------------------------------------------------------------------------
class CharData:
    """The built data in memory, and batches of (target character, style samples)."""

    def __init__(self, npz: str = OUT_NPZ, meta_json: str = OUT_JSON, gen: str | None = None,
                 gen_share: float = 0.0, focus: str = "", focus_share: float = 0.0, only=None):
        """gen: the model's own characters that passed the filter (src/v2/selftrain.py); a
        picked character comes from them with probability gen_share, where there are any.
        focus: characters to train on far more than their group's share: each pick is one of
        them with probability focus_share (where the writer has any). only: the characters to
        train on (a vocabulary), others are left out."""
        self.focus_chars, self.focus_share = focus, focus_share
        d = np.load(npz)
        self.pts, self.sids, self.n = d["pts"], d["sids"], d["n"]
        self.char, self.writer, self.own = d["char"], d["writer"], d["own"]
        self.n_data = len(self.n)
        self.gen_share = gen_share
        self.by_wc_gen: dict[tuple[int, int], list[int]] = {}
        if gen:
            g = np.load(gen)
            self.pts = np.concatenate([self.pts, g["pts"]])
            self.sids = np.concatenate([self.sids, g["sids"]])
            self.n = np.concatenate([self.n, g["n"]])
            self.char = np.concatenate([self.char, g["char"]])
            self.writer = np.concatenate([self.writer, g["writer"]])
            self.own = np.concatenate([self.own, np.zeros(len(g["n"]), bool)])
            for i in range(self.n_data, len(self.n)):
                self.by_wc_gen.setdefault((int(self.writer[i]), int(self.char[i])), []).append(i)
        with open(meta_json) as f:
            self.meta = json.load(f)
        self.chars = self.meta["chars"]
        self.writers = self.meta["writers"]
        self.split = self.meta["split"]
        self.caps = self.meta["caps"]
        # (writer, char) -> sample indices; writer -> own sample indices
        self.by_wc: dict[tuple[int, int], list[int]] = {}
        self.own_of: dict[int, list[int]] = {}
        for i in range(self.n_data):
            if self.own[i]:
                self.own_of.setdefault(int(self.writer[i]), []).append(i)
            if only is not None and self.chars[self.char[i]] not in only:
                continue
            self.by_wc.setdefault((int(self.writer[i]), int(self.char[i])), []).append(i)

    def writers_in(self, split: str) -> list[int]:
        return [i for i, w in enumerate(self.writers) if self.split[w] == split]

    def index(self, split: str) -> dict:
        """For one split: {"chars": group -> char -> [writers who have it], "pools": writer ->
        group -> [chars]}, over writers with enough of their own samples for a style."""
        ws = set(self.writers_in(split))
        chars: dict[str, dict[int, list[int]]] = {}
        pools: dict[int, dict[str, list[int]]] = {}
        focus = {i for i, c in enumerate(self.chars) if c in self.focus_chars}
        f_chars: dict[int, list[int]] = {}
        f_pools: dict[int, list[int]] = {}
        for (w, c) in sorted(self.by_wc):
            if w in ws and len(self.own_of.get(w, [])) > REFS:
                g = cs2.group_of(self.chars[c])
                chars.setdefault(g, {}).setdefault(c, []).append(w)
                pools.setdefault(w, {}).setdefault(g, []).append(c)
                if c in focus:
                    f_chars.setdefault(c, []).append(w)
                    f_pools.setdefault(w, []).append(c)
        return {"chars": chars, "pools": pools, "focus": sorted(f_chars.items()), "focus_pools": f_pools}

    def strokes(self, i: int) -> list[np.ndarray]:
        n = self.n[i]
        p, s = self.pts[i, :n].astype(np.float64), self.sids[i, :n]
        return [p[s == k] for k in range(int(s.max()) + 1) if (s == k).any()]

    def refs_for(self, w: int, avoid: set, rng: np.random.Generator, k: int = REFS) -> list[int]:
        """k of the writer's own samples of characters not in `avoid` (fewer if they have fewer)."""
        pool = [i for i in self.own_of.get(w, []) if int(self.char[i]) not in avoid]
        if not pool:
            return []
        pick = rng.choice(len(pool), size=min(k, len(pool)), replace=False)
        return [pool[j] for j in pick]

    def _group(self, rng, options: list[str]) -> str:
        p = np.array([cs2.SHARES[g] for g in options])
        return options[rng.choice(len(options), p=p / p.sum())]

    def sample_group(self, rng: np.random.Generator, index: dict, n: int, k: int = REFS) -> tuple[list[int], list[int]]:
        """n samples by one writer and k of their own samples of other characters (the style).
        The first character is picked by group share, then a writer who has it; the rest are
        that writer's, by group share."""
        chars = index["chars"]
        focus = index.get("focus")
        if focus and self.focus_share and rng.random() < self.focus_share:
            c, ws = focus[rng.integers(len(focus))]
            w = ws[rng.integers(len(ws))]
        else:
            g = self._group(rng, [g for g in cs2.SHARES if g in chars])
            cs = list(chars[g])
            c = cs[rng.integers(len(cs))]
            w = chars[g][c][rng.integers(len(chars[g][c]))]
        picked = [c]
        pools = index["pools"][w]
        mine = index.get("focus_pools", {}).get(w)
        for _ in range(n - 1):
            if mine and self.focus_share and rng.random() < self.focus_share:
                picked.append(mine[rng.integers(len(mine))])
                continue
            g = self._group(rng, [g for g in cs2.SHARES if g in pools])
            picked.append(pools[g][rng.integers(len(pools[g]))])
        items = []
        for c in picked:
            its = self.by_wc[(w, c)]
            if self.gen_share and (w, c) in self.by_wc_gen and rng.random() < self.gen_share:
                its = self.by_wc_gen[(w, c)]
            items.append(its[rng.integers(len(its))])
        return items, self.refs_for(w, set(picked), rng, k)


def augment_matrix(rng: np.random.Generator) -> np.ndarray:
    """A small random slant, uneven size and turn (2x2, applied about the baseline's left end)."""
    sh = rng.uniform(-0.12, 0.12)
    sx, sy = np.exp(rng.normal(0, 0.05)), np.exp(rng.normal(0, 0.05))
    a = rng.normal(0, 1.5) * np.pi / 180
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return R @ np.array([[sx, -sh * sy], [0.0, sy]])


def apply(S: list[np.ndarray], M: np.ndarray) -> list[np.ndarray]:
    S = [s @ M.T for s in S]
    x0 = min(s[:, 0].min() for s in S)
    return [s - np.array([x0, 0.0]) for s in S]


def ref_rows(S: list[np.ndarray], max_points: int = REF_POINTS) -> np.ndarray:
    """A style sample as encoder input: (n, 3) rows of x, y (cap heights) and starts-a-stroke."""
    p, sids = _flat(S)
    new = np.r_[1.0, (sids[1:] != sids[:-1]).astype(float)]
    if len(p) > max_points:      # keep stroke starts, thin the rest evenly
        keep = np.unique(np.r_[np.flatnonzero(new), np.linspace(0, len(p) - 1, max_points).round().astype(int)])
        keep = keep[np.linspace(0, len(keep) - 1, max_points).round().astype(int)] if len(keep) > max_points else keep
        p, new = p[keep], new[keep]
    return np.concatenate([p / 700.0, new[:, None]], axis=1).astype(np.float32)


def encode(S: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A character's strokes -> (points (n, 2), moves (n, 2), kinds (n,), pen states (n,)).
    moves[i] is points[i] minus the point before it (the origin for the first); kinds[i] is
    FIRST, DOWN or JUMP; states[i] says what follows point i: CONTINUE, UP or END."""
    from src.v2.model import CONTINUE, DOWN, END, FIRST, JUMP, UP
    p, sids = _flat(S)
    moves = np.diff(np.vstack([np.zeros((1, 2)), p]), axis=0)
    same = np.r_[False, sids[1:] == sids[:-1]]
    kinds = np.where(same, DOWN, JUMP)
    kinds[0] = FIRST
    states = np.where(np.r_[same[1:], False], CONTINUE, UP)
    states[-1] = END
    return p, moves, kinds.astype(np.int64), states.astype(np.int64)


def decode(points: np.ndarray, kinds: np.ndarray) -> list[np.ndarray]:
    """Points and their kinds of move -> strokes (a JUMP starts a new one)."""
    from src.v2.model import JUMP
    cuts = np.flatnonzero(kinds == JUMP)
    return [s for s in np.split(points, cuts) if len(s)]


def density_of(samples: list[tuple[str, int]], char_median: dict) -> float:
    """A writer's point density from their own samples [(char, n_points)] (see build)."""
    r = [n / char_median[c] for c, n in samples if c in char_median]
    return float(np.median(r)) if r else 1.0


def cap_for(caps: dict, ch: str, density: float) -> int:
    """The most points the model may write for `ch` in a hand of this density."""
    return int(min(MAX_POINTS, max(CAP_MIN, math.ceil(caps[ch] * density))))


def config_hash(meta: dict) -> str:
    return meta["manifest"]["npz_sha256"][:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_NPZ, help="the .npz to write (its .json alongside)")
    ap.add_argument("--extra", default=None, help="more writers' samples, from src/v2/extra.py")
    ap.add_argument("--derived", default=None, help="characters made from pen paths, from src/v2/derive.py")
    args = ap.parse_args()
    build(args.out, args.out.replace(".npz", ".json"), args.extra, args.derived)


if __name__ == "__main__":
    main()
