"""More training data for the 2.x model from its own writing, kept only where a recognizer reads
it at least as well as it reads the real data.

    python -m src.v2.selftrain --ckpt results/checkpoints/hws-v2.2-small-final.pt \
        --data data/processed/v2_chars-2.2.npz --target 250000 --out data/processed/v2_gen-2.2.npz
    python -m src.v2.train --data data/processed/v2_chars-2.2.npz --gen data/processed/v2_gen-2.2.npz ...

1. The filter recognizer (the broad reader's filter twin, reader-broad-filter.pt from
   src/v2/reader.py --role filter, which knows the usual handwritten forms of the calculus and
   Greek symbols. It is another design and seed than the judge and the broad reader, which grade
   the evaluations and never filter, so the model is not trained toward the grader) scores every
   train-split sample of the data (src/v2/data.py): its probability for the right character.
   Each character's threshold is the lower quartile of those scores.
2. The model writes, in rounds, every character each train-split writer has in the data (their
   own, and for UJI writers the built ones), in that writer's style (their own samples; writers
   from other sources too, src/v2/extra.py), a little looser than for display (GEN_NEATNESS) so
   what is kept still varies. Anything the length cap had to end is dropped.
3. A written character is kept if the filter scores it at or above its character's threshold.
   With --target (train samples in all), rounds go on until enough are kept.

Writes data/processed/v2_gen.npz (the layout of v2_chars.npz; character and writer indices are
v2_chars.json's) and v2_gen.json (thresholds, counts, provenance). Val and test writers are
never written: they stay unseen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time

import numpy as np

from src.v2 import charset as cs2
from src.v2 import data as D

GEN_NPZ = os.path.join(D.PROC, "v2_gen.npz")
QUANTILE = 25
GEN_PER = 2
GEN_NEATNESS = 0.5


class Filter:
    """p(the intended character) for strokes in a writer's frame: the broad reader's filter
    twin."""

    def __init__(self):
        import torch

        from src.eval.recognizer import Recognizer
        from src.v2.reader import FILTER_CKPT
        self.torch = torch
        self.path = FILTER_CKPT
        self.rec = Recognizer(self.path)
        self.c2i = {c: i for i, c in enumerate(self.rec.classes)}

    def knows(self, ch: str) -> bool:
        return ch in self.c2i

    def scores(self, items: list[tuple[list, float, str]], batch: int = 2048) -> np.ndarray:
        torch = self.torch
        out = []
        for k in range(0, len(items), batch):
            part = items[k:k + batch]
            X = self.rec.images([(S, cap) for S, cap, _ in part])
            with torch.no_grad():
                x = torch.from_numpy(X).float().div(255).unsqueeze(1)
                p = torch.softmax(self.rec.net(x), 1).numpy()
            out.append(p[np.arange(len(part)), [self.c2i[c] for _, _, c in part]])
        return np.concatenate(out) if out else np.zeros(0)


def thresholds(cd: D.CharData, flt: Filter, bank) -> tuple[dict, dict]:
    """Per character: the lower quartile of the filter's scores on the train-split data of the
    glyph bank's writers (UJI, Pendigits: the data the filter knows; letters from other sources,
    looser hands, would lower the bar), and the median (for the record)."""
    known = set(bank.writers)
    tr = {w for w in cd.writers_in("train") if cd.writers[w] in known}
    idx = [i for i in range(len(cd.n)) if int(cd.writer[i]) in tr and flt.knows(cd.chars[cd.char[i]])]
    caps = {w: bank.style_metrics(cd.writers[w]).cap_height for w in tr}
    s = flt.scores([(cd.strokes(i), caps[int(cd.writer[i])], cd.chars[cd.char[i]]) for i in idx])
    by: dict[str, list[float]] = {}
    for i, v in zip(idx, s):
        by.setdefault(cd.chars[cd.char[i]], []).append(float(v))
    q = {c: float(np.percentile(v, QUANTILE)) for c, v in by.items()}
    med = {c: float(np.median(v)) for c, v in by.items()}
    return q, med


_WRITER = {}


def _write(args, device: str = "cpu"):
    ckpt, writer, chars, seeds, neatness, data = args
    import torch
    if device == "cpu":
        torch.set_num_threads(2)
    from src.v2.sample import V2Writer
    if (ckpt, data, device) not in _WRITER:
        _WRITER[(ckpt, data, device)] = V2Writer(ckpt, device=device, data=data)
    w = _WRITER[(ckpt, data, device)]
    chars = [c for c in chars if w.can_write(c)]
    out = []
    for seed in seeds:
        res = w.write_chars(chars, writer, seed=seed, neatness=neatness, tag="selftrain")
        out += [(c, S, info["capped"]) for c, (S, info) in zip(chars, res)]
    return writer, out


GROUP = 6      # writers per batch on a GPU (src/v2/sample.V2Writer.write_many)


def _write_group(group, device: str):
    """_write for several writers at once, as one batch."""
    from src.v2.sample import V2Writer
    ckpt, _, _, seeds, neatness, data = group[0]
    if (ckpt, data, device) not in _WRITER:
        _WRITER[(ckpt, data, device)] = V2Writer(ckpt, device=device, data=data)
    w = _WRITER[(ckpt, data, device)]
    out = {g[1]: [] for g in group}
    for seed in seeds:
        items = [(c, g[1]) for g in group for c in g[2] if w.can_write(c)]
        for (c, writer), (S, info) in zip(items, w.write_many(items, seed=seed, neatness=neatness, tag="selftrain")):
            out[writer].append((c, S, info["capped"]))
    return list(out.items())


def build(ckpt: str, workers: int = 6, per: int = GEN_PER, neatness: float = GEN_NEATNESS,
          limit: int | None = None, out_npz: str = GEN_NPZ, data: str = D.OUT_NPZ,
          target: int | None = None, max_rounds: int = 40, seed: int = 0, device: str = "cpu") -> dict:
    """data: the training data the generated characters join (their indices are its .json's).

    Without target: `per` rounds. With target (train samples in all, real + built + generated):
    rounds until enough are kept, then a random subset so the total is the target."""
    from src.glyphbank.bank import get_bank
    t0 = time.time()
    bank = get_bank()
    cd = D.CharData(data, data.replace(".npz", ".json"))
    flt = Filter()
    q, med = thresholds(cd, flt, bank)
    print(f"thresholds for {len(q)} characters: median of the lower quartiles {np.median(list(q.values())):.3f} "
          f"[{time.time() - t0:.0f}s]", flush=True)
    tr = cd.writers_in("train")[:limit]
    n_train = int(sum(1 for i in range(cd.n_data) if int(cd.writer[i]) in set(cd.writers_in("train"))))
    need = None if target is None else max(0, target - n_train)
    known = set(bank.writers)
    cap_of = {cd.writers[w]: bank.style_metrics(cd.writers[w]).cap_height if cd.writers[w] in known else 700.0
              for w in tr}
    jobs = []
    for w in tr:
        mine = sorted({cd.chars[c] for (ww, c) in cd.by_wc if ww == w})
        jobs.append((cd.writers[w], [c for c in mine if c in q and c != "√"]))
    pairs = sum(len(c) for _, c in jobs)
    print(f"{len(tr)} train writers, {pairs} writer-character pairs per round; train samples {n_train}"
          + (f", target {target}: {need} to keep" if target else ""), flush=True)
    stats = {"written": 0, "capped": 0, "too_long": 0, "candidates": 0, "kept": 0, "rounds": 0}
    kept, by_group = [], {}
    rounds = per if target is None else max_rounds
    # on the CPU, writers in parallel processes; on a GPU (mps), GROUP writers' characters at a
    # time as one batch, in this process
    pool = mp.get_context("spawn").Pool(workers) if device == "cpu" else None
    try:
        for r in range(rounds):
            batch = [(ckpt, w, chars, [100 + r], neatness, data) for w, chars in jobs]
            cand = []
            written = pool.imap_unordered(_write, batch) if pool else (
                x for k in range(0, len(batch), GROUP) for x in _write_group(batch[k:k + GROUP], device))
            for writer, rows in written:
                for c, S, capped in rows:
                    stats["written"] += 1
                    if capped or not S:
                        stats["capped"] += 1
                        continue
                    if sum(len(x) for x in S) > D.MAX_POINTS:
                        stats["too_long"] += 1
                        continue
                    cand.append((writer, c, S, cap_of[writer]))
            sc = flt.scores([(S, cap, c) for _, c, S, cap in cand])
            for k, (w, c, S, _) in enumerate(cand):
                g = by_group.setdefault(cs2.group_of(c), [0, 0])
                g[1] += 1
                if sc[k] >= q[c]:
                    g[0] += 1
                    kept.append((w, c, S))
            stats["candidates"] += len(cand)
            stats["rounds"] = r + 1
            print(f"round {r + 1}: {len(cand)} written and not capped, kept {len(kept)} so far "
                  f"[{time.time() - t0:.0f}s]", flush=True)
            if need is not None and len(kept) >= need:
                break
    finally:
        if pool:
            pool.close()
            pool.join()
    if need is not None and len(kept) > need:
        rng = np.random.default_rng(seed)
        kept = [kept[k] for k in sorted(rng.choice(len(kept), need, replace=False))]
    stats["kept"] = N = len(kept)
    c2i = {c: i for i, c in enumerate(cd.chars)}
    w2i = {w: i for i, w in enumerate(cd.writers)}
    P = np.zeros((N, D.MAX_POINTS, 2), np.float32)
    SI = np.full((N, D.MAX_POINTS), -1, np.int16)
    n_arr = np.zeros(N, np.int32)
    ci = np.zeros(N, np.int32)
    wi = np.zeros(N, np.int32)
    for j, (w, c, S) in enumerate(kept):
        p = np.concatenate(S)
        P[j, :len(p)] = p
        SI[j, :len(p)] = np.repeat(np.arange(len(S)), [len(x) for x in S])
        n_arr[j] = len(p)
        ci[j], wi[j] = c2i[c], w2i[w]
    np.savez_compressed(out_npz, pts=P, sids=SI, n=n_arr, char=ci, writer=wi, own=np.zeros(N, bool))
    with open(out_npz, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    meta = {"built": time.strftime("%Y-%m-%d"), "model": os.path.basename(ckpt),
            "filter": f"{os.path.relpath(flt.path, D.ROOT)} (not the judge or the broad reader)", "quantile": QUANTILE,
            "threshold_data": "train-split UJI and Pendigits samples (own and built)",
            "neatness": neatness, "writers": len(tr), "npz_sha256": digest, "target": target,
            "train_samples_before": n_train, "data": D.config_hash(cd.meta), **stats,
            "kept_by_group": {g: {"kept": v[0], "candidates": v[1], "share": v[0] / max(v[1], 1)} for g, v in by_group.items()},
            "thresholds": q, "real_median": med}
    with open(out_npz.replace(".npz", ".json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"{stats['written']} written in {stats['rounds']} rounds, {stats['capped']} capped, kept {N} "
          f"({sum(v[0] for v in by_group.values()) / max(stats['candidates'], 1):.1%} of those not capped passed) "
          f"[{time.time() - t0:.0f}s]")
    for g, v in sorted(meta["kept_by_group"].items()):
        print(f"  {g:7s} passed {v['kept']:6d} of {v['candidates']:6d} ({v['share']:.1%})")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--per", type=int, default=GEN_PER)
    ap.add_argument("--neatness", type=float, default=GEN_NEATNESS)
    ap.add_argument("--limit", type=int, default=None, help="only the first N train writers (a quick check)")
    ap.add_argument("--out", default=GEN_NPZ)
    ap.add_argument("--data", default=D.OUT_NPZ, help="the training data they join (src/v2/data.py --out)")
    ap.add_argument("--target", type=int, default=None,
                    help="train samples in all (real + built + generated): write rounds until enough are kept")
    ap.add_argument("--max-rounds", type=int, default=40)
    ap.add_argument("--device", default="cpu", help="cpu (worker processes) or mps (batched, one process)")
    args = ap.parse_args()
    build(args.ckpt, args.workers, args.per, args.neatness, args.limit, args.out, args.data,
          args.target, args.max_rounds, device=args.device)


if __name__ == "__main__":
    main()
