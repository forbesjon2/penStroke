"""Train the 2.x character model (src/v2/model.py) on src/v2/data.py's characters.

    python -m src.v2.data                                   # once: build the data
    python -m src.v2.train --steps 30000 --out results/checkpoints/hws-v2.0
    python -m src.v2.train --steps 30000 --out results/checkpoints/hws-v2.0 --resume

Train-split writers only; the val-split writers' loss is logged as it goes. Writes
<out>-last.pt every --ckpt-every steps (model, optimizer, schedule, random state: --resume
continues from it and refuses one made with other settings or data), <out>-final.pt, and
<out>-history.json. The config records the code's git commit and a hash of the uncommitted
changes, since the tree may be dirty.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F

from src.v2 import data as D
from src.v2.model import END, IN_DIM, N_KINDS, UNIT, CharWriter, mixture_nll

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CKPT_DIR = os.path.join(ROOT, "results", "checkpoints")
REFS_MIN = 3
JITTER = 0.5             # font units of noise on training points
GROUP = 8                # characters per writer in a batch (they share one style computation)


# ---- batches ----------------------------------------------------------------------------------
def offset_stats(cd: D.CharData, n: int = 500, seed: int = 0) -> dict:
    """Mean and std of moves of each kind (train writers), to scale them to unit size."""
    rng = np.random.default_rng(seed)
    idx = cd.index("train")
    acc = [[] for _ in range(N_KINDS)]
    for _ in range(n):
        items, _ = cd.sample_group(rng, idx, GROUP)
        for i in items:
            _, moves, kinds, _ = D.encode(cd.strokes(i))
            for k in range(N_KINDS):
                acc[k].append(moves[kinds == k])
    mean, std = [], []
    for k in range(N_KINDS):
        a = np.concatenate(acc[k])
        mean.append(a.mean(0).tolist())
        std.append(np.maximum(a.std(0), 1.0).tolist())
    return {"mean": mean, "std": std}


def make_batch(cd: D.CharData, groups: list[tuple[list[int], list[int]]], rng: np.random.Generator,
               stats: dict, c2i: dict, augment: bool = True) -> dict:
    """Arrays for a batch of writer groups: (samples by one writer, style samples of theirs). A
    group's samples and style samples get the same random slant, size and turn."""
    mean, std = np.array(stats["mean"]), np.array(stats["std"])
    enc, grp, refs = [], [], []
    for gi, (items, rs) in enumerate(groups):
        M = D.augment_matrix(rng) if augment else np.eye(2)
        for i in items:
            S = D.apply(cd.strokes(i), M)
            if augment:     # off the tablet's grid (see model.LOG_SIGMA_MIN)
                S = [s + rng.normal(0.0, JITTER, s.shape) for s in S]
            enc.append(D.encode(S) + (c2i[cd.chars[cd.char[i]]],))
            grp.append(gi)
        refs.append([(D.ref_rows(D.apply(cd.strokes(r), M)), c2i.get(cd.chars[cd.char[r]], 0)) for r in rs])
    B = len(enc)
    # few distinct shapes: MPS rebuilds its kernels for each new one
    T = min(bucket(max(len(e[0]) for e in enc) + 1), D.MAX_POINTS + 1) - 1
    rows = np.zeros((B, T + 1, IN_DIM), np.float32)
    tgt = np.zeros((B, T + 1, 2), np.float32)
    kind = np.zeros((B, T + 1), np.int64)
    off_ok = np.zeros((B, T + 1), bool)
    pen = np.full((B, T + 1), END, np.int64)
    pen_ok = np.zeros((B, T + 1), bool)
    char = np.zeros(B, np.int64)
    rows[:, 0, IN_DIM - 1] = 1.0                                   # the start row
    for b, (p, moves, kinds, states, c) in enumerate(enc):
        n = len(p)
        z = (moves - mean[kinds]) / std[kinds]
        rows[b, 1:n + 1, 0:2] = z
        rows[b, 1:n + 1, 2:5] = np.eye(N_KINDS)[kinds]
        rows[b, 1:n + 1, 5:7] = p / UNIT
        tgt[b, :n] = z                       # position j predicts point j + 1 ...
        kind[b, :n] = kinds
        off_ok[b, :n] = True
        pen[b, 1:n + 1] = states             # ... and, from j = 1, what follows point j
        pen_ok[b, 1:n + 1] = True
        char[b] = c
    G = len(groups)
    K = D.REFS
    L = D.REF_POINTS
    ref_rows = np.zeros((G, K, L, 3), np.float32)
    ref_len = np.ones((G, K), np.int64)
    ref_char = np.zeros((G, K), np.int64)
    ref_ok = np.zeros((G, K), bool)
    for g, r in enumerate(refs):
        for k, (x, c) in enumerate(r):
            ref_rows[g, k, :len(x)] = x
            ref_len[g, k] = len(x)
            ref_char[g, k] = c
            ref_ok[g, k] = True
    return {"rows": rows, "tgt": tgt, "kind": kind, "off_ok": off_ok, "pen": pen, "pen_ok": pen_ok,
            "char": char, "grp": np.array(grp, np.int64), "ref_rows": ref_rows, "ref_len": ref_len,
            "ref_char": ref_char, "ref_ok": ref_ok}


class Batches(torch.utils.data.IterableDataset):
    """Endless training batches, made in DataLoader worker processes."""

    def __init__(self, batch: int, stats: dict, c2i: dict, seed: int, start: int, gen: str | None = None,
                 gen_share: float = 0.0, data: str = D.OUT_NPZ, focus: str = "", focus_share: float = 0.0):
        self.batch, self.stats, self.c2i, self.seed, self.start = batch, stats, c2i, seed, start
        self.gen, self.gen_share, self.data = gen, gen_share, data
        self.focus, self.focus_share = focus, focus_share

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        rng = np.random.default_rng([self.seed, wid, self.start])
        cd = D.CharData(self.data, self.data.replace(".npz", ".json"), gen=self.gen, gen_share=self.gen_share,
                        focus=self.focus, focus_share=self.focus_share, only=set(self.c2i))
        idx = cd.index("train")
        while True:
            groups = [cd.sample_group(rng, idx, GROUP, int(rng.integers(REFS_MIN, D.REFS + 1)))
                      for _ in range(self.batch // GROUP)]
            yield make_batch(cd, groups, rng, self.stats, self.c2i)


def bucket(n: int, step: int = 32) -> int:
    return int(math.ceil(n / step) * step)


def to_device(b: dict, device) -> dict:
    return {k: torch.as_tensor(v).to(device) for k, v in b.items()}


def loss_fn(model: CharWriter, b: dict) -> tuple[torch.Tensor, dict]:
    style = model.style(b["ref_rows"], b["ref_len"], b["ref_char"], b["ref_ok"])[b["grp"]]
    h = model(b["rows"], model.condition(b["char"], style))           # (B, T+1, d)
    logits, mu, ls = model.mixture(h, b["kind"])
    nll = mixture_nll(logits, mu, ls, b["tgt"])
    off = (nll * b["off_ok"]).sum() / b["off_ok"].sum()
    ce = F.cross_entropy(model.pen(h).transpose(1, 2), b["pen"], reduction="none")
    pen = (ce * b["pen_ok"]).sum() / b["pen_ok"].sum()
    return off + pen, {"offset_nll": float(off), "pen_ce": float(pen)}


def val_batches(cd: D.CharData, stats: dict, c2i: dict, n_groups: int = 192, batch: int = 128,
                seed: int = 1) -> list[dict]:
    """A fixed set of val-split characters (writers never trained on), 8 style samples a writer."""
    rng = np.random.default_rng(seed)
    idx = cd.index("val")
    groups = [cd.sample_group(rng, idx, GROUP) for _ in range(n_groups)]
    groups = [([i for i in items if cd.chars[cd.char[i]] in c2i], rs) for items, rs in groups]
    per = batch // GROUP
    return [make_batch(cd, groups[k:k + per], rng, stats, c2i, augment=False) for k in range(0, len(groups), per)]


# ---- provenance -----------------------------------------------------------------------------------
def code_version() -> dict:
    """The git commit, and a hash of uncommitted changes (the tree is often dirty)."""
    def run(*a):
        try:
            return subprocess.run(["git", *a], capture_output=True, cwd=ROOT, timeout=20, check=False).stdout
        except (OSError, subprocess.SubprocessError):
            return b""
    head = run("rev-parse", "HEAD").decode().strip() or "none"
    diff = run("diff", "HEAD")
    untracked = run("ls-files", "--others", "--exclude-standard", "src").decode().split()
    h = hashlib.sha256(diff)
    for f in sorted(untracked):
        try:
            with open(os.path.join(ROOT, f), "rb") as fh:
                h.update(f.encode() + fh.read())
        except OSError:
            pass
    return {"git": head, "dirty": bool(diff.strip() or untracked), "diff_sha256": h.hexdigest()[:16]}


def rng_state(device) -> dict:
    st = {"torch": torch.get_rng_state()}
    if device.type == "mps":
        st["mps"] = torch.mps.get_rng_state()
    return st


def set_rng_state(st: dict, device) -> None:
    torch.set_rng_state(st["torch"].cpu())
    if device.type == "mps" and "mps" in st:
        torch.mps.set_rng_state(st["mps"].cpu())


def lr_at(step: int, base: float, warmup: int, total: int) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    q = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * q)))


def read_focus(arg: str) -> set[str]:
    """--focus: characters, or @file: a JSON list of them, or a CSV with "char" and "focus"
    columns (src/v2/needs.py), its rows with focus = 1."""
    if not arg.startswith("@"):
        return set(arg)
    path = arg[1:]
    if path.endswith(".csv"):
        import csv
        with open(path, newline="") as f:
            return {r["char"] for r in csv.DictReader(f) if r.get("focus") == "1"}
    with open(path) as f:
        return set(json.load(f))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--ref-layers", type=int, default=3)
    ap.add_argument("--ff", type=int, default=None, help="feed-forward width (default 4 * d)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(CKPT_DIR, "hws-v2.0"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--gen", default=None, help="the model's own filtered characters (src/v2/selftrain.py)")
    ap.add_argument("--gen-share", type=float, default=0.3, help="share of picked characters taken from --gen")
    ap.add_argument("--data", default=D.OUT_NPZ, help="the training data (src/v2/data.py --out), .json alongside")
    ap.add_argument("--init", default=None, help="start from this checkpoint's weights, vocabulary and move scaling "
                                                 "(fresh optimizer and schedule): fine-tuning")
    ap.add_argument("--focus", default="", help="characters to train far more often (or @file: a JSON list, or "
                                               "src/v2/needs.py's CSV, whose 'focus' column marks them)")
    ap.add_argument("--focus-share", type=float, default=0.0, help="share of picked characters taken from --focus")
    args = ap.parse_args()
    focus = read_focus(args.focus)
    device = torch.device(("mps" if torch.backends.mps.is_available() else "cpu") if args.device == "auto" else args.device)
    torch.manual_seed(args.seed)

    cd = D.CharData(args.data, args.data.replace(".npz", ".json"))
    tr = set(cd.writers_in("train"))
    init = None
    if args.init:
        # its vocabulary, move scaling and size; the data's other characters are left out
        from src import weights
        init = weights.load(args.init)          # a training checkpoint or a released file
        chars, stats = init["chars"], init["stats"]
        c2i = {c: i for i, c in enumerate(chars)}
        cd = D.CharData(args.data, args.data.replace(".npz", ".json"), only=set(chars))
        model = CharWriter(**init["cfg"]).to(device)
        model.load_state_dict(init["model"])
    else:
        # the vocabulary: characters some train writer can write
        chars = sorted({cd.chars[c] for (w, c) in cd.by_wc if w in tr})
        c2i = {c: i for i, c in enumerate(chars)}
        stats = offset_stats(cd)
        model = CharWriter(len(chars), d=args.d, layers=args.layers, ref_layers=args.ref_layers,
                           ff=args.ff or 4 * args.d).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    gen = None
    if args.gen:
        with open(args.gen.replace(".npz", ".json")) as f:
            gm = json.load(f)
        gen = {"file": os.path.basename(args.gen), "sha256": gm["npz_sha256"][:16], "share": args.gen_share,
               "model": gm["model"], "kept": gm["kept"]}
    settings = {"steps": args.steps, "batch": args.batch, "lr": args.lr, "warmup": args.warmup,
                "seed": args.seed, "group": GROUP, "jitter": JITTER, "refs": [REFS_MIN, D.REFS], "gen": gen, "model": model.cfg, "data": D.config_hash(cd.meta),
                "init": None if init is None else {"file": os.path.basename(args.init), "step": init["step"],
                                                   "data": init["settings"]["data"]},
                "focus": {"chars": "".join(sorted(focus)), "share": args.focus_share} if focus and args.focus_share else None}
    config = {**settings, "code": code_version(), "device": str(device),
              "train_writers": len(tr), "val_writers": len(cd.writers_in("val")), "vocab": len(chars),
              "data_manifest": cd.meta["manifest"]}
    print(f"device={device} params={model.n_params() / 1e6:.2f}M vocab={len(chars)} "
          f"train writers={len(tr)} code={config['code']}", flush=True)

    start, history = 0, []
    last = f"{args.out}-last.pt"
    if args.resume:
        ck = torch.load(last, map_location=device, weights_only=False)
        # a setting the checkpoint predates counts as its default (None)
        diff = {k: (ck["settings"].get(k), v) for k, v in settings.items() if ck["settings"].get(k) != v}
        if diff:
            raise SystemExit(f"--resume: {last} was made with other settings: {diff}")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        set_rng_state(ck["rng"], device)
        start, history, stats = ck["step"], ck["history"], ck["stats"]
        print(f"resumed from {last} at step {start}", flush=True)

    vb = [to_device(b, device) for b in val_batches(cd, stats, c2i)]
    loader = torch.utils.data.DataLoader(Batches(args.batch, stats, c2i, args.seed, start, args.gen, args.gen_share, args.data,
                                                 "".join(focus), args.focus_share), batch_size=None,
                                         num_workers=args.workers, persistent_workers=args.workers > 0,
                                         prefetch_factor=4 if args.workers else None)

    def save(path: str, step: int):
        torch.save({"model": model.state_dict(), "cfg": model.cfg, "chars": chars, "stats": stats,
                    "caps": cd.caps, "char_median": cd.meta["char_median"], "opt": opt.state_dict(),
                    "rng": rng_state(device), "step": step, "settings": settings, "config": config,
                    "history": history}, path + ".tmp")
        os.replace(path + ".tmp", path)
        with open(f"{args.out}-history.json", "w") as f:
            json.dump({"config": config, "history": history}, f, ensure_ascii=False)

    def validate() -> dict:
        model.eval()
        tot, parts = 0.0, {"offset_nll": 0.0, "pen_ce": 0.0}
        with torch.no_grad():
            for b in vb:
                loss, p = loss_fn(model, b)
                tot += float(loss)
                for k in parts:
                    parts[k] += p[k]
        model.train()
        return {"val_loss": tot / len(vb), **{"val_" + k: v / len(vb) for k, v in parts.items()}}

    model.train()
    t0, run = time.time(), []
    it = iter(loader)
    for step in range(start, args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.lr, args.warmup, args.steps)
        b = to_device(next(it), device)
        loss, parts = loss_fn(model, b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run.append((float(loss), parts["offset_nll"], parts["pen_ce"], float(gn)))
        s = step + 1
        if s % 100 == 0:
            a = np.mean(run, 0)
            run = []
            rec = {"step": s, "loss": a[0], "offset_nll": a[1], "pen_ce": a[2], "grad_norm": a[3],
                   "lr": opt.param_groups[0]["lr"], "sec": time.time() - t0}
            if s % args.val_every == 0 or s == args.steps:
                rec.update(validate())
            history.append(rec)
            print(f"step {s}: loss {a[0]:.3f} (moves {a[1]:.3f}, pen {a[2]:.3f}) |g| {a[3]:.2f}"
                  + (f"  val {rec['val_loss']:.3f} (moves {rec['val_offset_nll']:.3f}, pen {rec['val_pen_ce']:.3f})"
                     if "val_loss" in rec else "") + f"  [{time.time() - t0:.0f}s]", flush=True)
        if s % args.ckpt_every == 0:
            save(last, s)
    save(last, args.steps)
    save(f"{args.out}-final.pt", args.steps)
    print(f"done: {args.out}-final.pt [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
