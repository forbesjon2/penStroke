"""Character recognizer: the judge of what a writer (the model, the glyph bank) wrote.

MNIST-style: a character's strokes are drawn into a 40x40 image and a small CNN names it.
The image frame is fixed to the writer's baseline and cap height (digit height) rather than
stretched to the ink, so size and height count: o and O, 2 ² ₂, . and · stay apart.

Trained on every writer of the train split: their real samples (UJI, Pendigits) and the
characters the glyph bank builds from their strokes (src/glyphbank/symbols.py), several
jittered copies each. Checked on the val-split writers, whom it never sees.

    python -m src.eval.recognizer --device mps   # build data, train, save results/checkpoints/recognizer.pt

Two designs. The judge (Net, recognizer.pt) grades checkpoints. Data a model learns from is
filtered by another network (NetLoss: another design, another seed), since a network a model is
filtered or trained against is one it can learn to fool, and what fools one is less likely to
fool the other: so the judge stays an independent grader. The broad reader's filter twin
(src/v2/reader.py --role filter) is that design, on more data.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CKPT = os.path.join(ROOT, "results", "checkpoints", "recognizer.pt")
# A second reader that knows more than one way to write each symbol (src/v2/reader.py); the
# legibility harness adds its score where it exists.
BROAD_CKPT = os.path.join(ROOT, "results", "checkpoints", "reader-broad.pt")

IMG = 40
TOP, BOTTOM = -1.35, 0.55        # frame, in cap heights (y down, baseline 0)
SPAN = BOTTOM - TOP              # the frame is SPAN cap heights wide as well

# Characters that are the same shape by design or by nature: "lenient" accuracy counts a
# confusion inside one of these as right. (Greek capitals that look Latin are written with
# the writer's Latin letter, so no judge could tell them apart.)
LOOKALIKES = ["0OoΟο○", "1lI|∣Ι", "cC", "sS", "uU∪", "vVν∨", "wW", "xX×Χχ", "zZΖ", "pPΡρ",
              "kKΚκ", "-−–‒⁃", "—―", "'’′ʼ", ",‚", ".·⋅∙", "\"”″", "AΑ", "BΒ", "EΕ", "HΗ",
              "MΜ", "NΝ", "TΤ", "YΥ", "εϵ", "φϕ", "ΔΔ∆", "ΣΣ∑", "ΠΠ∏", "∩∧", "µμ", "βß", "θΘ",
              "/∕", "\\∖", "‖∥", "~∼", "°˚"]


def lenient_group(c: str) -> str:
    for g in LOOKALIKES:
        if c in g:
            return g
    return c


def rasterise(strokes, cap: float, img: int = IMG) -> np.ndarray:
    """Strokes ((n, 2) arrays in font units, baseline y=0, y down) -> (img, img) float32 in [0, 1].

    Round joins and ends (a disc at every point): the image depends on the pen path only, not on
    how densely it is sampled. With plain wide lines, sparse points leave notches at the corners,
    and the first judge learned that texture as a cue (real samples were sparse, built symbols
    dense): it read built symbols at 65% once they were resampled at the writers' spacing."""
    pts = np.concatenate([np.asarray(s, float)[:, :2] for s in strokes])
    k0 = 2 * img / (SPAN * cap)                             # px per unit, drawn at 2x then reduced
    base = -TOP * cap * k0                                  # the baseline's row
    x0, x1 = pts[:, 0].min(), pts[:, 0].max()
    k = min(k0, (2 * img - 6) / max(x1 - x0, 1e-6))         # too wide for the frame: shrink about the baseline
    cx = (x0 + x1) / 2
    im = Image.new("L", (2 * img, 2 * img), 0)
    d = ImageDraw.Draw(im)
    for s in strokes:
        s = np.asarray(s, float)[:, :2]
        q = [((x - cx) * k + img, base + y * k) for x, y in s]
        if len(q) > 1:
            d.line(q, fill=255, width=3)
        for u, v in q:
            d.ellipse([u - 1.5, v - 1.5, u + 1.5, v + 1.5], fill=255)
    im = im.resize((img, img), Image.BOX)
    return np.asarray(im, dtype=np.float32) / 255.0


class Net(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()

        def block(i, o):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]
        self.f = nn.Sequential(*block(1, 24), *block(24, 24), nn.MaxPool2d(2),
                               *block(24, 48), *block(48, 48), nn.MaxPool2d(2),
                               *block(48, 96), nn.MaxPool2d(2), nn.Flatten(), nn.Dropout(0.3),
                               nn.Linear(96 * 5 * 5, 256), nn.ReLU(), nn.Dropout(0.3),
                               nn.Linear(256, n_classes))

    def forward(self, x):
        return self.f(x)


class NetLoss(nn.Module):
    """The filters' design: unlike the judge's Net, 5x5 first layer, group norm (the same in
    training and use), GELU, average pooling."""

    def __init__(self, n_classes: int):
        super().__init__()

        def block(i, o, k=3):
            return [nn.Conv2d(i, o, k, padding=k // 2), nn.GroupNorm(8, o), nn.GELU()]
        self.f = nn.Sequential(*block(1, 32, 5), *block(32, 32), nn.AvgPool2d(2),
                               *block(32, 64), *block(64, 64), nn.AvgPool2d(2),
                               *block(64, 128), nn.AvgPool2d(2), nn.Flatten(), nn.Dropout(0.3),
                               nn.Linear(128 * 5 * 5, 384), nn.GELU(), nn.Dropout(0.3),
                               nn.Linear(384, n_classes))

    def forward(self, x):
        return self.f(x)


NETS = {"judge": Net, "loss": NetLoss}


# ---- data ---------------------------------------------------------------------------------------
_BANK = None


def _init_worker():
    global _BANK
    from src.glyphbank.bank import GlyphBank
    _BANK = GlyphBank()


def _writer_images(args):
    """All images for one writer: (images uint8, class chars). copies: jittered copies per character."""
    writer, chars, copies = args
    bank = _BANK
    cap = bank.style_metrics(writer).cap_height
    own = {ch for (w, ch) in bank.index if w == writer}
    imgs, labels = [], []
    for c in chars:
        n = copies
        if c in own:
            n = max(copies, len(bank.index[(writer, c)]))    # every repetition at least once
        for j in range(n):
            try:
                p, sids, _ = bank._char_strokes(writer, c, j, 1000 + 7 * j, float(0.3 + 0.6 * ((j * 0.37) % 1)), 0.0, 1.0)
            except KeyError:
                continue
            S = [p[sids == s] for s in range(int(sids.max()) + 1) if (sids == s).any()]
            imgs.append((rasterise(S, cap) * 255).astype(np.uint8))
            labels.append(c)
    return writer, np.array(imgs), labels


def build_data(classes: list[str], copies: int = 4, workers: int = 6):
    from src import charset as cs
    from src.glyphbank.bank import GlyphBank
    bank = GlyphBank()
    split = {}
    for m in bank.meta:
        split[m["writer"]] = m["split"]
    jobs = []
    for w in bank.writers:
        pools = cs.writer_pools(bank, w)
        chars = [c for g in pools.values() for c in g if c in set(classes)]
        jobs.append((w, chars, copies if split[w] == "train" else 1))
    out = {"train": ([], []), "val": ([], []), "test": ([], [])}
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
        for w, X, y in pool.imap_unordered(_writer_images, jobs):
            if len(X):
                out[split[w]][0].append(X)
                out[split[w]][1].extend(y)
    c2i = {c: i for i, c in enumerate(classes)}
    return {k: (np.concatenate(X), np.array([c2i[c] for c in y])) for k, (X, y) in out.items() if X}


def train(classes, data, epochs: int = 8, device: str = "cpu", batch: int = 256,
          variant: str = "judge", seed: int = 0):
    torch.manual_seed(seed)
    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    net = NETS[variant](len(classes)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * (len(Xtr) // batch + 1))
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        net.train()
        order = rng.permutation(len(Xtr))
        t0, tot = time.time(), 0.0
        for i in range(0, len(order), batch):
            idx = order[i: i + batch]
            x = torch.from_numpy(Xtr[idx]).float().div(255).unsqueeze(1).to(device)
            # small shifts: where in the frame a character lands varies a little
            dx, dy = rng.integers(-2, 3, 2)
            x = torch.roll(x, shifts=(int(dy), int(dx)), dims=(2, 3))
            if variant == "loss" and rng.random() < 0.5:
                # drawn a little softer or bolder (made for a soft renderer that drew close to
                # rasterise, not exactly like it; kept so the filter twin rebuilds as it was)
                x = nn.functional.avg_pool2d(x, 3, 1, 1) * float(rng.uniform(1.0, 1.6))
                x = x.clamp(0, 1)
            y = torch.from_numpy(ytr[idx]).to(device)
            loss = nn.functional.cross_entropy(net(x), y, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(idx)
        acc = accuracy(net, Xva, yva, device)
        print(f"epoch {ep + 1}: loss {tot / len(Xtr):.3f}, held-out writers {acc:.1%} ({time.time() - t0:.0f}s)", flush=True)
    return net


@torch.no_grad()
def predict(net, X, device="cpu", batch: int = 1024) -> np.ndarray:
    net.eval()
    out = []
    for i in range(0, len(X), batch):
        x = torch.from_numpy(X[i: i + batch]).float().div(255).unsqueeze(1).to(device)
        out.append(net(x).argmax(1).cpu().numpy())
    return np.concatenate(out)


def accuracy(net, X, y, device="cpu") -> float:
    return float((predict(net, X, device) == y).mean())


class Recognizer:
    """Load the trained judge: recognize(strokes, cap) -> predicted character."""

    def __init__(self, path: str = CKPT, device: str = "cpu"):
        from src import weights
        ck = weights.load(path, device)
        self.classes = ck["classes"]
        self.net = NETS[ck.get("variant", "judge")](len(self.classes)).to(device)
        self.net.load_state_dict(ck["model"])
        self.net.eval()
        self.device = device

    def images(self, items) -> np.ndarray:
        """items: [(strokes, cap)] -> uint8 images."""
        return np.stack([(rasterise(S, cap) * 255).astype(np.uint8) for S, cap in items])

    def recognize(self, items) -> list[str]:
        return [self.classes[i] for i in predict(self.net, self.images(items), self.device)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--copies", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    path = CKPT
    torch.set_num_threads(args.threads)
    from src import charset as cs
    classes = cs.all_chars()
    t0 = time.time()
    data = build_data(classes, copies=args.copies)
    # keep only classes some train writer has
    print({k: len(v[0]) for k, v in data.items()}, f"images in {time.time() - t0:.0f}s", flush=True)
    net = train(classes, data, epochs=args.epochs, device=args.device, variant="judge", seed=0)
    Xte, yte = data["test"]
    p = predict(net, Xte, args.device)
    strict = float((p == yte).mean())
    lenient = float(np.mean([lenient_group(classes[a]) == lenient_group(classes[b]) for a, b in zip(p, yte)]))
    print(f"test writers: strict {strict:.1%}, lenient {lenient:.1%} ({len(yte)} images)")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"model": net.state_dict(), "classes": classes, "img": IMG, "frame": [TOP, BOTTOM],
                "variant": "judge", "test_strict": strict, "test_lenient": lenient}, path)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
