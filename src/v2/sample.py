"""Sampling the 2.x character model: write characters in a writer's style.

    from src.v2.sample import get_writer
    out = get_writer().write_chars(["a", "√", "ζ"], style="trn_UJI_W01", seed=0, neatness=0.9)
    # [(strokes, info)], strokes: list of (n, 2) arrays, font units, baseline 0, y down

The style is STYLE_REFS of the writer's own samples (from the glyph bank's data), the same set
for every character of a text. A character's length is capped (src/v2/data.cap_for: its usual
length in this writer's point density, with headroom): at the cap it is ended, whatever the model
would do next. info says whether that happened.
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import torch

from src import weights
from src.glyphbank.bank import get_bank, stable_hash
from src.v2 import data as D
from src.v2.model import (
    CONTINUE,
    DOWN,
    END,
    FIRST,
    IN_DIM,
    JUMP,
    N_KINDS,
    UNIT,
    UP,
    CharWriter,
    sample_mixture,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CKPT_DIR = os.path.join(ROOT, "results", "checkpoints")
STYLE_REFS = 16
PREALLOC = True      # key/value caches allocated once per batch (model.Block), not grown per step
BIAS = 2.0              # mixture bias at neatness 1 (Graves 2013); neatness 0 samples as trained
PEN_TEMP = (1.0, 0.7)   # pen-state temperature at neatness 0 and 1


def is_quantized_copy(path: str) -> bool:
    """A smaller copy src/quantize.py wrote (hws-v2.4-medium-int8-final.safetensors, ...)."""
    return re.search(r"-int\d+-(final|last)\.", os.path.basename(path)) is not None


def latest_checkpoint() -> str:
    """The newest v2 final checkpoint by version number (not by string order): a training
    checkpoint (.pt) or a released one (.safetensors); of one version, the full-precision model
    before its quantized copies."""
    def ver(p):
        return tuple(int(x) for x in re.match(r"hws-v([\d.]+)", os.path.basename(p)).group(1).strip(".").split("."))
    cks = glob.glob(os.path.join(CKPT_DIR, "hws-v2.*-final.pt")) + \
        glob.glob(os.path.join(CKPT_DIR, "hws-v2.*-final.safetensors"))
    if not cks:
        raise FileNotFoundError("no v2 checkpoint (results/checkpoints/hws-v2.*-final.pt or .safetensors); "
                                "download one (README) or train one with src.v2.train")
    return max(cks, key=lambda p: (ver(p), not is_quantized_copy(p), p.endswith(".pt"), "large" in os.path.basename(p)))


class V2Writer:
    def __init__(self, checkpoint: str | None = None, device: str = "cpu", data: str | None = None):
        """data: a 2.x training data file (src/v2/data.py --out) whose writers that the glyph bank
        doesn't have (src/v2/extra.py: PluColl, Omniglot) can be styles too."""
        self.path = checkpoint or latest_checkpoint()
        self.data = data
        self._cd = None
        ck = weights.load(self.path)
        self.device = torch.device(device)
        self.model = CharWriter(**ck["cfg"]).to(self.device)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.chars = ck["chars"]
        self.c2i = {c: i for i, c in enumerate(self.chars)}
        self.stats = ck["stats"]
        self.caps, self.char_median = ck["caps"], ck["char_median"]
        self.version = re.sub(r"-(final|last)\.(pt|safetensors)$", "", os.path.basename(self.path))
        self.bank = get_bank()
        self._styles: dict = {}

    def can_write(self, ch: str) -> bool:
        return ch in self.c2i

    # ---- style --------------------------------------------------------------------------------
    def _own_samples(self, writer: str) -> list[tuple[str, list[np.ndarray]]]:
        """(char, strokes) of every own sample of the writer: the glyph bank's, or else the
        data file's (writers from other sources)."""
        bank = self.bank
        own = sorted(i for (w, c), idxs in bank.index.items() if w == writer for i in idxs)
        out = []
        for i in own:
            n = bank.meta[i]["n_points"]
            p, s = bank.pts[i, :n].astype(np.float64), bank.stroke_ids[i, :n]
            out.append((bank.meta[i]["char"], [p[s == k] for k in range(int(s.max()) + 1) if (s == k).any()]))
        if not out and self.data:
            if self._cd is None:
                self._cd = D.CharData(self.data, self.data.replace(".npz", ".json"))
            cd = self._cd
            if writer in cd.writers:
                w = cd.writers.index(writer)
                idx = sorted(i for (ww, _c), ii in cd.by_wc.items() if ww == w for i in ii if cd.own[i])
                out = [(cd.chars[cd.char[i]], cd.strokes(i)) for i in idx]
        return out

    def style(self, writer: str, seed: int = 0):
        """(style vector (1, d), point density) for a writer of the glyph bank's data (or of the
        data file given to the writer)."""
        key = (writer, seed)
        if key not in self._styles:
            own = self._own_samples(writer)
            if not own:
                raise KeyError(f"unknown style {writer!r}")
            density = D.density_of([(c, sum(len(q) for q in S)) for c, S in own], self.char_median)
            rng = np.random.default_rng([seed, stable_hash(writer, "v2-style")])
            pick = [own[j] for j in rng.choice(len(own), size=min(STYLE_REFS, len(own)), replace=False)]
            rows, chars = [], []
            for c, S in pick:
                x0 = min(q[:, 0].min() for q in S)
                rows.append(D.ref_rows([q - np.array([x0, 0.0]) for q in S]))
                chars.append(self.c2i.get(c, 0))
            L = max(len(r) for r in rows)
            rr = np.zeros((1, len(rows), L, 3), np.float32)
            for k, r in enumerate(rows):
                rr[0, k, :len(r)] = r

            def t(a, dt=None):
                return torch.as_tensor(np.asarray(a, dtype=dt)).to(self.device)
            with torch.no_grad():
                st = self.model.style(t(rr), t([[len(r) for r in rows]], np.int64), t([chars], np.int64),
                                      t([[True] * len(rows)]))
            self._styles[key] = (st, density)
        return self._styles[key]

    # ---- writing ------------------------------------------------------------------------------
    @torch.no_grad()
    def write_chars(self, chars: list[str], style: str, seed: int = 0, neatness: float = 0.7,
                    tag: str = "") -> list[tuple[list[np.ndarray], dict]]:
        """Write each character once (all at once, as a batch). Deterministic for the same
        arguments. Returns [(strokes, {"points", "capped"})]."""
        if not chars:
            return []
        self._check(chars)
        sv, density = self.style(style, seed)
        gen = torch.Generator(device="cpu").manual_seed(stable_hash(style, seed, tag, "".join(chars), neatness) & 0x7FFFFFFF)
        caps = torch.tensor([D.cap_for(self.caps, c, density) for c in chars])
        return self._generate(chars, sv.expand(len(chars), -1), caps, gen, neatness)

    @torch.no_grad()
    def write_many(self, items: list[tuple[str, str]], seed: int = 0, neatness: float = 0.7,
                   tag: str = "") -> list[tuple[list[np.ndarray], dict]]:
        """Write (character, style) pairs, several writers' together, all at once as one batch
        (src/v2/selftrain.py: on a GPU a batch of a few writers' characters costs little more than
        one writer's). Deterministic for the same arguments."""
        if not items:
            return []
        self._check([c for c, _ in items])
        styles = {w: self.style(w, seed) for w in dict.fromkeys(w for _, w in items)}
        sv = torch.cat([styles[w][0] for _, w in items], 0)
        caps = torch.tensor([D.cap_for(self.caps, c, styles[w][1]) for c, w in items])
        gen = torch.Generator(device="cpu").manual_seed(
            stable_hash(seed, tag, "".join(c + w for c, w in items), neatness) & 0x7FFFFFFF)
        return self._generate([c for c, _ in items], sv, caps, gen, neatness)

    def _check(self, chars):
        missing = [c for c in chars if c not in self.c2i]
        if missing:
            raise KeyError(f"the v2 model can't write {''.join(dict.fromkeys(missing))!r}")

    def _generate(self, chars: list[str], sv, caps, gen, neatness: float) -> list[tuple[list[np.ndarray], dict]]:
        """chars with style vectors sv (B, d) and length caps (B,), sampled with gen."""
        B = len(chars)
        dev = self.device
        cond = self.model.condition(torch.tensor([self.c2i[c] for c in chars], device=dev), sv)
        mean = torch.tensor(self.stats["mean"], dtype=torch.float32)
        std = torch.tensor(self.stats["std"], dtype=torch.float32)
        bias = BIAS * neatness
        pen_temp = PEN_TEMP[0] + (PEN_TEMP[1] - PEN_TEMP[0]) * neatness
        caches = [{"size": int(caps.max()) + 2} for _ in self.model.blocks] if PREALLOC else [{} for _ in self.model.blocks]
        row = torch.zeros(B, 1, IN_DIM)
        row[:, 0, IN_DIM - 1] = 1.0
        pos = torch.zeros(B, 2)
        n = torch.zeros(B, dtype=torch.long)
        done = torch.zeros(B, dtype=torch.bool)
        capped = torch.zeros(B, dtype=torch.bool)
        kind = torch.full((B,), FIRST, dtype=torch.long)
        pts = [[] for _ in range(B)]
        kinds = [[] for _ in range(B)]
        for t in range(int(caps.max()) + 1):
            h = self.model.step(row.to(dev), cond, caches, t).float().cpu()
            if t > 0:
                p = torch.softmax(self.model.pen(h.to(dev)).float().cpu() / pen_temp, -1)
                state = torch.multinomial(p, 1, generator=gen).squeeze(-1)
                at_cap = (n >= caps) & ~done
                capped |= at_cap & (state != END)
                done |= (state == END) | at_cap
                kind = torch.where(state == UP, JUMP, DOWN)
            if bool(done.all()):
                break
            logits, mu, ls = (a.float().cpu() for a in self.model.mixture(h.to(dev), kind.to(dev)))
            z = sample_mixture(logits, mu, ls, bias, gen)
            move = z * std[kind] + mean[kind]
            pos = pos + move
            for b in torch.nonzero(~done).flatten().tolist():
                pts[b].append(pos[b].numpy().copy())
                kinds[b].append(int(kind[b]))
            n = n + (~done).long()
            row = torch.zeros(B, 1, IN_DIM)
            row[:, 0, 0:2] = z
            row[:, 0, 2:2 + N_KINDS] = torch.nn.functional.one_hot(kind, N_KINDS).float()
            row[:, 0, 5:7] = pos / UNIT
        out = []
        for b in range(B):
            P = np.array(pts[b], float).reshape(-1, 2)
            S = D.decode(P, np.array(kinds[b]))
            if S:
                x0 = min(s[:, 0].min() for s in S)
                S = [s - np.array([x0, 0.0]) for s in S]
            out.append((S, {"points": len(P), "capped": bool(capped[b]), "cap": int(caps[b])}))
        return out


_WRITERS: dict = {}


def get_writer(checkpoint: str | None = None, device: str = "cpu") -> V2Writer:
    key = (checkpoint, device)
    if key not in _WRITERS:
        _WRITERS[key] = V2Writer(checkpoint, device)
    return _WRITERS[key]


__all__ = ["CONTINUE", "END", "UP", "V2Writer", "get_writer", "latest_checkpoint"]
