"""The 2.x model: writes one character's pen path, in the style of a few samples.

* Style encoder: each style sample (a few of the writer's own characters, src/v2/data.py) is
  read by a small Transformer; the samples' mean is the style vector. Nothing is learned per
  writer, so a writer it never saw can be written from their samples.
* Writer: a causal Transformer over the character's points. Every position is told the
  character and the style (added to its input). Each input row is the last move (scaled for its
  kind), its kind (first point / pen-down step / jump to a new stroke), and where the pen is.
* Outputs per position: whether the pen goes on, lifts to start another stroke, or the
  character is done (pen state); and a 20-component Gaussian mixture for the next move, told
  which kind of move it is (moves differ ~10x in size by kind).

Timing is not modelled: layout times strokes with the glyph bank's speed model, as the bank
does for the UJI samples, which have no timing of their own.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

CONTINUE, UP, END = 0, 1, 2          # pen state after a point: next point continues / new stroke / none
FIRST, DOWN, JUMP = 0, 1, 2          # kind of a move: first point (from the origin), pen-down, jump
N_KINDS = 3
IN_DIM = 8                           # dx, dy (scaled for the kind), kind one-hot (3), x, y, is-start
UNIT = 700.0                         # font units per cap height
LOG_SIGMA_MIN = -4.0                 # moves are scaled to unit size per kind: ~0.5 font units for a pen-down step


class Block(nn.Module):
    """Pre-norm Transformer block with an optional key/value cache (one new position at a time)."""

    def __init__(self, d: int, heads: int, ff: int, dropout: float):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)
        self.p = dropout

    def forward(self, x, causal: bool = True, mask=None, cache: dict | None = None):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        if cache is not None:
            if "size" in cache:
                # preallocated (cache["size"] positions): written in place, no copy of the past per step
                if "k" not in cache:
                    shape = (B, self.h, cache["size"], self.dh)
                    cache["k"], cache["v"], cache["n"] = k.new_zeros(shape), v.new_zeros(shape), 0
                n = cache["n"]
                cache["k"][:, :, n:n + T], cache["v"][:, :, n:n + T] = k, v
                cache["n"] = n + T
                k, v = cache["k"][:, :, :n + T], cache["v"][:, :, :n + T]
            else:
                if "k" in cache:
                    k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
                cache["k"], cache["v"] = k, v
            causal = causal and T > 1
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal and mask is None,
                                           dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.mlp(self.ln2(x)))


class CharWriter(nn.Module):
    def __init__(self, n_chars: int, d: int = 256, heads: int = 8, layers: int = 6, ff: int = 1024,
                 ref_layers: int = 3, n_mix: int = 20, max_len: int = 258, ref_len: int = 96,
                 dropout: float = 0.1):
        super().__init__()
        self.cfg = {"n_chars": n_chars, "d": d, "heads": heads, "layers": layers, "ff": ff,
                    "ref_layers": ref_layers, "n_mix": n_mix, "max_len": max_len, "ref_len": ref_len,
                    "dropout": dropout}
        self.n_mix = n_mix
        self.char_emb = nn.Embedding(n_chars, d)
        # style encoder
        self.ref_in = nn.Linear(3, d)
        self.ref_pos = nn.Embedding(ref_len, d)
        self.ref_blocks = nn.ModuleList([Block(d, heads, ff, dropout) for _ in range(ref_layers)])
        self.ref_norm = nn.LayerNorm(d)
        self.style_out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        # writer
        self.in_proj = nn.Linear(IN_DIM, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([Block(d, heads, ff, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.pen = nn.Linear(d, 3)
        self.mix = nn.Linear(d + N_KINDS, n_mix * 5)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # ---- style ------------------------------------------------------------------------------
    def style(self, ref_rows, ref_len, ref_char, ref_valid):
        """ref_rows (B, K, L, 3), ref_len (B, K), ref_char (B, K), ref_valid (B, K) -> (B, d)."""
        B, K, L, _ = ref_rows.shape
        x = self.ref_in(ref_rows.view(B * K, L, 3)) + self.ref_pos.weight[:L].unsqueeze(0)
        x = x + self.char_emb(ref_char.view(B * K)).unsqueeze(1)
        keep = torch.arange(L, device=x.device).unsqueeze(0) < ref_len.view(B * K, 1).clamp(min=1)
        mask = keep.view(B * K, 1, 1, L)
        for b in self.ref_blocks:
            x = b(x, causal=False, mask=mask)
        x = self.ref_norm(x)
        kf = keep.unsqueeze(-1).to(x.dtype)
        pooled = ((x * kf).sum(1) / kf.sum(1)).view(B, K, -1)
        vf = ref_valid.unsqueeze(-1).to(x.dtype)
        return self.style_out((pooled * vf).sum(1) / vf.sum(1).clamp(min=1.0))

    def condition(self, char, style):
        return self.char_emb(char) + style

    # ---- writing ----------------------------------------------------------------------------
    def forward(self, rows, cond):
        """rows (B, T, IN_DIM), cond (B, d) -> hidden states (B, T, d), causal."""
        T = rows.shape[1]
        x = self.in_proj(rows) + self.pos.weight[:T].unsqueeze(0) + cond.unsqueeze(1)
        for b in self.blocks:
            x = b(x, causal=True)
        return self.norm(x)

    def step(self, row, cond, caches: list[dict], t: int):
        """One new position (B, 1, IN_DIM) -> (B, d), using and extending the caches."""
        x = self.in_proj(row) + self.pos.weight[t:t + 1].unsqueeze(0) + cond.unsqueeze(1)
        for b, c in zip(self.blocks, caches):
            x = b(x, causal=True, cache=c)
        return self.norm(x)[:, 0]

    def mixture(self, h, kind):
        """(logits (..., K), mu (..., K, 2), log_sigma (..., K, 2)) for a move of this kind."""
        z = self.mix(torch.cat([h, F.one_hot(kind, N_KINDS).to(h.dtype)], -1))
        shape = h.shape[:-1]
        logits, rest = z[..., :self.n_mix], z[..., self.n_mix:].view(*shape, self.n_mix, 4)
        # a floor on the width: tablet coordinates sit on a grid, and a mixture can otherwise
        # shrink a component onto grid points for unbounded likelihood (and exploding gradients)
        return logits, rest[..., :2], rest[..., 2:].clamp(LOG_SIGMA_MIN, 4.0)


def mixture_nll(logits, mu, log_sigma, target):
    """Negative log-likelihood of target (..., 2) under a diagonal 2-D Gaussian mixture."""
    z = (target.unsqueeze(-2) - mu) * torch.exp(-log_sigma)
    ll = -0.5 * (z ** 2).sum(-1) - log_sigma.sum(-1) - math.log(2 * math.pi)
    return -torch.logsumexp(F.log_softmax(logits, -1) + ll, -1)


def sample_mixture(logits, mu, log_sigma, bias: float, gen: torch.Generator | None = None):
    """One move per row (B, 2). bias >= 0 makes it neater (Graves 2013): the likeliest components
    get more weight and every component narrows."""
    w = F.softmax(logits * (1.0 + bias), -1)
    k = torch.multinomial(w, 1, generator=gen).squeeze(-1)
    i = torch.arange(len(k), device=k.device)
    eps = torch.randn(mu[i, k].shape, generator=gen, device=mu.device)
    return mu[i, k] + torch.exp(log_sigma[i, k] - bias) * eps
