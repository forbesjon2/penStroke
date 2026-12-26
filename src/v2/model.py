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
from dataclasses import asdict, dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

PEN_CONTINUES, PEN_LIFTS, PEN_ENDS = 0, 1, 2    # pen state after a point: next point continues / new stroke / none
MOVE_FIRST, MOVE_DOWN, MOVE_JUMP = 0, 1, 2      # kind of a move: first point (from the origin), pen-down, jump
MOVE_KIND_COUNT = 3
INPUT_WIDTH = 8                    # dx, dy (scaled for the kind), kind one-hot (3), x, y, is-start
FONT_UNITS_PER_CAP = 700.0
LOG_SIGMA_MIN = -4.0               # moves are scaled to unit size per kind: ~0.5 font units for a pen-down step

# ModelConfig field -> its key in the "cfg" dict stored in every checkpoint
STORED_CONFIG_KEYS = {"char_count": "n_chars", "width": "d", "head_count": "heads", "layer_count": "layers",
                      "feed_forward_width": "ff", "style_layer_count": "ref_layers", "mixture_count": "n_mix",
                      "max_length": "max_len", "style_sample_length": "ref_len", "dropout": "dropout"}


@dataclass(frozen=True)
class ModelConfig:
    char_count: int
    width: int = 256
    head_count: int = 8
    layer_count: int = 6
    feed_forward_width: int = 1024
    style_layer_count: int = 3
    mixture_count: int = 20
    max_length: int = 258
    style_sample_length: int = 96
    dropout: float = 0.1

    @classmethod
    def from_stored(cls, stored: dict) -> ModelConfig:
        return cls(**{field: stored[key] for field, key in STORED_CONFIG_KEYS.items() if key in stored})

    def to_stored(self) -> dict:
        return {STORED_CONFIG_KEYS[field]: value for field, value in asdict(self).items()}


class StyleSamples(NamedTuple):
    """A batch of style samples: rows (B, K, L, 3), lengths (B, K), chars (B, K), is_valid (B, K)."""
    rows: torch.Tensor
    lengths: torch.Tensor
    chars: torch.Tensor
    is_valid: torch.Tensor


class Mixture(NamedTuple):
    """A Gaussian mixture over the next move: logits (..., K), means (..., K, 2), log_sigmas (..., K, 2)."""
    logits: torch.Tensor
    means: torch.Tensor
    log_sigmas: torch.Tensor


@dataclass
class DecodeCache:
    """Each writer block's key/value cache while writing one position at a time, and the next
    position. With a size, the caches are preallocated and written in place."""
    layers: list[dict]
    position: int = 0


# The submodule names (ln1, qkv, char_emb, ref_in, ...) are the parameter names stored in the
# checkpoint files, so they stay as they are.
class Block(nn.Module):
    """Pre-norm Transformer block; forward_cached takes one new position at a time."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        width = config.width
        self.head_count, self.head_size = config.head_count, width // config.head_count
        self.ln1, self.ln2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.proj = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, config.feed_forward_width), nn.GELU(),
                                 nn.Linear(config.feed_forward_width, width))
        self.drop = nn.Dropout(config.dropout)
        self.dropout_rate = config.dropout

    def forward(self, inputs, key_mask=None):
        """Causal self-attention, or, given a key mask, attention over the unmasked positions."""
        queries, keys, values = self._project(inputs)
        return self._finish(inputs, self._attend((queries, keys, values), key_mask, is_causal=key_mask is None))

    def forward_cached(self, inputs, cache: dict):
        """Causal self-attention over the cached positions and the new ones, which it caches."""
        queries, keys, values = self._project(inputs)
        keys, values = extend_cache(cache, keys, values)
        return self._finish(inputs, self._attend((queries, keys, values), None, is_causal=inputs.shape[1] > 1))

    def _project(self, inputs):
        batch_size, length, _ = inputs.shape
        projected = self.qkv(self.ln1(inputs)).view(batch_size, length, 3, self.head_count, self.head_size)
        return projected.permute(2, 0, 3, 1, 4)

    def _attend(self, queries_keys_values, key_mask, is_causal: bool):
        queries, keys, values = queries_keys_values
        return F.scaled_dot_product_attention(queries, keys, values, attn_mask=key_mask, is_causal=is_causal,
                                              dropout_p=self.dropout_rate if self.training else 0.0)

    def _finish(self, inputs, attended):
        batch_size, length, width = inputs.shape
        hidden = inputs + self.drop(self.proj(attended.transpose(1, 2).reshape(batch_size, length, width)))
        return hidden + self.drop(self.mlp(self.ln2(hidden)))


def extend_cache(cache: dict, keys, values):
    """Add the new positions' keys and values to the cache; returns all cached so far."""
    if "size" in cache:
        # preallocated (cache["size"] positions): written in place, no copy of the past per step
        if "k" not in cache:
            batch_size, head_count, _, head_size = keys.shape
            shape = (batch_size, head_count, cache["size"], head_size)
            cache["k"], cache["v"], cache["n"] = keys.new_zeros(shape), values.new_zeros(shape), 0
        start, end = cache["n"], cache["n"] + keys.shape[2]
        cache["k"][:, :, start:end], cache["v"][:, :, start:end] = keys, values
        cache["n"] = end
        return cache["k"][:, :, :end], cache["v"][:, :, :end]
    if "k" in cache:
        keys, values = torch.cat([cache["k"], keys], 2), torch.cat([cache["v"], values], 2)
    cache["k"], cache["v"] = keys, values
    return keys, values


class CharWriter(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        width = config.width
        self.char_emb = nn.Embedding(config.char_count, width)
        # style encoder
        self.ref_in = nn.Linear(3, width)
        self.ref_pos = nn.Embedding(config.style_sample_length, width)
        self.ref_blocks = nn.ModuleList([Block(config) for _ in range(config.style_layer_count)])
        self.ref_norm = nn.LayerNorm(width)
        self.style_out = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        # writer
        self.in_proj = nn.Linear(INPUT_WIDTH, width)
        self.pos = nn.Embedding(config.max_length, width)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.layer_count)])
        self.norm = nn.LayerNorm(width)
        self.pen = nn.Linear(width, 3)
        self.mix = nn.Linear(width + MOVE_KIND_COUNT, config.mixture_count * 5)

    @classmethod
    def from_checkpoint(cls, checkpoint: dict, device: str = "cpu") -> CharWriter:
        """The model a checkpoint dict (src/weights.load_checkpoint) holds, weights loaded."""
        model = cls(ModelConfig.from_stored(checkpoint["cfg"])).to(device)
        model.load_state_dict(checkpoint["model"])
        return model

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    # ---- style ------------------------------------------------------------------------------
    def encode_style(self, samples: StyleSamples):
        """The style vector (B, d) of each batch row's samples: the mean of the valid ones."""
        batch_size, sample_count, length, _ = samples.rows.shape
        flat_count = batch_size * sample_count
        hidden = self.ref_in(samples.rows.view(flat_count, length, 3)) + self.ref_pos.weight[:length].unsqueeze(0)
        hidden = hidden + self.char_emb(samples.chars.view(flat_count)).unsqueeze(1)
        is_kept = torch.arange(length, device=hidden.device).unsqueeze(0) < samples.lengths.view(flat_count, 1).clamp(min=1)
        key_mask = is_kept.view(flat_count, 1, 1, length)
        for block in self.ref_blocks:
            hidden = block(hidden, key_mask=key_mask)
        hidden = self.ref_norm(hidden)
        point_weights = is_kept.unsqueeze(-1).to(hidden.dtype)
        pooled = ((hidden * point_weights).sum(1) / point_weights.sum(1)).view(batch_size, sample_count, -1)
        sample_weights = samples.is_valid.unsqueeze(-1).to(hidden.dtype)
        return self.style_out((pooled * sample_weights).sum(1) / sample_weights.sum(1).clamp(min=1.0))

    def make_condition(self, chars, style):
        """What every position is told: the character and the style, (B, d)."""
        return self.char_emb(chars) + style

    # ---- writing ----------------------------------------------------------------------------
    def forward(self, rows, condition):
        """rows (B, T, INPUT_WIDTH), condition (B, d) -> hidden states (B, T, d), causal."""
        length = rows.shape[1]
        hidden = self.in_proj(rows) + self.pos.weight[:length].unsqueeze(0) + condition.unsqueeze(1)
        for block in self.blocks:
            hidden = block(hidden)
        return self.norm(hidden)

    def make_decode_cache(self, size: int | None = None) -> DecodeCache:
        """An empty cache for step(); with a size, preallocated for that many positions."""
        return DecodeCache([{"size": size} if size else {} for _ in self.blocks])

    def step(self, row, condition, cache: DecodeCache):
        """One new position (B, 1, INPUT_WIDTH) -> (B, d), using and extending the cache."""
        position = cache.position
        hidden = self.in_proj(row) + self.pos.weight[position:position + 1].unsqueeze(0) + condition.unsqueeze(1)
        for block, layer_cache in zip(self.blocks, cache.layers):
            hidden = block.forward_cached(hidden, layer_cache)
        cache.position = position + row.shape[1]
        return self.norm(hidden)[:, 0]

    def predict_mixture(self, hidden, kinds) -> Mixture:
        """The mixture over the next move, for a move of this kind."""
        outputs = self.mix(torch.cat([hidden, F.one_hot(kinds, MOVE_KIND_COUNT).to(hidden.dtype)], -1))
        mixture_count = self.config.mixture_count
        shape = hidden.shape[:-1]
        logits, rest = outputs[..., :mixture_count], outputs[..., mixture_count:].view(*shape, mixture_count, 4)
        # a floor on the width: tablet coordinates sit on a grid, and a mixture can otherwise
        # shrink a component onto grid points for unbounded likelihood (and exploding gradients)
        return Mixture(logits, rest[..., :2], rest[..., 2:].clamp(LOG_SIGMA_MIN, 4.0))


def compute_mixture_loss(mixture: Mixture, targets):
    """Negative log-likelihood of targets (..., 2) under a diagonal 2-D Gaussian mixture."""
    standardized = (targets.unsqueeze(-2) - mixture.means) * torch.exp(-mixture.log_sigmas)
    log_likelihoods = -0.5 * (standardized ** 2).sum(-1) - mixture.log_sigmas.sum(-1) - math.log(2 * math.pi)
    return -torch.logsumexp(F.log_softmax(mixture.logits, -1) + log_likelihoods, -1)


def sample_moves(mixture: Mixture, bias: float, generator: torch.Generator | None = None):
    """One move per row (B, 2). bias >= 0 makes it neater (Graves 2013): the likeliest components
    get more weight and every component narrows."""
    weights = F.softmax(mixture.logits * (1.0 + bias), -1)
    components = torch.multinomial(weights, 1, generator=generator).squeeze(-1)
    rows = torch.arange(len(components), device=components.device)
    noise = torch.randn(mixture.means[rows, components].shape, generator=generator, device=mixture.means.device)
    return mixture.means[rows, components] + torch.exp(mixture.log_sigmas[rows, components] - bias) * noise
