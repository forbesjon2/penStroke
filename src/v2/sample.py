"""Sampling the 2.x character model: write characters in a writer's style.

    from src.v2.sample import SamplingRequest, get_writer
    out = get_writer().write_chars(["a", "√", "ζ"], SamplingRequest("trn_UJI_W01", seed=0, neatness=0.9))
    # [(strokes, info)], strokes: list of (n, 2) arrays, font units, baseline 0, y down

The style is STYLE_SAMPLES_WHEN_WRITING (16) of the writer's own samples (from the glyph bank's data), the
same set for every character of a text. A character's length is capped
(src/v2/encoding.get_length_cap: its usual length in this writer's point density, with
headroom): at the cap it is ended, whatever the model would do next. info says whether that
happened.
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass

import numpy as np
import torch

from src import weights
from src.glyphbank.bank import get_bank
from src.paths import CHECKPOINT_DIR
from src.seeds import hash_parts, make_rng
from src.strokes import align_left
from src.v2.char_data import CharData
from src.v2.encoding import (
    build_style_rows,
    decode_points,
    get_length_cap,
    measure_density,
)
from src.v2.model import (
    FONT_UNITS_PER_CAP,
    INPUT_WIDTH,
    MOVE_DOWN,
    MOVE_FIRST,
    MOVE_JUMP,
    MOVE_KIND_COUNT,
    PEN_ENDS,
    PEN_LIFTS,
    CharWriter,
    StyleSamples,
    sample_moves,
)

STYLE_SAMPLES_WHEN_WRITING = 16
IS_CACHE_PREALLOCATED = True   # key/value caches allocated once per batch (model.Block), not grown per step
BIAS = 2.0                     # mixture bias at neatness 1 (Graves 2013); neatness 0 samples as trained
PEN_TEMPERATURES = (1.0, 0.7)  # pen-state temperature at neatness 0 and 1


@dataclass(frozen=True)
class SamplingRequest:
    """style: the writer (write_pairs takes each pair's own); tag: varies the random draws
    between calls that would otherwise match (two texts sharing a character)."""
    style: str = ""
    seed: int = 0
    neatness: float = 0.7
    tag: str = ""


@dataclass(frozen=True)
class GenerationBatch:
    """Characters to write at once: their style vectors (B, d), length caps (B,), the random
    generator they draw from, and the neatness."""
    chars: list[str]
    styles: torch.Tensor
    caps: torch.Tensor
    generator: torch.Generator
    neatness: float


def is_quantized_copy(path: str) -> bool:
    """A smaller copy src/quantize.py wrote (hws-v2.3-medium-int8-final.safetensors, ...)?"""
    return re.search(r"-int\d+-(final|last)\.", os.path.basename(path)) is not None


def get_version_number(path: str) -> tuple[int, ...]:
    """(2, 3) for hws-v2.3-large-final.pt."""
    version = re.match(r"hws-v([\d.]+)", os.path.basename(path)).group(1).strip(".")
    return tuple(int(part) for part in version.split("."))


def find_latest_checkpoint() -> str:
    """The newest v2 final checkpoint by version number (not by string order): a training
    checkpoint (.pt) or a released one (.safetensors); of one version, the full-precision model
    before its quantized copies."""
    candidates = (glob.glob(os.path.join(CHECKPOINT_DIR, "hws-v2.*-final.pt"))
                  + glob.glob(os.path.join(CHECKPOINT_DIR, "hws-v2.*-final.safetensors")))
    if not candidates:
        raise FileNotFoundError("no v2 checkpoint (results/checkpoints/hws-v2.*-final.pt or .safetensors); "
                                "download one (README) or train one with src.v2.train")
    return max(candidates, key=lambda path: (get_version_number(path), not is_quantized_copy(path),
                                             path.endswith(".pt"), "large" in os.path.basename(path)))


class ModelWriter:
    """Writes characters with one 2.x checkpoint."""

    def __init__(self, checkpoint: str | None = None, device: str = "cpu", data: str | None = None):
        """data: a 2.x training data file (src/v2/data.py --out) whose writers that the glyph bank
        doesn't have (src/v2/extra.py: PluColl, Omniglot) can be styles too."""
        self.path = checkpoint or find_latest_checkpoint()
        self.data_path = data
        self._char_data = None
        loaded = weights.load_checkpoint(self.path)
        self.device = torch.device(device)
        self.model = CharWriter.from_checkpoint(loaded, self.device)
        self.model.eval()
        self.chars = loaded["chars"]
        self.char_index = {char: index for index, char in enumerate(self.chars)}
        self.move_stats = loaded["stats"]
        self.caps, self.char_median = loaded["caps"], loaded["char_median"]
        self.version = re.sub(r"-(final|last)\.(pt|safetensors)$", "", os.path.basename(self.path))
        self.bank = get_bank()
        self._styles: dict = {}

    def can_write(self, char: str) -> bool:
        return char in self.char_index

    # ---- style --------------------------------------------------------------------------------
    def get_style(self, writer: str, seed: int = 0):
        """(style vector (1, d), point density) for a writer of the glyph bank's data (or of the
        data file given to the writer)."""
        key = (writer, seed)
        if key not in self._styles:
            own = self._get_own_samples(writer)
            if not own:
                raise KeyError(f"unknown style {writer!r}")
            density = measure_density([(char, sum(len(stroke) for stroke in strokes)) for char, strokes in own],
                                      self.char_median)
            rng = make_rng(seed, writer, "v2-style")
            picked = [own[position] for position in rng.choice(len(own), size=min(STYLE_SAMPLES_WHEN_WRITING, len(own)), replace=False)]
            self._styles[key] = (self._encode_style(picked), density)
        return self._styles[key]

    def _get_own_samples(self, writer: str) -> list[tuple[str, list[np.ndarray]]]:
        """(char, strokes) of every own sample of the writer: the glyph bank's, or else the
        data file's (writers from other sources)."""
        indices = sorted(index for char_indices in self.bank.get_samples_by_char(writer).values() for index in char_indices)
        own = [(self.bank.samples[index]["char"], self.bank.get_sample_strokes(index)) for index in indices]
        if own or not self.data_path:
            return own
        if self._char_data is None:
            self._char_data = CharData(self.data_path)
        data = self._char_data
        if writer not in data.writers:
            return []
        writer_id = data.writers.index(writer)
        indices = sorted(index for char_indices in data.get_samples_by_char(writer_id).values()
                         for index in char_indices if data.is_own(index))
        return [(data.get_char(index), data.get_strokes(index)) for index in indices]

    @torch.no_grad()
    def _encode_style(self, samples: list[tuple[str, list[np.ndarray]]]):
        rows = [build_style_rows(align_left(strokes)) for _, strokes in samples]
        padded = np.zeros((1, len(rows), max(len(row) for row in rows), 3), np.float32)
        for position, row in enumerate(rows):
            padded[0, position, :len(row)] = row

        def to_device(values, dtype=None):
            return torch.as_tensor(np.asarray(values, dtype=dtype)).to(self.device)
        return self.model.encode_style(StyleSamples(
            to_device(padded), to_device([[len(row) for row in rows]], np.int64),
            to_device([[self.char_index.get(char, 0) for char, _ in samples]], np.int64), to_device([[True] * len(rows)])))

    # ---- writing ------------------------------------------------------------------------------
    @torch.no_grad()
    def write_chars(self, chars: list[str], request: SamplingRequest) -> list[tuple[list[np.ndarray], dict]]:
        """Write each character once in request.style (all at once, as a batch). Deterministic
        for the same arguments. Returns [(strokes, {"points", "capped", "cap"})]."""
        if not chars:
            return []
        self._require_writable(chars)
        style, density = self.get_style(request.style, request.seed)
        generator = make_generator(request.style, request.seed, request.tag, "".join(chars), request.neatness)
        caps = torch.tensor([get_length_cap(self.caps, char, density) for char in chars])
        return self._generate(GenerationBatch(chars, style.expand(len(chars), -1), caps, generator, request.neatness))

    @torch.no_grad()
    def write_pairs(self, pairs: list[tuple[str, str]], request: SamplingRequest) -> list[tuple[list[np.ndarray], dict]]:
        """Write (character, style) pairs, several writers' together, all at once as one batch
        (src/v2/selftrain.py: on a GPU a batch of a few writers' characters costs little more than
        one writer's). request.style is not used. Deterministic for the same arguments."""
        if not pairs:
            return []
        self._require_writable([char for char, _ in pairs])
        styles = {writer: self.get_style(writer, request.seed) for writer in dict.fromkeys(writer for _, writer in pairs)}
        style_vectors = torch.cat([styles[writer][0] for _, writer in pairs], 0)
        caps = torch.tensor([get_length_cap(self.caps, char, styles[writer][1]) for char, writer in pairs])
        generator = make_generator(request.seed, request.tag, "".join(char + writer for char, writer in pairs),
                                   request.neatness)
        return self._generate(GenerationBatch([char for char, _ in pairs], style_vectors, caps, generator, request.neatness))

    def _require_writable(self, chars):
        missing = [char for char in chars if char not in self.char_index]
        if missing:
            raise KeyError(f"the v2 model can't write {''.join(dict.fromkeys(missing))!r}")

    def _generate(self, batch: GenerationBatch) -> list[tuple[list[np.ndarray], dict]]:
        """The batch's characters, sampled point by point until each ends or reaches its cap."""
        state = SamplingState(len(batch.chars))
        condition = self.model.make_condition(
            torch.tensor([self.char_index[char] for char in batch.chars], device=self.device), batch.styles)
        cache = self.model.make_decode_cache(int(batch.caps.max()) + 2 if IS_CACHE_PREALLOCATED else None)
        for position in range(int(batch.caps.max()) + 1):
            hidden = self.model.step(state.row.to(self.device), condition, cache).float().cpu()
            if position > 0:
                self._sample_pen(hidden, batch, state)
            if bool(state.is_done.all()):
                break
            self._sample_move(hidden, batch, state)
        return [self._finish_char(batch, state, row) for row in range(len(batch.chars))]

    def _sample_pen(self, hidden, batch: GenerationBatch, state: SamplingState):
        """Whether each character goes on, lifts the pen or ends; a character at its cap ends."""
        temperature = PEN_TEMPERATURES[0] + (PEN_TEMPERATURES[1] - PEN_TEMPERATURES[0]) * batch.neatness
        probabilities = torch.softmax(self.model.pen(hidden.to(self.device)).float().cpu() / temperature, -1)
        pen_states = torch.multinomial(probabilities, 1, generator=batch.generator).squeeze(-1)
        is_at_cap = (state.point_counts >= batch.caps) & ~state.is_done
        state.is_capped |= is_at_cap & (pen_states != PEN_ENDS)
        state.is_done |= (pen_states == PEN_ENDS) | is_at_cap
        state.kinds = torch.where(pen_states == PEN_LIFTS, MOVE_JUMP, MOVE_DOWN)

    def _sample_move(self, hidden, batch: GenerationBatch, state: SamplingState):
        """The next point of every character not done, and the next input row."""
        mixture = self.model.predict_mixture(hidden.to(self.device), state.kinds.to(self.device))
        mixture = type(mixture)(*(part.float().cpu() for part in mixture))
        scaled_moves = sample_moves(mixture, BIAS * batch.neatness, batch.generator)
        means = torch.tensor(self.move_stats["mean"], dtype=torch.float32)
        deviations = torch.tensor(self.move_stats["std"], dtype=torch.float32)
        moves = scaled_moves * deviations[state.kinds] + means[state.kinds]
        state.pen = state.pen + moves
        for row in torch.nonzero(~state.is_done).flatten().tolist():
            state.points[row].append(state.pen[row].numpy().copy())
            state.point_kinds[row].append(int(state.kinds[row]))
        state.point_counts = state.point_counts + (~state.is_done).long()
        state.row = make_input_row(scaled_moves, state.kinds, state.pen)

    @staticmethod
    def _finish_char(batch: GenerationBatch, state: SamplingState, row: int):
        points = np.array(state.points[row], float).reshape(-1, 2)
        strokes = decode_points(points, np.array(state.point_kinds[row]))
        if strokes:
            strokes = align_left(strokes)
        return strokes, {"points": len(points), "capped": bool(state.is_capped[row]), "cap": int(batch.caps[row])}


class SamplingState:
    """Where each character of a batch is while it is sampled."""

    def __init__(self, batch_size: int):
        self.row = torch.zeros(batch_size, 1, INPUT_WIDTH)
        self.row[:, 0, INPUT_WIDTH - 1] = 1.0           # the start row
        self.pen = torch.zeros(batch_size, 2)
        self.point_counts = torch.zeros(batch_size, dtype=torch.long)
        self.is_done = torch.zeros(batch_size, dtype=torch.bool)
        self.is_capped = torch.zeros(batch_size, dtype=torch.bool)
        self.kinds = torch.full((batch_size,), MOVE_FIRST, dtype=torch.long)
        self.points: list[list] = [[] for _ in range(batch_size)]
        self.point_kinds: list[list] = [[] for _ in range(batch_size)]


def make_input_row(scaled_moves, kinds, pen):
    """The model's next input (B, 1, INPUT_WIDTH): the move, its kind and where the pen is."""
    row = torch.zeros(len(kinds), 1, INPUT_WIDTH)
    row[:, 0, 0:2] = scaled_moves
    row[:, 0, 2:2 + MOVE_KIND_COUNT] = torch.nn.functional.one_hot(kinds, MOVE_KIND_COUNT).float()
    row[:, 0, 5:7] = pen / FONT_UNITS_PER_CAP
    return row


def make_generator(*parts) -> torch.Generator:
    """A CPU generator seeded from the parts, the same in every process."""
    return torch.Generator(device="cpu").manual_seed(hash_parts(*parts) & 0x7FFFFFFF)


_WRITERS: dict = {}


def get_writer(checkpoint: str | None = None, device: str = "cpu") -> ModelWriter:
    """A ModelWriter for the checkpoint (the newest if None), made once per process."""
    key = (checkpoint, device)
    if key not in _WRITERS:
        _WRITERS[key] = ModelWriter(checkpoint, device)
    return _WRITERS[key]


__all__ = ["ModelWriter", "SamplingRequest", "find_latest_checkpoint", "get_writer"]
