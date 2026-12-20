"""Glyph bank: write runs from real online samples.

No ML. One writer's real samples, two repetitions alternated per character,
small seeded augmentation, real timing where it exists (pendigits) and
speed-model timing where it does not (UJI). This is the bar the trained
model has to beat, and a commercially clean result on its own.
"""
from __future__ import annotations

import json
import os
import zlib
from dataclasses import dataclass

import numpy as np

from src.glyphbank import symbols
from src.pipeline.normalize import time_stroke_with_model

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROC = os.path.join(ROOT, "data", "processed")

# The core set: digits, a-z, A-Z, punctuation for math/notes. These come
# straight from the writer's samples. GlyphBank.supported(style) lists everything a writer can
# write, including what symbols.py builds (superscripts, accents, math symbols, Greek).
SUPPORTED = set("0123456789"
                "abcdefghijklmnopqrstuvwxyz"
                "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                ".,-:;!?\"'()$%@")

# hand-tuned line-compositor constants (no open line data exists to fit them)
SPACE_WIDTH_FACTOR = 0.55     # space advance, relative to median digit width
CHAR_GAP = 18.0               # font units between characters (hand-tuned)
LIFT_GAP = 0.06               # s pen-lift pause between strokes within a char
BASELINE_DRIFT = 2.0          # font units sigma per character random walk
SIZE_DRIFT = 0.015            # relative sigma per character


def stable_hash(*parts) -> int:
    """A 32-bit hash that is the same in every process (built-in hash() of a str is salted)."""
    return zlib.crc32("\x1f".join(map(str, parts)).encode("utf-8"))


@dataclass
class StyleMetrics:
    cap_height: float
    x_height: float
    median_digit_width: float


class GlyphBank:
    """Sample store + line compositor for one dataset."""

    def __init__(self, proc_dir: str = PROC, exclude: bool = True):
        """exclude: skip the samples data/processed/excluded.json lists (src/pipeline/audit.py: real
        samples a recognizer that never saw the writer confidently reads as another character).
        They stay in meta (indices are stable) but no lookup returns them."""
        with open(os.path.join(proc_dir, "meta.json")) as f:
            self.meta = json.load(f)
        self.excluded: set[int] = set()
        path = os.path.join(proc_dir, "excluded.json")
        if exclude and os.path.exists(path):
            with open(path) as f:
                self.excluded = {e["index"] for e in json.load(f)["excluded"]}
        data = np.load(os.path.join(proc_dir, "dataset.npz"))
        self.pts = data["pts"]
        self.stroke_ids = data["stroke_ids"]
        self.t = data["t"]
        with open(os.path.join(proc_dir, "speed_model.json")) as f:
            self.speed_model = json.load(f)
        # index: (writer, char) -> [sample idx]
        self.index: dict[tuple[str, str], list[int]] = {}
        for i, m in enumerate(self.meta):
            if i not in self.excluded:
                self.index.setdefault((m["writer"], m["char"]), []).append(i)
        self.writers = sorted({m["writer"] for m in self.meta})
        self._metrics_cache: dict[str, StyleMetrics] = {}

    # ---- style metrics ------------------------------------------------------
    def _sample_pts(self, i: int) -> np.ndarray:
        n = self.meta[i]["n_points"]
        return self.pts[i, :n]

    def style_metrics(self, writer: str) -> StyleMetrics:
        if writer in self._metrics_cache:
            return self._metrics_cache[writer]
        dig_h, dig_w, xh = [], [], []
        xheight_chars = set("acemnorsuvwxz")
        for (w, ch), idxs in self.index.items():
            if w != writer:
                continue
            for i in idxs:
                p = self._sample_pts(i)
                h = p[:, 1].max() - p[:, 1].min()
                wd = p[:, 0].max() - p[:, 0].min()
                if ch.isdigit():
                    dig_h.append(h); dig_w.append(wd)
                elif ch in xheight_chars:
                    xh.append(h)
        m = StyleMetrics(
            cap_height=float(np.median(dig_h)) if dig_h else 700.0,
            x_height=float(np.median(xh)) if xh else 0.5 * (float(np.median(dig_h)) if dig_h else 700.0),
            median_digit_width=float(np.median(dig_w)) if dig_w else 0.5 * (float(np.median(dig_h)) if dig_h else 700.0),
        )
        self._metrics_cache[writer] = m
        return m

    def writer_slant(self, writer: str) -> float:
        """How far the writer's upright strokes lean: x shift per unit of height (right is positive),
        from the long stroke of their 1, l and I."""
        key = ("slant", writer)
        if key not in self._metrics_cache:
            m = self.style_metrics(writer)
            vals = []
            for ch in "1lI":
                for i in self.index.get((writer, ch), []):
                    p = self._sample_pts(i)
                    sids = self.stroke_ids[i, : self.meta[i]["n_points"]]
                    s = max((p[sids == k] for k in range(int(sids.max()) + 1)), key=lambda a: np.ptp(a[:, 1]) if len(a) else 0)
                    if len(s) >= 3 and np.ptp(s[:, 1]) > 0.5 * m.cap_height:
                        vals.append(-np.polyfit(s[:, 1], s[:, 0], 1)[0])
            self._metrics_cache[key] = float(np.clip(np.median(vals), -0.35, 0.35)) if vals else 0.0
        return self._metrics_cache[key]

    def writer_step(self, writer: str) -> float:
        """The writer's median distance between pen-down points (their tablet's sampling at their
        speed): built characters are spaced the same way, so they look like the writer's data
        to a model (spaced 2.5-5x denser, they taught an earlier model to take tiny steps)."""
        key = ("step", writer)
        if key not in self._metrics_cache:
            d = []
            for (w, ch), idxs in self.index.items():
                if w != writer:
                    continue
                for i in idxs[:1]:
                    p = self._sample_pts(i)
                    sids = self.stroke_ids[i, : self.meta[i]["n_points"]]
                    same = sids[1:] == sids[:-1]
                    st = np.linalg.norm(np.diff(p, axis=0), axis=1)[same]
                    d += list(st[st > 0])
            self._metrics_cache[key] = float(np.median(d)) if d else 0.04 * self.style_metrics(writer).cap_height
        return self._metrics_cache[key]

    def supported(self, style: str) -> list[str]:
        """Every character this writer can write: their own samples plus what symbols.py can build
        from them (combining marks after a letter are also accepted, see symbols.clusters)."""
        key = ("supported", style)
        if key not in self._metrics_cache:
            own = {ch for (w, ch) in self.index if w == style}
            out = set(own)
            for ch in symbols.candidates():
                if ch in out:
                    continue
                try:
                    self._build(style, ch, 0, 0, 0.5, 1.0)
                    out.add(ch)
                except (symbols.CannotBuild, KeyError, ValueError):
                    pass
            self._metrics_cache[key] = sorted(out)
        return self._metrics_cache[key]

    def _build(self, writer, ch, pos, seed, neatness, lower):
        rng = np.random.default_rng([seed, stable_hash(writer, "sym", ch, pos)])
        b = symbols.SymbolBuilder(self, writer, pos, seed, neatness, lower, rng)
        return b.finish(b.glyph(ch))

    # ---- augmentation ---------------------------------------------------------
    def _augment(self, pts: np.ndarray, rng: np.random.Generator, neatness: float) -> np.ndarray:
        """Small rotation, shear, scale, point jitter. neatness=1 -> ~identity."""
        sloppy = 1.0 - neatness
        if sloppy <= 0.01:
            return pts.copy()
        p = pts.copy()
        # jitter (in font units; ~1.5 units max at neatness=0)
        p += rng.normal(0.0, 1.5 * sloppy, p.shape)
        # rotation about the glyph centre, +-2.5 deg
        c = p.mean(axis=0)
        ang = rng.uniform(-2.5, 2.5) * sloppy * np.pi / 180.0
        ca, sa = np.cos(ang), np.sin(ang)
        R = np.array([[ca, -sa], [sa, ca]])
        p = (p - c) @ R.T + c
        # shear (slant), +-0.12
        sh = rng.uniform(-0.12, 0.12) * sloppy
        S = np.array([[1.0, sh], [0.0, 1.0]])
        p = (p - c) @ S.T + c
        # uneven scale, +-4%
        sc = 1.0 + rng.normal(0.0, 0.04 * sloppy, 2)
        p = (p - c) * sc + c
        return p

    # ---- one character ---------------------------------------------------------
    def _char_strokes(self, writer: str, ch: str, pos: int, seed: int, neatness: float,
                      drift_y: float, drift_s: float, scale: float = 1.0):
        idxs = self.index.get((writer, ch))
        if not idxs:
            return self._built_strokes(writer, ch, pos, seed, neatness, drift_y, drift_s, scale)
        # alternate the writer's repetitions; seed shifts the alternation
        idxs = sorted(idxs)
        i = idxs[(pos + seed) % len(idxs)]
        rng = np.random.default_rng([seed, stable_hash(writer, ch, pos)])
        p = self._sample_pts(i) * scale          # about the baseline (y = 0)
        p = self._augment(p, rng, neatness)
        p[:, 1] += drift_y
        p[:, 0] *= drift_s
        p[:, 1] *= drift_s
        # raw box coordinates are absolute; re-centre to the ink left edge so
        # the compositor's running x advance is meaningful (was: chars landed
        # at their raw box offsets and overlapped)
        p[:, 0] -= p[:, 0].min()
        sids = self.stroke_ids[i, : self.meta[i]["n_points"]]
        t = self.t[i, : self.meta[i]["n_points"]]
        n = self.meta[i]["n_points"]
        if not self.meta[i]["real_timing"]:
            # UJI: no recorded timing -> retime the augmented path with the fitted
            # speed model (ends and corners slow; a dot rests briefly, in its turn)
            t = np.zeros(n)
            off = 0.0
            for sid in range(int(sids.max()) + 1):
                m = sids == sid
                t[m] = off + time_stroke_with_model(p[m], self.speed_model)
                off = t[m][-1] + LIFT_GAP
        else:
            # real timing; every pen lift becomes the same short pause
            t = t.copy()
            for sid in range(1, int(sids.max()) + 1):
                prev_end = t[sids == sid - 1][-1]
                later = sids >= sid
                t[later] -= (t[sids == sid][0] - prev_end) - LIFT_GAP
        return p, sids, t

    def _built_strokes(self, writer, ch, pos, seed, neatness, drift_y, drift_s, lower):
        """A character the writer never wrote, built from their strokes (symbols.py), timed with
        the speed model like a UJI sample."""
        try:
            S = self._build(writer, ch, pos, seed, neatness, lower)
        except symbols.CannotBuild as e:
            raise KeyError(str(e)) from None
        p = np.concatenate(S)
        sids = np.repeat(np.arange(len(S)), [len(s) for s in S])
        p[:, 1] += drift_y
        p *= drift_s
        p[:, 0] -= p[:, 0].min()
        t = np.zeros(len(p))
        off = 0.0
        for sid in range(len(S)):
            m = sids == sid
            t[m] = off + time_stroke_with_model(p[m], self.speed_model)
            off = t[m][-1] + LIFT_GAP
        return p, sids, t

    # ---- public API ---------------------------------------------------------------
    def _compose(self, text: str, style: str, seed: int, neatness: float,
                 x_height_ratio: float | None = None):
        """Shared compositor. Returns (strokes, groups):
        strokes = flat list of [[x,y,t],...]; groups = [(char, [ndarray(k,3),...]), ...]
        with one entry per non-space character, for exact per-char evaluation.

        x_height_ratio: the samples are isolated characters, each written in its own box,
        so lowercase letters come out nearly as tall as digits. Given a ratio (x-height
        over digit height; running handwriting is about 0.6), lowercase letters are scaled
        about the baseline so the writer's median x-height lands there. None keeps the
        samples' own sizes.
        """
        metrics = self.style_metrics(style)
        lower = 1.0
        if x_height_ratio:
            lower = x_height_ratio / (metrics.x_height / metrics.cap_height)
            metrics = StyleMetrics(metrics.cap_height, metrics.x_height * lower, metrics.median_digit_width)
        rng = np.random.default_rng([seed, stable_hash(text)])
        strokes: list[list[list[float]]] = []
        groups: list[tuple[str, list]] = []
        x = 0.0
        drift_y = 0.0
        drift_s = 1.0
        t_cursor = 0.0
        for pos, ch in enumerate(symbols.clusters(text)):
            if symbols.is_space(ch):
                x += SPACE_WIDTH_FACTOR * metrics.median_digit_width + CHAR_GAP
                drift_y += rng.normal(0.0, BASELINE_DRIFT)
                drift_s *= 1.0 + rng.normal(0.0, SIZE_DRIFT)
                continue
            own = (style, ch) in self.index
            p, sids, t = self._char_strokes(style, ch, pos, seed, neatness, drift_y, drift_s,
                                            scale=(lower if ch.islower() else 1.0) if own else lower)
            p[:, 0] += x
            t = t + t_cursor
            grp = []
            for sid in range(int(sids.max()) + 1):
                m = sids == sid
                st = np.concatenate([p[m], t[m][:, None]], axis=1)
                grp.append(st)
                strokes.append(st.tolist())
            groups.append((ch, grp))
            x += (p[:, 0].max() - p[:, 0].min()) + CHAR_GAP
            t_cursor = t.max() + 0.04 * (1.0 + (1.0 - neatness))
            drift_y += rng.normal(0.0, BASELINE_DRIFT)
            drift_s *= 1.0 + rng.normal(0.0, SIZE_DRIFT)
        return strokes, groups, metrics

    def write(self, text: str, style: str = "trn_UJI_W01", seed: int = 0,
              neatness: float = 0.5, x_height_ratio: float | None = None) -> dict:
        """write(text, style, seed, neatness) -> {strokes, baseline, x_height, cap_height, advance}.
        x_height_ratio: see _compose (None: the samples' own sizes)."""
        if style not in self.writers:
            raise KeyError(f"unknown style {style!r}; known: {self.writers[:5]}... ({len(self.writers)} writers)")
        try:
            strokes, _, metrics = self._compose(text, style, seed, neatness, x_height_ratio)
        except KeyError as e:
            raise ValueError(f"cannot write {text!r} in style {style!r}: {e.args[0]}") from None
        advance = 0.0
        for st in strokes:
            advance = max(advance, max(p[0] for p in st))
        return {
            "strokes": strokes,
            "baseline": 0.0,
            "x_height": metrics.x_height,
            "cap_height": metrics.cap_height,
            "advance": float(advance),
            "style": style,
            "model_version": "glyphbank-v1.1",
        }


_BANK: GlyphBank | None = None


def get_bank() -> GlyphBank:
    global _BANK
    if _BANK is None:
        _BANK = GlyphBank()
    return _BANK