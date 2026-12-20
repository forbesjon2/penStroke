"""Normalisation and the speed model.

Font units: baseline y = 0, y grows downwards (SVG convention), target digit
(cap) height 700 units. Each writer is scaled by their median digit height and
levelled on the median digit baseline (digits have no descenders, so they
define the baseline; letters keep their natural position relative to it).

pendigits-orig is y-up: flip y. UJI is y-down: keep.
UJI has no timestamps: timing comes from the speed model fitted to
pendigits-orig (slow at stroke ends and corners, never constant speed).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

TARGET_CAP = 700.0  # font units
SPEED_BINS = 40
LIFT_SECONDS = 0.08   # pen-lift pause between modelled strokes (hand-tuned)
DOT_SECONDS = 0.05    # a dot (zero-length stroke): the pen rests briefly


@dataclass
class NormSample:
    char: str
    writer: str
    rep: str
    source: str
    license: str
    tier: str
    kind: str          # "online" | "derived"
    pts: np.ndarray    # (N, 2) float32, font units, y-down
    stroke_ids: np.ndarray  # (N,) int32
    t: np.ndarray      # (N,) float32 seconds from sample start
    real_timing: bool  # True if timestamps are recorded, not modelled

    @property
    def n_strokes(self) -> int:
        return int(self.stroke_ids.max()) + 1


def digit_stats(samples) -> dict[str, tuple[float, float]]:
    """Per-writer (baseline_y, digit_height) from digit samples only.

    Accepts raw samples (strokes as list of (x, y) tuples, y-down space).
    """
    stats: dict[str, list] = {}
    for s in samples:
        if not s.char.isdigit():
            continue
        ys = np.concatenate([np.asarray(st, dtype=np.float64)[:, 1] for st in s.strokes])
        stats.setdefault(s.writer, []).append((ys.max(), ys.max() - ys.min()))
    out = {}
    for w, rows in stats.items():
        rows = np.array(rows)
        out[w] = (float(np.median(rows[:, 0])), float(np.median(rows[:, 1])))
    return out


def _speed_profile(samples) -> tuple[np.ndarray, np.ndarray]:
    """Mean speed vs normalised arc-length position, over real-timing strokes."""
    bin_s = np.linspace(0.0, 1.0, SPEED_BINS + 1)
    bin_c = 0.5 * (bin_s[:-1] + bin_s[1:])
    num = np.zeros(SPEED_BINS)
    den = np.zeros(SPEED_BINS)
    for s in samples:
        if not s.real_timing:
            continue
        for sid in range(s.n_strokes):
            idx = np.where(s.stroke_ids == sid)[0]
            if len(idx) < 8:
                continue
            p = s.pts[idx]
            ds = np.linalg.norm(np.diff(p, axis=0), axis=1)
            dt = np.diff(s.t[idx])
            ok = (dt > 1e-6) & (ds > 1e-6)
            if ok.sum() < 6:
                continue
            v = ds[ok] / dt[ok]
            arc = np.concatenate([[0.0], np.cumsum(ds)])
            if arc[-1] <= 0:
                continue
            u = arc[:-1][ok] / arc[-1]  # position of each segment start
            b = np.clip((u * SPEED_BINS).astype(int), 0, SPEED_BINS - 1)
            np.add.at(num, b, v)
            np.add.at(den, b, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        prof = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    # fill nan bins by interpolation, smooth
    good = ~np.isnan(prof)
    if good.sum() >= 3:
        prof = np.interp(bin_c, bin_c[good], prof[good])
    else:
        prof = np.ones(SPEED_BINS)
    k = 3
    kern = np.ones(k) / k
    prof = np.convolve(np.pad(prof, (k // 2, k // 2), mode="edge"), kern, mode="valid")
    return bin_c, prof


def vertex_curvature(p: np.ndarray, seg_len: np.ndarray) -> np.ndarray:
    """Turning angle per unit length at each interior vertex of a polyline (n-2 values).
    Vertex i (1..n-2) sits between segments i-1 and i."""
    d = np.diff(p, axis=0)
    ang = np.arctan2(d[:, 1], d[:, 0])
    dang = np.abs(np.diff(ang))
    dang = np.minimum(dang, 2 * math.pi - dang)
    return dang / np.maximum(seg_len[:-1] + seg_len[1:], 1e-6)


def _curvature_factor(samples, bin_c, prof) -> tuple[float, float]:
    """Fit v = prof(s) * (1 - k * kappa_tilde): corner slowdown via regression.

    Collects (kappa_tilde, v_emp/prof) over all real-timing stroke segments and
    fits (1 - r) = k * kappa_tilde through the origin. kappa_tilde is curvature
    over its mean; returns (k, that mean) so the same scale can be applied later.
    """
    kappas, ratios = [], []
    for s in samples:
        if not s.real_timing:
            continue
        for sid in range(s.n_strokes):
            idx = np.where(s.stroke_ids == sid)[0]
            if len(idx) < 10:
                continue
            p = s.pts[idx]
            d = np.diff(p, axis=0)
            seg_len = np.linalg.norm(d, axis=1)
            dt = np.diff(s.t[idx])
            ok = (dt > 1e-6) & (seg_len > 1e-6)
            if ok.sum() < 8:
                continue
            curv = vertex_curvature(p, seg_len)          # n-2 interior vertices
            arc = np.concatenate([[0.0], np.cumsum(seg_len)])
            if arc[-1] <= 0:
                continue
            # vertex i (i = 1..n-2) sits between segments i-1 and i
            ok_v = ok[1:]
            if ok_v.sum() < 6:
                continue
            u = arc[1:-1][ok_v] / arc[-1]
            b = np.clip((u * SPEED_BINS).astype(int), 0, SPEED_BINS - 1)
            v_emp = seg_len[1:][ok_v] / dt[1:][ok_v]
            v_mod = prof[b]
            kappas.append(curv[ok_v])
            ratios.append(v_emp / np.maximum(v_mod, 1e-9))
    if not kappas:
        return 0.0, 1.0
    k_arr = np.concatenate(kappas)
    r_arr = np.concatenate(ratios)
    # normalise curvature scale so k is interpretable (kappa relative to mean)
    k_mean = float(np.mean(k_arr)) + 1e-9
    k_arr = np.clip(k_arr / k_mean, 0, 10)
    y = 1.0 - r_arr
    denom = float(np.dot(k_arr, k_arr)) + 1e-9
    return float(np.clip(np.dot(k_arr, y) / denom, -0.5, 0.9)), k_mean


def fit_speed_model(samples) -> dict:
    """Fit the speed model on real-timing samples; returns serialisable params."""
    bin_c, prof = _speed_profile(samples)
    k, k_mean = _curvature_factor(samples, bin_c, prof)
    return {
        "bins": bin_c.tolist(),
        "profile": prof.tolist(),
        "curvature_k": k,
        "curvature_mean": k_mean,
        "target_cap": TARGET_CAP,
    }


def speed_at(model: dict, u: np.ndarray) -> np.ndarray:
    """Speed (font units/s) at normalised arc position u in [0, 1]."""
    prof = np.interp(np.clip(u, 0, 1), model["bins"], model["profile"])
    return prof


def corner_factor(model: dict, pts: np.ndarray, ds: np.ndarray) -> np.ndarray:
    """Per-segment speed factor (1 - k * kappa_tilde), from the curvature at each
    segment's start vertex: the pairing _curvature_factor was fitted on."""
    f = np.ones(len(ds))
    k, k_mean = model.get("curvature_k", 0.0), model.get("curvature_mean")
    if len(ds) < 2 or not k or not k_mean:
        return f
    kt = np.clip(vertex_curvature(pts, ds) / k_mean, 0, 10)
    f[1:] = np.clip(1.0 - k * kt, 0.25, 2.0)
    return f


def time_stroke_with_model(pts: np.ndarray, model: dict, base_speed_scale: float = 1.0) -> np.ndarray:
    """Timestamps for a stroke with no real timing, from the speed model: slower
    near the stroke's ends (the profile) and at corners (curvature_k).
    A stroke with no length (a dot) takes DOT_SECONDS."""
    ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(ds)])
    if arc[-1] <= 0:
        return np.linspace(0.0, DOT_SECONDS, len(pts))
    u = arc[:-1] / arc[-1]
    v = speed_at(model, u) * base_speed_scale * corner_factor(model, pts, ds)
    dt = ds / np.maximum(v, 1e-6)
    t = np.concatenate([[0.0], np.cumsum(dt)])
    return t


def normalise(raw_samples, flip_y: bool, writer_stats: dict, speed_model: dict | None = None) -> list[NormSample]:
    """Apply scale + baseline levelling (+ y-flip) and assign timing."""
    out: list[NormSample] = []
    for s in raw_samples:
        # flatten strokes to (N,2) with stroke ids (strokes may differ in length)
        arrays = [np.asarray(st, dtype=np.float64) for st in s.strokes]
        flat = np.concatenate(arrays, axis=0)
        sids = np.repeat(np.arange(len(arrays)), [len(a) for a in arrays])
        if flip_y:
            flat[:, 1] = -flat[:, 1]
        baseline, cap = writer_stats.get(s.writer, (0.0, TARGET_CAP))
        scale = TARGET_CAP / max(cap, 1e-6)
        flat[:, 0] *= scale
        flat[:, 1] = (flat[:, 1] - baseline) * scale
        # timing
        real = hasattr(s, "dt_seconds")
        if real and speed_model is not None:
            # real timing exists (pendigits): keep, expressed in seconds
            n = len(flat)
            t = np.arange(n, dtype=np.float64) * s.dt_seconds
        elif speed_model is not None:
            # model timing: each stroke starts a pen lift after the previous one ends
            t = np.zeros(len(flat))
            start = 0.0
            for sid in range(int(sids.max()) + 1):
                mask = sids == sid
                t[mask] = start + time_stroke_with_model(flat[mask], speed_model)
                start = t[mask][-1] + LIFT_SECONDS
        else:
            t = np.arange(len(flat), dtype=np.float64) * 0.1
        out.append(NormSample(
            char=s.char, writer=s.writer, rep=getattr(s, "rep", "00"),
            source=s.source if hasattr(s, "source") else "",
            license=s.license if hasattr(s, "license") else "",
            tier=s.tier if hasattr(s, "tier") else "",
            kind=s.kind if hasattr(s, "kind") else "online",
            pts=flat.astype(np.float32),
            stroke_ids=sids.astype(np.int32),
            t=t.astype(np.float32),
            real_timing=bool(real),
        ))
    return out


def writer_split(writers: list[str], seed: int = 0) -> dict[str, list[str]]:
    """Split writers 80/10/10, deterministic, never samples."""
    rng = np.random.default_rng(seed)
    w = list(writers)
    rng.shuffle(w)
    n = len(w)
    n_test = max(1, round(n * 0.10))
    n_val = max(1, round(n * 0.10))
    return {
        "test": sorted(w[:n_test]),
        "val": sorted(w[n_test:n_test + n_val]),
        "train": sorted(w[n_test + n_val:]),
    }