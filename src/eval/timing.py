"""Timing check: how well the speed model's timing matches real recorded pen timing.

    python -m src.eval.timing

For strokes of Pendigits writers outside the train split (the only samples with real timing),
the speed profile along the stroke as recorded against the same path timed by the speed model.
"""
from __future__ import annotations

import numpy as np

from src.glyphbank.bank import GlyphBank


def speed_profile(pts: np.ndarray, t: np.ndarray, n_bins: int = 30) -> np.ndarray:
    """Mean speed per normalised-arc-length bin for one stroke."""
    ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    dt = np.diff(t)
    ok = (dt > 1e-9) & (ds > 1e-9)
    if ok.sum() < 4:
        return np.full(n_bins, np.nan)
    arc = np.concatenate([[0.0], np.cumsum(ds)])
    if arc[-1] <= 0:
        return np.full(n_bins, np.nan)
    u = arc[:-1][ok] / arc[-1]
    v = ds[ok] / dt[ok]
    b = np.clip((u * n_bins).astype(int), 0, n_bins - 1)
    num = np.bincount(b, weights=v, minlength=n_bins)
    den = np.bincount(b, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        prof = np.where(den > 0, num / den, np.nan)
    good = ~np.isnan(prof)
    if good.sum() < 3:
        return np.full(n_bins, np.nan)
    return np.interp(np.arange(n_bins), np.arange(n_bins)[good], prof[good])


def timing_check(bank: GlyphBank, n_samples: int = 400, seed: int = 0) -> dict:
    """Correlation of generated (speed-model) speed profiles vs real ones.

    Only samples with recorded timing count as real (UJI timing comes from the
    speed model itself, so it would match by construction), and only from
    writers outside the train split (the speed model is fitted on all
    real-timing samples, so this is optimistic until the fit uses train only).
    """
    from src.pipeline.normalize import time_stroke_with_model
    rng = np.random.default_rng(seed)
    real_prof, gen_prof = [], []
    idxs = [i for i, m in enumerate(bank.meta)
            if m["n_points"] > 12 and m["real_timing"] and m["split"] != "train"]
    for i in rng.choice(idxs, size=min(n_samples, len(idxs)), replace=False):
        m = bank.meta[i]
        n = m["n_points"]
        pts, t, sids = bank.pts[i, :n], bank.t[i, :n], bank.stroke_ids[i, :n]
        for sid in range(int(sids.max()) + 1):
            mask = sids == sid
            if mask.sum() < 12:
                continue
            rp = speed_profile(pts[mask], t[mask])
            # the same path, timed by the speed model
            gp = speed_profile(pts[mask], time_stroke_with_model(pts[mask], bank.speed_model))
            if np.all(np.isnan(rp)) or np.all(np.isnan(gp)):
                continue            # keep the two lists paired stroke by stroke
            real_prof.append(rp / np.nanmean(rp))
            gen_prof.append(gp / np.nanmean(gp))
    n = len(real_prof)
    corr = float(np.corrcoef(np.concatenate(real_prof), np.concatenate(gen_prof))[0, 1])
    # shape of the mean profile: slow at ends?
    mean_real = np.nanmean(np.array(real_prof), axis=0)
    end_ratio = float((mean_real[0] + mean_real[-1]) / (2 * mean_real.mean()))
    return {"n_strokes": n, "profile_correlation": corr,
            "end_speed_ratio": end_ratio, "mean_profile": mean_real.tolist()}


if __name__ == "__main__":
    tc = timing_check(GlyphBank())
    print(f"timing: n={tc['n_strokes']} profile_corr={tc['profile_correlation']:.3f} "
          f"end_speed_ratio={tc['end_speed_ratio']:.2f} (real data is slow at ends)")
