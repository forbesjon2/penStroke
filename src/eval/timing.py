"""Timing check: how well the speed model's timing matches real recorded pen timing.

    python -m src.eval.timing

For strokes of Pendigits writers outside the train split (the only samples with real timing),
the speed profile along the stroke as recorded against the same path timed by the speed model.
"""
from __future__ import annotations

import numpy as np

from src.glyphbank.bank import GlyphBank
from src.pipeline.normalize import time_stroke

MIN_STROKE_POINTS = 12


def measure_speed_profile(points: np.ndarray, times: np.ndarray, bin_count: int = 30) -> np.ndarray:
    """Mean speed per bin of arc length (0 to 1) for one stroke; all NaN if too few points move."""
    no_profile = np.full(bin_count, np.nan)
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    durations = np.diff(times)
    is_moving = (durations > 1e-9) & (distances > 1e-9)
    if is_moving.sum() < 4:
        return no_profile
    arc = np.concatenate([[0.0], np.cumsum(distances)])
    if arc[-1] <= 0:
        return no_profile
    progress = arc[:-1][is_moving] / arc[-1]
    speeds = distances[is_moving] / durations[is_moving]
    bins = np.clip((progress * bin_count).astype(int), 0, bin_count - 1)
    speed_sums = np.bincount(bins, weights=speeds, minlength=bin_count)
    counts = np.bincount(bins, minlength=bin_count)
    with np.errstate(invalid="ignore", divide="ignore"):
        profile = np.where(counts > 0, speed_sums / counts, np.nan)
    is_filled = ~np.isnan(profile)
    if is_filled.sum() < 3:
        return no_profile
    return np.interp(np.arange(bin_count), np.arange(bin_count)[is_filled], profile[is_filled])


def check_timing(bank: GlyphBank, sample_count: int = 400, seed: int = 0) -> dict:
    """Correlation of generated (speed-model) speed profiles vs real ones.

    Only samples with recorded timing count as real (UJI timing comes from the
    speed model itself, so it would match by construction), and only from
    writers outside the train split (the speed model is fitted on all
    real-timing samples, so this is optimistic until the fit uses train only).
    """
    rng = np.random.default_rng(seed)
    real_profiles, model_profiles = [], []
    candidates = [index for index, sample in enumerate(bank.samples)
                  if sample["n_points"] > MIN_STROKE_POINTS and sample["real_timing"] and sample["split"] != "train"]
    for index in rng.choice(candidates, size=min(sample_count, len(candidates)), replace=False):
        points, times = bank.get_sample_points(index), bank.get_sample_times(index)
        stroke_ids = bank.get_sample_stroke_ids(index)
        for stroke in range(int(stroke_ids.max()) + 1):
            is_in_stroke = stroke_ids == stroke
            if is_in_stroke.sum() < MIN_STROKE_POINTS:
                continue
            real = measure_speed_profile(points[is_in_stroke], times[is_in_stroke])
            modelled = measure_speed_profile(points[is_in_stroke], time_stroke(points[is_in_stroke], bank.speed_model))
            if np.all(np.isnan(real)) or np.all(np.isnan(modelled)):
                continue            # keep the two lists paired stroke by stroke
            real_profiles.append(real / np.nanmean(real))
            model_profiles.append(modelled / np.nanmean(modelled))
    correlation = float(np.corrcoef(np.concatenate(real_profiles), np.concatenate(model_profiles))[0, 1])
    # shape of the mean profile: slow at ends?
    mean_real = np.nanmean(np.array(real_profiles), axis=0)
    end_ratio = float((mean_real[0] + mean_real[-1]) / (2 * mean_real.mean()))
    return {"n_strokes": len(real_profiles), "profile_correlation": correlation,
            "end_speed_ratio": end_ratio, "mean_profile": mean_real.tolist()}


if __name__ == "__main__":
    result = check_timing(GlyphBank())
    print(f"timing: n={result['n_strokes']} profile_corr={result['profile_correlation']:.3f} "
          f"end_speed_ratio={result['end_speed_ratio']:.2f} (real data is slow at ends)")
