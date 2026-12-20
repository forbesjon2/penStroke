"""Build the processed dataset: parse -> normalise -> manifest.

Usage:  .venv/bin/python -m src.pipeline.build_dataset
Writes:
  data/processed/dataset.npz      padded point arrays + timing
  data/processed/meta.json        per-sample metadata (char, writer, source, ...)
  data/processed/speed_model.json fitted speed model
  data/processed/manifest.json    provenance manifest (licence tier per source)
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime

import numpy as np

from src.pipeline import parse_pendigits, parse_uji
from src.pipeline.normalize import (
    TARGET_CAP,
    digit_stats,
    fit_speed_model,
    normalise,
    writer_split,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "data", "raw")
PROC = os.path.join(ROOT, "data", "processed")

SOURCES = [
    {
        "id": "uji-pen-characters-v2",
        "url": "https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2",
        "file": "ujipenchars2.txt",
        "license": "CC BY 4.0", "tier": "A", "kind": "online",
        "citation": "F. Prat, M. J. Castro, D. Llorens, A. Marzal, J. M. Vilar (2008). "
                    "UJI-PenChars: A Pen-Based Database with More Than 11K Isolated Handwritten Characters.",
    },
    {
        "id": "pendigits-orig",
        "url": "https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits",
        "files": ["pendigits-orig.tra.Z", "pendigits-orig.tes.Z"],
        "license": "CC BY 4.0", "tier": "A", "kind": "online",
        "citation": "E. Alpaydin, F. Alimoglu (1998). Pen-Based Recognition of Handwritten Digits. "
                    "Writer ids from each sample's .COMMENT line (30 writers in .tra, 14 in .tes).",
    },
]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    os.makedirs(PROC, exist_ok=True)

    # ---- parse -------------------------------------------------------------
    uji_raw = parse_uji.parse_uji(os.path.join(RAW, "ujipenchars2.txt"))
    pd_paths = [os.path.join(RAW, f) for f in SOURCES[1]["files"]]
    pd_raw = parse_pendigits.parse_pendigits(pd_paths)
    for s in uji_raw:
        s.source, s.license, s.tier, s.kind = SOURCES[0]["id"], SOURCES[0]["license"], SOURCES[0]["tier"], SOURCES[0]["kind"]
    for s in pd_raw:
        s.source, s.license, s.tier, s.kind = SOURCES[1]["id"], SOURCES[1]["license"], SOURCES[1]["tier"], SOURCES[1]["kind"]
        s.dt_seconds = parse_pendigits.DT_SECONDS
    print(f"parsed: UJI {len(uji_raw)} samples, pendigits {len(pd_raw)} samples")

    # ---- writer stats (raw, y-flip aware) ----------------------------------
    uji_stats = digit_stats(uji_raw)
    pd_stats: dict[str, tuple[float, float]] = {}
    by_writer: dict[str, list] = {}
    for s in pd_raw:
        ys = np.concatenate([-np.asarray(st, dtype=np.float64)[:, 1] for st in s.strokes])
        by_writer.setdefault(s.writer, []).append((ys.max(), ys.max() - ys.min()))
    for w, rows in by_writer.items():
        rows = np.array(rows)
        pd_stats[w] = (float(np.median(rows[:, 0])), float(np.median(rows[:, 1])))

    # ---- provisional normalise pendigits (real timing) -> speed model ------
    # pd_raw points are y-up; normalise(flip_y=True) flips them to y-down.
    pd_norm_tmp = normalise(pd_raw, flip_y=True, writer_stats=pd_stats)
    speed_model = fit_speed_model(pd_norm_tmp)
    print(f"speed model: profile[0]={speed_model['profile'][0]:.1f} "
          f"mid={speed_model['profile'][len(speed_model['profile'])//2]:.1f} "
          f"end={speed_model['profile'][-1]:.1f} units/s, curvature_k={speed_model['curvature_k']:.3f}")

    # ---- full normalise -----------------------------------------------------
    uji_norm = normalise(uji_raw, flip_y=False, writer_stats=uji_stats, speed_model=speed_model)
    pd_norm = normalise(pd_raw, flip_y=True, writer_stats=pd_stats)
    all_samples = uji_norm + pd_norm

    # ---- writer splits -------------------------------------------------------
    splits = {}
    for prefix, samples in (("uji", uji_norm), ("pd", pd_norm)):
        writers = sorted({s.writer for s in samples})
        sp = writer_split(writers)
        for name, ws in sp.items():
            for w in ws:
                splits[f"{prefix}:{w}"] = name
    # union split per writer id across sources (kept separate per source)
    n_train = sum(1 for v in splits.values() if v == "train")

    # ---- pack arrays ----------------------------------------------------------
    max_pts = max(s.pts.shape[0] for s in all_samples)
    pts = np.full((len(all_samples), max_pts, 2), np.nan, dtype=np.float32)
    sids = np.full((len(all_samples), max_pts), -1, dtype=np.int32)
    ts = np.full((len(all_samples), max_pts), np.nan, dtype=np.float32)
    meta = []
    for i, s in enumerate(all_samples):
        n = s.pts.shape[0]
        pts[i, :n] = s.pts
        sids[i, :n] = s.stroke_ids
        ts[i, :n] = s.t
        meta.append({
            "char": s.char, "writer": s.writer, "rep": s.rep,
            "source": s.source, "license": s.license, "tier": s.tier, "kind": s.kind,
            "n_points": int(n), "n_strokes": s.n_strokes, "real_timing": s.real_timing,
            "split": splits.get(f"{'uji' if s.source.startswith('uji') else 'pd'}:{s.writer}", "?"),
        })

    np.savez_compressed(
        os.path.join(PROC, "dataset.npz"),
        pts=pts, stroke_ids=sids, t=ts,
        max_pts=np.array([max_pts]),
    )
    with open(os.path.join(PROC, "meta.json"), "w") as fh:
        json.dump(meta, fh)
    with open(os.path.join(PROC, "speed_model.json"), "w") as fh:
        json.dump(speed_model, fh)

    # ---- manifest -------------------------------------------------------------
    manifest = {
        "built": str(datetime.now().astimezone().date()),
        "font_units": {"baseline": 0, "y_axis": "down", "target_cap_height": TARGET_CAP},
        "samples_total": len(all_samples),
        "splits": {"train": n_train,
                   "val": sum(1 for v in splits.values() if v == "val"),
                   "test": sum(1 for v in splits.values() if v == "test")},
        "sources": [],
    }
    for src in SOURCES:
        files = [src["file"]] if "file" in src else src["files"]
        manifest["sources"].append({
            "id": src["id"], "url": src["url"], "license": src["license"],
            "tier": src["tier"], "kind": src["kind"], "citation": src["citation"],
            "files": {f: {"sha256": sha256(os.path.join(RAW, f)),
                          "bytes": os.path.getsize(os.path.join(RAW, f))} for f in files},
            "samples": sum(1 for m in meta if m["source"] == src["id"]),
        })
    with open(os.path.join(PROC, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)

    print(f"dataset: {len(all_samples)} samples, max {max_pts} pts/sample")
    print(f"splits: train={manifest['splits']['train']} val={manifest['splits']['val']} test={manifest['splits']['test']}")
    chars = sorted({m["char"] for m in meta})
    print(f"chars: {len(chars)}")


if __name__ == "__main__":
    main()