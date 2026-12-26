"""Build the processed dataset: parse -> normalise -> manifest.

Usage:  .venv/bin/python -m src.pipeline.build_dataset
Writes:
  data/processed/dataset.npz      padded point arrays + timing
  data/processed/meta.json        per-sample metadata (char, writer, source, ...)
  data/processed/speed_model.json fitted speed model
  data/processed/manifest.json    provenance manifest (licence tier per source)
"""
from __future__ import annotations

import json
import os
from datetime import datetime

import numpy as np

from src.paths import PROCESSED_DIR, RAW_DIR, file_sha256
from src.pipeline import parse_pendigits, parse_uji
from src.pipeline.normalize import (
    TARGET_CAP,
    NormalizedSample,
    RawSample,
    fit_speed_model,
    measure_digit_stats,
    normalize_samples,
    split_writers,
)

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


def label_samples(samples: list[RawSample], source: dict) -> None:
    """Record the source's id, licence, tier and kind on each sample."""
    for sample in samples:
        sample.source, sample.license, sample.tier, sample.kind = source["id"], source["license"], source["tier"], source["kind"]


def split_by_source(uji_samples: list[NormalizedSample], pendigits_samples: list[NormalizedSample]) -> dict[str, str]:
    """"<uji|pd>:<writer>" -> split: each source's writers split 80/10/10 on their own."""
    splits = {}
    for prefix, samples in (("uji", uji_samples), ("pd", pendigits_samples)):
        for split, writers in split_writers(sorted({sample.writer for sample in samples})).items():
            for writer in writers:
                splits[f"{prefix}:{writer}"] = split
    return splits


def save_arrays(samples: list[NormalizedSample], splits: dict[str, str], out_dir: str) -> tuple[list[dict], int]:
    """Save dataset.npz (padded points, stroke ids, times); the per-sample metadata and the
    longest sample's point count."""
    max_points = max(sample.points.shape[0] for sample in samples)
    points = np.full((len(samples), max_points, 2), np.nan, dtype=np.float32)
    stroke_ids = np.full((len(samples), max_points), -1, dtype=np.int32)
    times = np.full((len(samples), max_points), np.nan, dtype=np.float32)
    meta = []
    for index, sample in enumerate(samples):
        count = sample.points.shape[0]
        points[index, :count] = sample.points
        stroke_ids[index, :count] = sample.stroke_ids
        times[index, :count] = sample.times
        meta.append({
            "char": sample.char, "writer": sample.writer, "rep": sample.repetition,
            "source": sample.source, "license": sample.license, "tier": sample.tier, "kind": sample.kind,
            "n_points": int(count), "n_strokes": sample.stroke_count, "real_timing": sample.has_real_timing,
            "split": splits.get(f"{'uji' if sample.source.startswith('uji') else 'pd'}:{sample.writer}", "?"),
        })
    np.savez_compressed(os.path.join(out_dir, "dataset.npz"), pts=points, stroke_ids=stroke_ids, t=times,
                        max_pts=np.array([max_points]))
    return meta, max_points


def build_manifest(meta: list[dict], splits: dict[str, str]) -> dict:
    """Provenance: when, the font units, sample and split counts, and each source's files."""
    split_counts = {name: sum(1 for split in splits.values() if split == name) for name in ("train", "val", "test")}
    manifest = {
        "built": str(datetime.now().astimezone().date()),
        "font_units": {"baseline": 0, "y_axis": "down", "target_cap_height": TARGET_CAP},
        "samples_total": len(meta),
        "splits": split_counts,
        "sources": [],
    }
    for source in SOURCES:
        files = [source["file"]] if "file" in source else source["files"]
        manifest["sources"].append({
            "id": source["id"], "url": source["url"], "license": source["license"],
            "tier": source["tier"], "kind": source["kind"], "citation": source["citation"],
            "files": {name: {"sha256": file_sha256(os.path.join(RAW_DIR, name)),
                             "bytes": os.path.getsize(os.path.join(RAW_DIR, name))} for name in files},
            "samples": sum(1 for sample in meta if sample["source"] == source["id"]),
        })
    return manifest


def build(out_dir: str = PROCESSED_DIR) -> dict:
    """Parse, normalise and save the dataset in out_dir; returns the manifest."""
    os.makedirs(out_dir, exist_ok=True)
    uji_raw = parse_uji.parse_uji(os.path.join(RAW_DIR, "ujipenchars2.txt"))
    pendigits_raw = parse_pendigits.parse_pendigits([os.path.join(RAW_DIR, name) for name in SOURCES[1]["files"]])
    label_samples(uji_raw, SOURCES[0])
    label_samples(pendigits_raw, SOURCES[1])
    print(f"parsed: UJI {len(uji_raw)} samples, pendigits {len(pendigits_raw)} samples")

    # pendigits has real timing: it fits the speed model that times UJI
    pendigits = normalize_samples(pendigits_raw, measure_digit_stats(pendigits_raw))
    speed_model = fit_speed_model(pendigits)
    profile = speed_model["profile"]
    print(f"speed model: profile[0]={profile[0]:.1f} mid={profile[len(profile)//2]:.1f} end={profile[-1]:.1f} units/s, "
          f"curvature_k={speed_model['curvature_k']:.3f}")
    uji = normalize_samples(uji_raw, measure_digit_stats(uji_raw), speed_model)
    splits = split_by_source(uji, pendigits)
    meta, max_points = save_arrays(uji + pendigits, splits, out_dir)
    with open(os.path.join(out_dir, "meta.json"), "w") as file:
        json.dump(meta, file)
    with open(os.path.join(out_dir, "speed_model.json"), "w") as file:
        json.dump(speed_model, file)
    manifest = build_manifest(meta, splits)
    with open(os.path.join(out_dir, "manifest.json"), "w") as file:
        json.dump(manifest, file, indent=2)
    print(f"dataset: {len(meta)} samples, max {max_points} pts/sample")
    print(f"splits: train={manifest['splits']['train']} val={manifest['splits']['val']} test={manifest['splits']['test']}")
    print(f"chars: {len({sample['char'] for sample in meta})}")
    return manifest


def main() -> None:
    build()


if __name__ == "__main__":
    main()
