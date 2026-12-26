"""Where the repository keeps its data, checkpoints and results, and file helpers."""
from __future__ import annotations

import hashlib
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
SYMBOLS_DIR = os.path.join(PROJECT_ROOT, "data", "symbols")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
CHECKPOINT_DIR = os.path.join(RESULTS_DIR, "checkpoints")
V2_RESULTS_DIR = os.path.join(RESULTS_DIR, "v2")


def json_path_for(npz_path: str) -> str:
    """The .json that describes a .npz data file (they are always written as a pair)."""
    return npz_path.replace(".npz", ".json")


def file_sha256(path: str) -> str:
    """The file's sha256, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
