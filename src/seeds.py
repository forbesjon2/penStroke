"""Seeds that are the same in every process, so a given input always writes the same strokes."""
from __future__ import annotations

import zlib

import numpy as np


def hash_parts(*parts) -> int:
    """A 32-bit hash of the parts, the same in every process (the built-in hash() of a str is salted)."""
    return zlib.crc32("\x1f".join(map(str, parts)).encode("utf-8"))


def make_rng(seed: int, *parts) -> np.random.Generator:
    """A random generator for one seed and one named use (the parts), independent of other uses."""
    return np.random.default_rng([seed, hash_parts(*parts)])
