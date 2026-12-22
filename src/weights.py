"""Checkpoints as released: one safetensors file per network, holding its weights and, as JSON in
the file's metadata, what the code needs to use it (settings, character list, length caps ...).
No pickle, so loading one runs no code; no optimizer or random state, so it is a third of the size.

    python -m src.weights results/checkpoints/hws-v2.3-large-final.pt out/hws-v2.3-large-final.safetensors

Every loader here goes through load(), which takes either kind, and the quantized copies
src/quantize.py writes (expanded back to float32). A path ending in .pt that doesn't
exist is looked for as .safetensors next to it, so code that names results/checkpoints/x.pt works
the same with the released x.safetensors in its place.
"""
from __future__ import annotations

import argparse
import json
import os

import torch

DROP = ("model", "opt", "rng", "history")    # weights go in as tensors; training state stays out


def resolve(path: str) -> str:
    """The file to load for a checkpoint path: the path, or its released .safetensors twin."""
    if not os.path.exists(path) and path.endswith(".pt"):
        twin = path[:-len(".pt")] + ".safetensors"
        if os.path.exists(twin):
            return twin
    return path


def exists(path: str) -> bool:
    return os.path.exists(resolve(path))


def load(path: str, device: str = "cpu") -> dict:
    """A checkpoint as a dict: "model" is the state dict, the rest as the trainer saved it."""
    path = resolve(path)
    if path.endswith(".safetensors"):
        from safetensors import safe_open
        with safe_open(path, framework="pt", device="cpu") as f:
            metadata = f.metadata()
            tensors = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118 (not a dict)
        if "quantization" in metadata:          # a smaller copy (src/quantize.py): back to float32
            from src.quantize import dequantize_state
            tensors = dequantize_state(tensors, json.loads(metadata["quantization"]))
        meta = json.loads(metadata["checkpoint"])
        return {"model": {k: v.to(device) for k, v in tensors.items()}, **meta}
    return torch.load(path, map_location=device, weights_only=False)


def export(src: str, dst: str) -> dict:
    """Write src's weights and settings to dst (.safetensors); returns the settings written."""
    from safetensors.torch import save_file
    ck = torch.load(src, map_location="cpu", weights_only=False)
    meta = {k: v for k, v in ck.items() if k not in DROP}
    state = {k: v.detach().contiguous() for k, v in ck["model"].items()}
    save_file(state, dst, metadata={"checkpoint": json.dumps(meta, ensure_ascii=False)})
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="a checkpoint saved by training (.pt)")
    ap.add_argument("dst", help="where to write the released file (.safetensors)")
    args = ap.parse_args()
    meta = export(args.src, args.dst)
    print(f"{args.dst}: {os.path.getsize(args.dst) / 1e6:.1f} MB, settings {sorted(meta)}")


if __name__ == "__main__":
    main()
