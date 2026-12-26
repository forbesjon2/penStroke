"""Checkpoints as released: one safetensors file per network, holding its weights and, as JSON in
the file's metadata, what the code needs to use it (settings, character list, length caps ...).
No pickle, so loading one runs no code; no optimizer or random state, so it is a third of the size.

    python -m src.weights results/checkpoints/hws-v2.3-large-final.pt out/hws-v2.3-large-final.safetensors

Every loader here goes through load_checkpoint(), which takes either kind, and the quantized copies
src/quantize.py writes (expanded back to float32). A path ending in .pt that doesn't
exist is looked for as .safetensors next to it, so code that names results/checkpoints/x.pt works
the same with the released x.safetensors in its place.
"""
from __future__ import annotations

import argparse
import json
import os

import torch

TRAINING_STATE_KEYS = ("model", "opt", "rng", "history")    # weights go in as tensors; training state stays out


def resolve_checkpoint_path(path: str) -> str:
    """The file to load for a checkpoint path: the path, or its released .safetensors twin."""
    if not os.path.exists(path) and path.endswith(".pt"):
        twin = path[:-len(".pt")] + ".safetensors"
        if os.path.exists(twin):
            return twin
    return path


def has_checkpoint(path: str) -> bool:
    return os.path.exists(resolve_checkpoint_path(path))


def load_checkpoint(path: str, device: str = "cpu") -> dict:
    """A checkpoint as a dict: "model" is the state dict, the rest as the trainer saved it."""
    path = resolve_checkpoint_path(path)
    if path.endswith(".safetensors"):
        return _load_safetensors(path, device)
    return torch.load(path, map_location=device, weights_only=False)


def _load_safetensors(path: str, device: str) -> dict:
    from safetensors import safe_open
    with safe_open(path, framework="pt", device="cpu") as file:
        metadata = file.metadata()
        tensors = {name: file.get_tensor(name) for name in file.keys()}  # noqa: SIM118 (not a dict)
    if "quantization" in metadata:          # a smaller copy (src/quantize.py): back to float32
        from src.quantize import dequantize_state
        tensors = dequantize_state(tensors, json.loads(metadata["quantization"]))
    settings = json.loads(metadata["checkpoint"])
    return {"model": {name: tensor.to(device) for name, tensor in tensors.items()}, **settings}


def save_released_copy(source: str, destination: str) -> dict:
    """Write the source checkpoint's weights and settings to destination (.safetensors); returns
    the settings written."""
    from safetensors.torch import save_file
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    settings = {key: value for key, value in checkpoint.items() if key not in TRAINING_STATE_KEYS}
    state = {name: tensor.detach().contiguous() for name, tensor in checkpoint["model"].items()}
    save_file(state, destination, metadata={"checkpoint": json.dumps(settings, ensure_ascii=False)})
    return settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("src", help="a checkpoint saved by training (.pt)")
    parser.add_argument("dst", help="where to write the released file (.safetensors)")
    args = parser.parse_args()
    settings = save_released_copy(args.src, args.dst)
    print(f"{args.dst}: {os.path.getsize(args.dst) / 1e6:.1f} MB, settings {sorted(settings)}")


if __name__ == "__main__":
    main()
