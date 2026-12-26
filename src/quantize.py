"""Smaller copies of a released network: its weight matrices stored as 8-bit or 4-bit integers.

    python -m src.quantize results/checkpoints/hws-v2.3-large-final.pt \
        results/checkpoints/hws-v2.3-medium-int8-final.safetensors --bits 8
    python -m src.quantize results/checkpoints/hws-v2.3-large-final.pt \
        results/checkpoints/hws-v2.3-small-int4-final.safetensors --bits 4

Weight-only, symmetric quantization of the 2-D weights (the linear layers and the embedding
tables); biases and layer norms stay float32 (they are a few percent of the parameters).

* 8 bits: one scale per output row, values in -127..127.
* 4 bits: one scale per row and group of GROUP_SIZE inputs, values in -8..7, two to a byte.

Not every matrix takes it equally (measured on v2.3-large's validation loss, one part quantized
at a time): the mixture head ("mix", 26k of 7.4M weights) costs +0.042 at 8 bits and +0.26 at 4,
because its means are read against widths as small as e^-4; everything else together costs
under +0.002 at 8 bits. At 4 bits the embedding tables and the input projection cost +0.07
together, against +0.05 for all the Transformer blocks. So the heads stay float32 at either
size (FLOAT_PARTS), and a 4-bit copy keeps those tables at 8 bits (EIGHT_BIT_PARTS).

The file is a safetensors file like src/weights.py's, with the quantization in its metadata.
src/weights.load_checkpoint() expands it back to float32, so a copy runs like the original, on any device,
from the same code; what it saves is file size and download time, not compute. How much each copy
loses is measured by src/v2/quantized_scores.py.
"""
from __future__ import annotations

import argparse
import json
import os

import torch

GROUP_SIZE = 32
SUPPORTED_BITS = (8, 4)
QUANTIZED_SUFFIX = ".q"          # name.q: the integers; name.scale: their scales
FLOAT_PARTS = ("mix.", "pen.")                                    # output heads: kept float32
EIGHT_BIT_PARTS = ("char_emb.", "pos.", "ref_pos.", "in_proj.")   # at most 8 bits in a 4-bit copy


def get_storage_bits(name: str, tensor: torch.Tensor, bits: int) -> int | None:
    """The bits a tensor is stored at in a `bits` copy; None: float32."""
    is_matrix = tensor.dim() == 2 and tensor.is_floating_point() and name.endswith("weight")
    if not is_matrix or name.startswith(FLOAT_PARTS):
        return None
    return max(bits, 8) if name.startswith(EIGHT_BIT_PARTS) else bits


def quantize_state(state: dict[str, torch.Tensor], bits: int) -> tuple[dict[str, torch.Tensor], dict]:
    """(tensors to save, the record that load needs to expand them)."""
    if bits not in SUPPORTED_BITS:
        raise ValueError(f"bits must be one of {SUPPORTED_BITS}")
    tensors, layout = {}, {}
    for name, tensor in state.items():
        tensor = tensor.detach().float().cpu()
        tensor_bits = get_storage_bits(name, tensor, bits)
        if tensor_bits is None:
            tensors[name] = tensor.contiguous()
            continue
        integers, scales, group_size = _quantize_matrix(tensor, tensor_bits)
        tensors[name + QUANTIZED_SUFFIX] = integers
        tensors[name + ".scale"] = scales
        layout[name] = {"shape": list(tensor.shape), "group_size": group_size, "bits": tensor_bits}
    return tensors, {"bits": bits, "scheme": "symmetric, weight-only", "float32": list(FLOAT_PARTS),
                     "eight_bit_in_four_bit_copy": list(EIGHT_BIT_PARTS), "tensors": layout}


def dequantize_state(tensors: dict[str, torch.Tensor], record: dict) -> dict[str, torch.Tensor]:
    """The float32 state dict back from quantize_state's output."""
    stored_parts = {name + suffix for name in record["tensors"] for suffix in (QUANTIZED_SUFFIX, ".scale")}
    state = {name: tensor for name, tensor in tensors.items() if name not in stored_parts}
    for name, layout in record["tensors"].items():
        layout = {**layout, "bits": layout.get("bits", record["bits"])}     # older copies: one size for all
        state[name] = _dequantize_matrix(tensors[name + QUANTIZED_SUFFIX], tensors[name + ".scale"], layout)
    return state


def _quantize_matrix(matrix: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    rows, columns = matrix.shape
    if bits == 8:
        scales = (matrix.abs().amax(1, keepdim=True) / 127).clamp(min=1e-12)
        integers = torch.round(matrix / scales).clamp(-127, 127).to(torch.int8)
        return integers, scales.half(), columns
    group_size = min(GROUP_SIZE, columns + columns % 2)          # even, so values pair into bytes
    padded_columns = -(-columns // group_size) * group_size
    padded = torch.zeros(rows, padded_columns)
    padded[:, :columns] = matrix
    groups = padded.view(rows, padded_columns // group_size, group_size)
    scales = (groups.abs().amax(2, keepdim=True) / 7).clamp(min=1e-12)
    integers = torch.round(groups / scales).clamp(-8, 7).to(torch.int16).view(rows, padded_columns) + 8
    packed = (integers[:, 0::2] | (integers[:, 1::2] << 4)).to(torch.uint8)
    return packed, scales.squeeze(2).half(), group_size


def _dequantize_matrix(integers: torch.Tensor, scales: torch.Tensor, layout: dict) -> torch.Tensor:
    rows, columns = layout["shape"]
    if layout["bits"] == 8:
        return integers.float() * scales.float()
    group_size = layout["group_size"]
    low, high = (integers & 0x0F).to(torch.int16) - 8, (integers >> 4).to(torch.int16) - 8
    values = torch.stack([low, high], 2).view(rows, -1).float()
    groups = values.view(rows, -1, group_size) * scales.float().unsqueeze(2)
    return groups.view(rows, -1)[:, :columns].contiguous()


def save_quantized_copy(source_path: str, out_path: str, bits: int) -> dict:
    """Write source_path's network (a training checkpoint or a released file) with its weights
    quantized to `bits`; returns the settings written."""
    from safetensors.torch import save_file

    from src import weights
    checkpoint = weights.load_checkpoint(source_path)
    tensors, record = quantize_state(checkpoint["model"], bits)
    record["source"] = os.path.basename(weights.resolve_checkpoint_path(source_path))
    settings = {key: value for key, value in checkpoint.items() if key not in weights.TRAINING_STATE_KEYS}
    save_file(tensors, out_path, metadata={"checkpoint": json.dumps(settings, ensure_ascii=False),
                                           "quantization": json.dumps(record)})
    return settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="a checkpoint (.pt) or released file (.safetensors)")
    parser.add_argument("out", help="the quantized copy (.safetensors)")
    parser.add_argument("--bits", type=int, choices=SUPPORTED_BITS, required=True)
    args = parser.parse_args()
    from src import weights
    save_quantized_copy(args.source, args.out, args.bits)
    source_size = os.path.getsize(weights.resolve_checkpoint_path(args.source))
    print(f"{args.out}: {os.path.getsize(args.out) / 1e6:.1f} MB ({args.bits}-bit; source {source_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
