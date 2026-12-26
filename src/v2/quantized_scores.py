"""How much the quantized copies of a model (src/quantize.py) lose against the model itself.

    python -m src.v2.evaluate --ckpt results/checkpoints/hws-v2.3-large-final.pt
    python -m src.v2.evaluate --ckpt results/checkpoints/hws-v2.3-medium-int8-final.safetensors --skip-bank
    python -m src.v2.evaluate --ckpt results/checkpoints/hws-v2.3-small-int4-final.safetensors --skip-bank
    python -m src.v2.quantized_scores --data data/processed/v2_chars-2.2.npz \
        results/checkpoints/hws-v2.3-large-final.pt results/checkpoints/hws-v2.3-medium-int8-final.safetensors \
        results/checkpoints/hws-v2.3-small-int4-final.safetensors

The first checkpoint is the reference. For each:

1. File size, as released (a training checkpoint counts at its released, float32 size).
2. Validation loss on the fixed val-split batches src/v2/train.py validates on (writers the
   model never trained on): the model's own measure and the most sensitive one. A copy's extra
   loss is what quantization cost it.
3. Legibility on the test split, from src/v2/evaluate.py's results/v2/<name>-test.json (run it
   first, as above): the judge's and the broad reader's reading of single characters, words read
   and math through layout, the same numbers as the model card.

Writes results/v2/quantized-<reference name>.json and prints a Markdown table.
"""
from __future__ import annotations

import argparse
import json
import os
import re

from src.v2 import data as D

OUT = os.path.join(D.ROOT, "results", "v2")


def model_name(checkpoint_path: str) -> str:
    return re.sub(r"(-final)?\.(pt|safetensors)$", "", os.path.basename(checkpoint_path))


def released_size_mb(checkpoint_path: str) -> float:
    """The file's size; a training checkpoint's is that of its float32 weights alone."""
    from src import weights
    resolved = weights.resolve(checkpoint_path)
    if resolved.endswith(".safetensors"):
        return os.path.getsize(resolved) / 1e6
    state = weights.load(resolved)["model"]
    return sum(tensor.numel() * 4 for tensor in state.values()) / 1e6


def validation_loss(checkpoint_path: str, data_path: str, device: str) -> dict:
    """Mean loss (and its parts) over src/v2/train.py's fixed validation batches."""
    import torch

    from src import weights
    from src.v2 import train
    from src.v2.model import CharWriter
    checkpoint = weights.load(checkpoint_path)
    model = CharWriter(**checkpoint["cfg"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    char_index = {c: i for i, c in enumerate(checkpoint["chars"])}
    char_data = D.CharData(data_path, data_path.replace(".npz", ".json"))
    batches = train.val_batches(char_data, checkpoint["stats"], char_index)
    totals = {"val_loss": 0.0, "val_offset_nll": 0.0, "val_pen_ce": 0.0}
    with torch.no_grad():
        for batch in batches:
            loss, parts = train.loss_fn(model, train.to_device(batch, device))
            totals["val_loss"] += float(loss)
            totals["val_offset_nll"] += parts["offset_nll"]
            totals["val_pen_ce"] += parts["pen_ce"]
    return {name: total / len(batches) for name, total in totals.items()}


def legibility_summary(checkpoint_path: str, split: str = "test") -> dict | None:
    """The headline numbers of src/v2/evaluate.py's result for this checkpoint, if it has run."""
    path = os.path.join(OUT, f"{model_name(checkpoint_path)}-{split}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        result = json.load(f)["v2"]
    overall, groups = result["chars"]["overall"], result["chars"]["groups"]
    return {"chars_legible": overall["lenient"], "broad": overall.get("lenient_broad"),
            **{group: groups.get(group, {}).get("lenient") for group in ("core", "math", "supsub", "greek", "latin")},
            "stopped": overall["stopped"], "word_letters_read": result["words"]["letters_read"],
            "words_readable": result["words"]["readable"], "math_chars_read": result["math"]["chars_read"]}


def score_all(checkpoint_paths: list[str], data_path: str, device: str) -> dict:
    rows = []
    for path in checkpoint_paths:
        rows.append({"name": model_name(path), "file_mb": released_size_mb(path),
                     **validation_loss(path, data_path, device), "legibility": legibility_summary(path)})
        print(f"scored {rows[-1]['name']}: val loss {rows[-1]['val_loss']:.4f}", flush=True)
    reference = rows[0]
    for row in rows:
        row["extra_val_loss"] = row["val_loss"] - reference["val_loss"]
    return {"reference": reference["name"], "data": os.path.basename(data_path), "models": rows}


def markdown_table(scores: dict) -> str:
    def percent(value):
        return f"{value:.1%}" if isinstance(value, float) else "–"
    lines = ["| | file | val loss | extra loss | chars legible | broad | math | Greek | words readable | math chars read |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for row in scores["models"]:
        legibility = row["legibility"] or {}
        lines.append(f"| {row['name']} | {row['file_mb']:.1f} MB | {row['val_loss']:.4f} | {row['extra_val_loss']:+.4f} | "
                     f"{percent(legibility.get('chars_legible'))} | {percent(legibility.get('broad'))} | "
                     f"{percent(legibility.get('math'))} | {percent(legibility.get('greek'))} | "
                     f"{percent(legibility.get('words_readable'))} | {percent(legibility.get('math_chars_read'))} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+", help="the reference model first, then its copies")
    parser.add_argument("--data", required=True, help="the training data (for its val-split writers)")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    scores = score_all(args.checkpoints, args.data, args.device)
    out_path = os.path.join(OUT, f"quantized-{scores['reference']}.json")
    with open(out_path, "w") as f:
        json.dump(scores, f, ensure_ascii=False, indent=1)
    print(markdown_table(scores))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
