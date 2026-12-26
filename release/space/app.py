"""Penstroke on Hugging Face Spaces: type some text, pick a writer, and watch it being written.

The model writes each character in the chosen writer's style from 16 of their own samples, and
layout places the characters and draws fraction bars, root bars and overlines. The glyph bank
writes with the writer's own recorded characters instead, without a model. Everything comes out
as pen strokes with timing, which the page plays back at the pen's own speed or faster.

Code: https://github.com/forbesjon2/penStroke    Weights: https://huggingface.co/forbesjon2/penstroke
"""
from __future__ import annotations

import base64
import json
import os
import tempfile

import gradio as gr
from huggingface_hub import hf_hub_download

from src.eval.legibility import list_split_writers
from src.eval.render import AnimationSettings, SvgSettings, build_animated_svg, save_gif
from src.glyphbank.bank import get_bank
from src.hws import write
from src.write_options import WriteOptions

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_REPO = "forbesjon2/penstroke"
MODEL_VERSION = "v2.3"
CHECKPOINT_DIR = os.path.join(ROOT, "results", "checkpoints")
MODEL_FILES = {                 # size name -> file in the model repo
    "large": f"hws-{MODEL_VERSION}-large-final.safetensors",
    "medium (8-bit copy)": f"hws-{MODEL_VERSION}-medium-int8-final.safetensors",
    "small (4-bit copy)": f"hws-{MODEL_VERSION}-small-int4-final.safetensors",
}
GLYPH_BANK = "glyph bank (the writer's own samples, no model)"
DEFAULT_WRITER = "trn_UJI_W01"
MAX_TEXT_LENGTH = 80
EXAMPLES = [
    ["Hello, world!"],
    [r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}"],
    ["∀ε > 0 ∃δ > 0: |x − a| < δ"],
    ["E = mc²,  a² + b² = c²"],
    [r"\int_0^1 x^2 dx = \frac{1}{3}"],
    ["α + β = γ,  ∑ ≤ ∞"],
    ["The quick brown fox jumps over the lazy dog"],
]


def download_models() -> dict[str, str]:
    """Each model size's label (with its file size) -> its local path, downloaded once."""
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    labelled = {}
    for size_name, filename in MODEL_FILES.items():
        path = os.path.join(CHECKPOINT_DIR, filename)
        if not os.path.exists(path):
            path = hf_hub_download(MODEL_REPO, filename, local_dir=CHECKPOINT_DIR)
        labelled[f"{MODEL_VERSION} {size_name}, {os.path.getsize(path) / 1e6:.1f} MB"] = path
    return labelled


def list_writer_choices() -> list[tuple[str, str]]:
    """(label, writer id) for every writer: letter writers first, the ones no model saw marked."""
    unseen = set(list_split_writers("test", has_letters=False))
    letter_writers = {writer for split in ("train", "val", "test") for writer in list_split_writers(split)}

    def get_label(writer: str) -> str:
        kind = "letters" if writer in letter_writers else "digits only in the glyph bank"
        return f"{writer} ({kind}{', never seen in training' if writer in unseen else ''})"
    writers = sorted(get_bank().writers, key=lambda writer: (writer not in letter_writers, writer))
    return [(get_label(writer), writer) for writer in writers]


MODEL_PATHS = download_models()


def build_drawing_html(run: dict, playback_speed: float) -> str:
    """The run as an animated SVG in an <img>: each new image starts its own clock, so the pen
    always starts from the beginning (Gradio patches HTML in place, and an inline <svg> it
    patched kept the old one's clock: strokes appeared half drawn)."""
    svg = build_animated_svg(run, SvgSettings(speed=playback_speed)).encode()
    source = "data:image/svg+xml;base64," + base64.b64encode(svg).decode()
    return f'<img class="penstroke" alt="the text, handwritten" src="{source}" style="width:100%;max-width:1100px">'


def write_text(text: str, writer: str, model_label: str, neatness: float, seed: float,
               playback_speed: float) -> tuple[str, dict, str]:
    """(the animated writing as HTML, the run for the GIF button, a JSON file of the strokes).
    Gradio passes each input box as its own argument, hence six."""
    text = (text or "").strip()
    if not text:
        raise gr.Error("Type something to write.")
    if len(text) > MAX_TEXT_LENGTH:
        raise gr.Error(f"Up to {MAX_TEXT_LENGTH} characters at a time, please.")
    try:
        if model_label == GLYPH_BANK:
            options = WriteOptions(style=writer, seed=int(seed), neatness=neatness, backend="glyphbank")
        else:
            options = WriteOptions(style=writer, seed=int(seed), neatness=neatness, backend="v2",
                                   checkpoint=MODEL_PATHS[model_label])
        run = write(text, options)
    except (ValueError, KeyError) as error:
        raise gr.Error(f"Can't write that: {error}") from None
    strokes_path = os.path.join(tempfile.mkdtemp(), "penstroke-strokes.json")
    with open(strokes_path, "w") as file:
        json.dump({"text": text, "writer": writer, "model": model_label, "seed": int(seed), "neatness": neatness,
                   "strokes": run["strokes"], "units": "font units, baseline 0, y down; t in seconds"}, file)
    return build_drawing_html(run, playback_speed), {"strokes": run["strokes"], "speed": playback_speed}, strokes_path


def save_run_gif(run: dict | None) -> str:
    """Save the last run as a GIF at its playback speed; its path for the download box."""
    if not run or not run.get("strokes"):
        raise gr.Error("Write something first.")
    path = os.path.join(tempfile.mkdtemp(), "penstroke.gif")
    return save_gif(run, path, AnimationSettings(speed=run.get("speed", 1.0)))


with gr.Blocks(title="Penstroke: handwriting as pen strokes") as demo:
    gr.Markdown(
        "# Penstroke\n"
        "Handwriting as **pen strokes with timing**, not pixels. Type text or math (Unicode or LaTeX: `\\frac`, "
        "`\\sqrt`, `^`, `_`, `\\overline`), pick one of 104 real writers, and watch it written "
        f"stroke by stroke. The model is Penstroke {MODEL_VERSION}; the 8-bit and 4-bit copies are the same model, smaller. "
        "[Code](https://github.com/forbesjon2/penStroke) · [Model](https://huggingface.co/forbesjon2/penstroke) · "
        "[Data](https://huggingface.co/datasets/forbesjon2/penstroke)")
    with gr.Row():
        with gr.Column(scale=3):
            text_box = gr.Textbox(label="Text", value=r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}", max_lines=1)
            with gr.Row():
                writer_box = gr.Dropdown(list_writer_choices(), value=DEFAULT_WRITER, label="Writer")
                model_box = gr.Dropdown([*MODEL_PATHS, GLYPH_BANK], value=next(iter(MODEL_PATHS)), label="Model")
            with gr.Row():
                neatness_box = gr.Slider(0, 1, value=0.7, step=0.05, label="Neatness (variety ↔ tidiness)")
                seed_box = gr.Number(value=0, precision=0, label="Seed")
                speed_box = gr.Slider(0.5, 4, value=2, step=0.5, label="Playback speed (1 = the pen's own)")
            write_button = gr.Button("Write", variant="primary")
        with gr.Column(scale=1):
            gr.Examples(EXAMPLES, inputs=[text_box], label="Try")
    drawing = gr.HTML(label="Writing")
    last_run = gr.State()
    with gr.Row():
        gif_button = gr.Button("Make a GIF")
        gif_file = gr.File(label="GIF")
        strokes_file = gr.File(label="Strokes (JSON)")
    gr.Markdown(
        "Trained only on openly licensed data (UJI Pen Characters, Pendigits, PluColl: CC BY 4.0; Omniglot: MIT). "
        "Writers marked *never seen in training* were held out: the model writes them from 16 of their samples. "
        "Credits: [CREDITS.md](https://github.com/forbesjon2/penStroke/blob/main/CREDITS.md).")
    inputs = [text_box, writer_box, model_box, neatness_box, seed_box, speed_box]
    write_button.click(write_text, inputs, [drawing, last_run, strokes_file])
    text_box.submit(write_text, inputs, [drawing, last_run, strokes_file])
    gif_button.click(save_run_gif, [last_run], [gif_file])
    demo.load(write_text, inputs, [drawing, last_run, strokes_file])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch()
