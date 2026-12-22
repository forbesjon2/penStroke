---
title: Penstroke
emoji: ✍️
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
python_version: "3.11"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Type text or math and watch it handwritten in pen strokes
models:
  - forbesjon2/penstroke
datasets:
  - forbesjon2/penstroke
tags:
  - handwriting
  - handwriting-synthesis
  - pen-strokes
---

# Penstroke demo

Type text or math and watch [Penstroke](https://huggingface.co/forbesjon2/penstroke) write it as
pen strokes, in the hand of one of 104 real writers. The model writes each character in the
writer's style from 16 of their own samples; layout places the characters and draws fraction
bars, root bars and overlines. You can download the strokes (points with timing) as JSON, or the
writing as a GIF.

Code: [github.com/forbesjon2/penStroke](https://github.com/forbesjon2/penStroke). This Space runs
a copy of the code's `src/` and the glyph bank's data; the weights come from the model repository.
Trained only on openly licensed data; see `CREDITS.md` for the attribution.
