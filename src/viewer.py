"""Sample viewer: browse processed samples by writer and character.

Generates a self-contained HTML page with inline SVGs (no server needed).
Usage: .venv/bin/python -m src.viewer [--out results/viewer.html]
"""
from __future__ import annotations

import argparse
import json
import os

from src.glyphbank.bank import CORE_CHARS, GlyphBank
from src.paths import RESULTS_DIR

HTML = """<!doctype html>
<meta charset="utf-8">
<title>Handwriting samples</title>
<style>
 body {{ font-family: system-ui, sans-serif; margin: 16px; background: #fff; color: #111; }}
 select {{ font-size: 15px; padding: 4px; margin-right: 12px; }}
 .grid {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; }}
 .cell {{ border: 1px solid #ddd; border-radius: 6px; padding: 4px; width: 130px; }}
 .cell b {{ font-size: 13px; color: #555; }}
 svg {{ display: block; }}
</style>
<h3>Online ink samples by writer</h3>
<label>Writer <select id="w"></select></label>
<label>Character <select id="c"><option value="*">all supported</option></select></label>
<div class="grid" id="grid"></div>
<script>
const DATA = {data};
const wSel = document.getElementById('w'), cSel = document.getElementById('c'), grid = document.getElementById('grid');
DATA.writers.forEach(w => wSel.add(new Option(w, w)));
DATA.chars.forEach(c => cSel.add(new Option(c, c)));
function svgFor(s) {{
  const pad = 40;
  let xmin=1e9,xmax=-1e9,ymin=1e9,ymax=-1e9;
  s.strokes.forEach(st => st.forEach(p => {{
    xmin=Math.min(xmin,p[0]);xmax=Math.max(xmax,p[0]);ymin=Math.min(ymin,p[1]);ymax=Math.max(ymax,p[1]);}}));
  const w = 120, h = Math.max(30, (ymax-ymin+2*pad)/(xmax-xmin+2*pad)*w);
  let paths = '';
  s.strokes.forEach(st => {{
    let d = 'M';
    st.forEach((p,i) => {{ d += (i? ' L':'') + (p[0]-xmin+pad).toFixed(1)+' '+(p[1]-ymin+pad).toFixed(1); }});
    paths += `<path d="${{d}}" fill="none" stroke="#1a1a2e" stroke-width="1.6" stroke-linecap="round"/>`;
  }});
  return `<svg width="${{w}}" height="${{h}}" viewBox="0 0 ${{xmax-xmin+2*pad}} ${{ymax-ymin+2*pad}}">${{paths}}
    <line x1="0" y1="${{0-ymin+pad}}" x2="${{xmax-xmin+2*pad}}" y2="${{0-ymin+pad}}" stroke="#bbb" stroke-dasharray="3 3" stroke-width="0.7"/></svg>`;
}}
function render() {{
  const w = wSel.value, c = cSel.value;
  grid.innerHTML = '';
  DATA.samples.filter(s => s.w===w && (c==='*' || s.c===c)).forEach(s => {{
    const div = document.createElement('div'); div.className='cell';
    div.innerHTML = `<b>${{s.c}} (${{s.rep}})</b>` + svgFor(s);
    grid.appendChild(div);
  }});
}}
wSel.onchange = render; cSel.onchange = render;
wSel.value = DATA.writers[0]; render();
</script>
"""


def collect_samples(bank: GlyphBank, writers: list[str]) -> list[dict]:
    """The writers' samples of core characters, as the page's JSON wants them."""
    samples = []
    for index, sample in enumerate(bank.samples):
        if sample["writer"] not in writers or sample["char"] not in CORE_CHARS:
            continue
        points, stroke_ids = bank.get_sample_points(index), bank.get_sample_stroke_ids(index)
        strokes = [[list(map(float, point)) for point in points[stroke_ids == stroke]]
                   for stroke in range(int(stroke_ids.max()) + 1)]
        samples.append({"w": sample["writer"], "c": sample["char"], "rep": sample["rep"], "strokes": strokes})
    return samples


def save_viewer(out_path: str, writer_count: int = 8) -> str:
    """Write the viewer page for the first writer_count UJI train writers to out_path."""
    bank = GlyphBank()
    writers = sorted({sample["writer"] for sample in bank.samples if sample["writer"].startswith("trn_UJI")})[:writer_count]
    samples = collect_samples(bank, writers)
    chars = sorted({sample["c"] for sample in samples})
    data = json.dumps({"writers": writers, "chars": chars, "samples": samples})
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as file:
        file.write(HTML.format(data=data))   # the template doubles its literal braces for format()
    print(f"wrote {out_path}: {len(samples)} samples, {len(writers)} writers")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(RESULTS_DIR, "viewer.html"))
    parser.add_argument("--writers", type=int, default=8)
    args = parser.parse_args()
    save_viewer(args.out, args.writers)
