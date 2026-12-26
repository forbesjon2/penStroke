"""Compare a 2.x model with the glyph bank on writers neither has trained on.

    python -m src.v2.evaluate --ckpt results/checkpoints/hws-v2.3-large-final.pt      # test split
    python -m src.v2.evaluate --ckpt ... --split val                                  # for tuning

1. Single characters (src/eval/legibility.py): each writer writes every character the judge
   knows, and the judge (src/eval/recognizer.py, trained on train-split writers only) reads it;
   so does the broad reader (src/v2/reader.py: "broad"), which knows more than the glyph bank's
   one design of each symbol.
   The v2 model writes its own characters directly; what layout composes (superscripts,
   subscripts, vulgar fractions, roots, accented letters, look-alikes such as Χ = X) goes
   through layout, as it would in use. Characters not in the 2.x set (charset.REMOVED_CHARS) aren't
   scored for it.
2. Words (src/eval/spacing.py): the spacing words, placed by v2 layout with the model's
   characters, with the glyph bank's characters, and by the glyph bank's own compositor.
3. Math through layout: every character the judge can read inside fractions, roots, scripts
   and overlines; and how the spanning strokes sit (each bar measured against what it covers).
4. A sheet of samples: results/v2/<name>-sheet.png.

The glyph bank's characters are the writer's own samples (and what it builds from them); the
v2 model has only 16 of those samples to go on, so on the core characters the bank is the
ceiling. Writes results/v2/<name>-<split>.json.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import re
import time
from dataclasses import replace

import numpy as np

from src.eval.legibility import ScoringSettings, WritingJob
from src.paths import V2_RESULTS_DIR
from src.write_options import WriteOptions

MATH = [r"\frac{3}{4}", r"\sqrt{x+1}", r"\frac{\sqrt{3}}{2}", r"x^{2} + y^{2} = r^{2}", r"\overline{AB}",
        r"\sqrt[3]{27} = 3", r"a_{n+1} = 2a_n", r"\frac{x - 1}{x + 2}", "√2 ≈ 1.41", "½ + ¼ = ¾",
        r"\sqrt{b^2 - 4ac}", r"\frac{\pi}{6}", r"A̅B̅ ⊥ \overline{CD}", r"y = \frac{1}{\sqrt{x}}"]
SHEET = ["quiz jump five", "Ada 37 x4", r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}", r"\sqrt{x+1} + \overline{AB}",
         "α + β = γ, ∑ ≤ ∞"]


# ---- the legibility harness's v2 writer (run in its worker processes) ---------------------------
def write_singles(job: WritingJob) -> list[tuple]:
    """[(char, strokes, stopped)] for src/eval/legibility.py: one per character of job.items and
    seed. stopped is False when the length cap ended the character."""
    from src.v2 import charset as cs2
    from src.v2.layout import compose, get_source
    from src.v2.sample import SamplingRequest
    settings = job.settings
    source = get_source("model", settings.checkpoint)
    chars = [char for char in job.items if not cs2.is_removed(char)]           # not in the 2.x set: not scored
    is_by_layout = {char: cs2.is_composed_by_layout(char) or cs2.is_assembled_by_layout(char) for char in chars}
    direct = [char for char in chars if source.can_write(char) and not is_by_layout[char]]
    via_layout = [char for char in chars if char not in direct and is_by_layout[char]]
    written = []
    for seed in settings.seeds:
        results = source.write_chars(direct, SamplingRequest(job.writer, seed, settings.neatness, tag="singles"))
        written += [(char, strokes, not info["capped"]) for char, (strokes, info) in zip(direct, results)]
        options = WriteOptions(style=job.writer, seed=seed, neatness=settings.neatness, backend="v2",
                               checkpoint=settings.checkpoint)
        for char in via_layout:
            try:
                items, _ = compose(char, options, source)
            except (ValueError, KeyError):
                continue
            strokes = [stroke for item in items for stroke in item.strokes]
            written.append((char, strokes, not any(info["capped"] for info in source.last_info)))
    return written


# ---- math through layout ------------------------------------------------------------------------
def write_math(job: WritingJob):
    """One writer: every expression of job.items with every seed, laid out. Runs in a worker."""
    import torch
    torch.set_num_threads(1)
    from src.v2.layout import compose
    settings = job.settings
    written = []
    for expression in job.items:
        for seed in settings.seeds:
            options = WriteOptions(style=job.writer, seed=seed, neatness=settings.neatness, backend=settings.kind,
                                   checkpoint=settings.checkpoint)
            items, metrics = compose(expression, options)
            written.append((expression, seed, [(item.label, [np.asarray(stroke) for stroke in item.strokes], item.scale,
                                                item.baseline, item.span) for item in items], metrics["cap_height"]))
    return job.writer, written


def check_bars(items, cap_height: float) -> list[dict]:
    """How each spanning stroke sits on what layout drew it to cover (Item.span): from x0 to x1
    or past both ends, and above it (root, overline) or between numerator and denominator
    (fraction). Measured on the drawn points, wobble included. items: [(label, strokes, span)]."""
    checks = []
    for label, strokes, span in items:
        if not label.startswith("bar:") or span is None:
            continue
        bar = np.concatenate([np.asarray(stroke, float) for stroke in strokes])
        left, top, right, _ = span
        check = {"kind": label[4:],
                 "covers": bool(bar[:, 0].min() <= left + 0.01 * cap_height and bar[:, 0].max() >= right - 0.01 * cap_height),
                 "overhang": float((bar[:, 0].max() - right) / cap_height)}
        if label in ("bar:root", "bar:over"):
            check["clear"] = bool(bar[:, 1].max() < top)
        elif label == "bar:frac":
            covered = [point for other_label, other_strokes, _ in items if not other_label.startswith("bar:")
                       for stroke in other_strokes for point in stroke if left <= point[0] <= right]
            bar_y = bar[:, 1].mean()
            check["clear"] = bool(any(point[1] < bar_y for point in covered) and any(point[1] > bar_y for point in covered))
        checks.append(check)
    return checks


def score_math(settings: ScoringSettings) -> dict:
    """The judge reading every character of the MATH expressions as layout placed them, and how
    the bars sit. settings.kind: "v2" or "v2-glyphbank"."""
    from src.eval.recognizer import Recognizer, is_read_as_same
    judge = Recognizer()
    known = set(judge.classes)
    jobs = [WritingJob(settings, writer, tuple(MATH)) for writer in settings.list_writers()]
    with mp.get_context("spawn").Pool(min(settings.worker_count, len(jobs))) as pool:
        written = pool.map(write_math, jobs)
    reads, checks = [], []
    for writer, rows in written:
        for expression, _, items, cap_height in rows:
            # a character drawn smaller or off the line (script, fraction) is read in its own frame
            chars = [(label, strokes, scale, baseline) for label, strokes, scale, baseline, _ in items
                     if label in known and label != "√"]
            readings = judge.recognize([([(stroke - np.array([0.0, baseline])) / scale for stroke in strokes], cap_height)
                                        for _, strokes, scale, baseline in chars]) if chars else []
            for (label, *_), reading in zip(chars, readings):
                reads.append({"writer": writer, "expr": expression, "char": label, "pred": reading,
                              "ok": is_read_as_same(reading, label)})
            checks += [{"writer": writer, "expr": expression, **check}
                       for check in check_bars([(label, strokes, span) for label, strokes, _, _, span in items], cap_height)]

    def get_share(kind, key):
        values = [check[key] for check in checks if check["kind"] == kind]
        return float(np.mean(values)) if values else None
    return {"chars": len(reads), "chars_read": float(np.mean([read["ok"] for read in reads])) if reads else None,
            "bars": {kind: {"n": sum(check["kind"] == kind for check in checks), "covers": get_share(kind, "covers"),
                            "clear": get_share(kind, "clear")} for kind in ("root", "frac", "over")},
            "reads": reads, "checks": checks}


# ---- sheet --------------------------------------------------------------------------------------
def save_sample_sheet(checkpoint: str, writers: list[str], path: str) -> str:
    """A sheet of the SHEET texts by each writer: v2 model and glyph bank through v2 layout, and
    the glyph bank's own compositor (seed 0, neatness 0.9)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for writer in writers:
        for text in SHEET:
            rows += collect_sheet_rows(checkpoint, writer, text)
    figure, axes = plt.subplots(len(rows), 1, figsize=(12, 1.25 * len(rows)))
    for axis, (title, items) in zip(axes, rows):
        for label, strokes in items:
            for stroke in strokes:
                stroke = np.asarray(stroke)
                axis.plot(stroke[:, 0], stroke[:, 1], "-", color="#b5332e" if label.startswith("bar:") else "#1a1a2e",
                          lw=1.4, solid_capstyle="round")
        axis.axhline(0, color="#ccc", lw=0.5, ls="--")
        axis.set_title(title, fontsize=8, loc="left")
        axis.set_aspect("equal")
        axis.invert_yaxis()
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=110, facecolor="white")
    plt.close(figure)
    return path


def collect_sheet_rows(checkpoint: str, writer: str, text: str) -> list[tuple]:
    """(title, [(label, strokes)]) rows of one text by one writer for the sample sheet."""
    from src.glyphbank.compositor import get_compositor
    from src.v2.layout import compose
    rows = []
    for backend in ("v2-glyphbank", "v2"):
        options = WriteOptions(style=writer, seed=0, neatness=0.9, backend=backend, checkpoint=checkpoint)
        try:
            items = [(item.label, item.strokes) for item in compose(text, options)[0]]
        except (ValueError, KeyError) as error:
            items = []
            print("sheet:", writer, text, backend, error)
        rows.append((f"{writer}  {'glyph bank' if backend == 'v2-glyphbank' else 'v2 model'} + v2 layout", items))
    if "\\" not in text:
        try:
            run = get_compositor().write(text, WriteOptions(style=writer, seed=0, neatness=0.9))
            rows.append((f"{writer}  glyph bank (its own compositor)", [("", [np.asarray(stroke)[:, :2] for stroke in run["strokes"]])]))
        except ValueError:
            pass
    return rows


def score_with_every_check(settings: ScoringSettings, chars: list[str]) -> dict:
    """Legibility, spacing and (for "v2" or "v2-glyphbank") math, for one writer kind."""
    from src.eval import legibility, spacing
    if settings.kind == "v2":
        legible = legibility.score_legibility(chars, settings)
        return {"chars": {key: legible[key] for key in ("overall", "groups", "per_char")},
                "words": spacing.score_spacing(settings)["summary"], "math": score_math(settings)}
    legible = legibility.score_legibility(chars, settings)
    layout_settings = replace(settings, kind="v2-glyphbank")
    return {"chars": {key: legible[key] for key in ("overall", "groups", "per_char")},
            "words": spacing.score_spacing(settings)["summary"],
            "words_layout_v2": spacing.score_spacing(layout_settings)["summary"],
            "math_layout_v2": score_math(layout_settings)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--seeds", default="0,1")
    parser.add_argument("--neatness", type=float, default=0.9)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip-bank", action="store_true", help="reuse the glyph bank's scores from an earlier run")
    args = parser.parse_args()
    from src import charset as cs
    from src.eval import legibility
    started = time.time()
    writers = legibility.list_split_writers(args.split)
    seeds = [int(seed) for seed in args.seeds.split(",")]
    name = re.sub(r"(-final)?\.(pt|safetensors)$", "", os.path.basename(args.ckpt))
    os.makedirs(V2_RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(V2_RESULTS_DIR, f"{name}-{args.split}.json")
    bank_path = os.path.join(V2_RESULTS_DIR, f"glyphbank-{args.split}.json")
    results = {"checkpoint": args.ckpt, "split": args.split, "writers": writers, "seeds": seeds, "neatness": args.neatness}
    settings = ScoringSettings("v2", args.ckpt, tuple(writers), tuple(seeds), args.neatness, args.workers, args.split)
    results["v2"] = score_with_every_check(settings, cs.list_all_chars())
    print(f"v2 done [{time.time() - started:.0f}s]", flush=True)
    if args.skip_bank and os.path.exists(bank_path):
        with open(bank_path) as file:
            results["glyphbank"] = json.load(file)
    else:
        results["glyphbank"] = score_with_every_check(replace(settings, kind="glyphbank", checkpoint=None), cs.list_all_chars())
        with open(bank_path, "w") as file:
            json.dump(results["glyphbank"], file, ensure_ascii=False, indent=1)
    print(f"glyph bank done [{time.time() - started:.0f}s]", flush=True)
    with open(out_path, "w") as file:
        json.dump(results, file, ensure_ascii=False, indent=1)
    results["sheet"] = save_sample_sheet(args.ckpt, writers[:2], os.path.join(V2_RESULTS_DIR, f"{name}-{args.split}-sheet.png"))
    print(describe_results(results))
    print(f"wrote {out_path} [{time.time() - started:.0f}s]")


def describe_results(res: dict) -> str:
    def pct(v):
        return f"{v:.1%}" if isinstance(v, float) else "-"
    lines = [f"split {res['split']}: {len(res['writers'])} writers, seeds {res['seeds']}, neatness {res['neatness']}",
             (f"{'':28s} {'chars legible':>13s} {'broad':>6s} {'core':>6s} {'math':>6s} {'supsub':>6s} {'greek':>6s} {'latin':>6s} "
             f"{'stopped':>7s} | {'words: letters read':>19s} {'readable':>8s} {'overlap':>7s}")]
    for key, label in (("v2", "v2 model"), ("glyphbank", "glyph bank")):
        if key not in res:
            continue
        c, w = res[key]["chars"], res[key]["words"]
        g = c["groups"]
        lines.append(f"{label:28s} {pct(c['overall']['lenient']):>13s} {pct(c['overall'].get('lenient_broad')):>6s} "
                     + " ".join(f"{pct(g.get(k, {}).get('lenient')):>6s}" for k in ("core", "math", "supsub", "greek", "latin"))
                     + f" {pct(c['overall']['stopped']):>7s} | {pct(w['letters_read']):>19s} {pct(w['readable']):>8s} "
                       f"{pct(w['overlapping']):>7s}")
    if "words_layout_v2" in res.get("glyphbank", {}):
        w = res["glyphbank"]["words_layout_v2"]
        lines.append(f"{'glyph bank + v2 layout':28s} {'':>13s} {'':>48s} | {pct(w['letters_read']):>19s} "
                     f"{pct(w['readable']):>8s} {pct(w['overlapping']):>7s}")
    for key, mk in (("v2", "math"), ("glyphbank", "math_layout_v2")):
        m = res.get(key, {}).get(mk)
        if m:
            b = m["bars"]
            lines.append(f"math via v2 layout, {key:10s}: chars read {pct(m['chars_read'])} ({m['chars']}); bars covering "
                         f"what they span / clear of it: root {pct(b['root']['covers'])} / {pct(b['root']['clear'])}, "
                         f"fraction {pct(b['frac']['covers'])} / {pct(b['frac']['clear'])}, overline "
                         f"{pct(b['over']['covers'])} / {pct(b['over']['clear'])}")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
