"""Rendering: PNG pictures, GIF animations and animated SVGs of written runs."""
from __future__ import annotations

from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

INK = 26                        # grey levels: frames are greyscale (small, fast GIFs)
PAPER = 255
RULE = 221                      # the baseline, faint
SUPERSAMPLE = 3                 # frames are drawn this many times larger, then reduced: smooth lines
MARGIN = 60.0                   # font units of paper around the writing
SVG_INK = 'fill="none" stroke="#1a1a2e" stroke-linecap="round" stroke-linejoin="round"'


@dataclass(frozen=True)
class AnimationSettings:
    """speed: 2 plays twice as fast as the pen wrote; hold_seconds: how long the finished
    writing stays before the GIF loops."""
    fps: int = 30
    speed: float = 1.0
    width_px: int = 900
    hold_seconds: float = 1.5
    line_px: float = 2.8


@dataclass(frozen=True)
class SvgSettings:
    width_px: int = 900
    speed: float = 1.0
    line_width: float = 14.0      # font units
    max_keyframes: int = 80       # per stroke


def save_runs_image(runs: list[dict], path: str, titles: list[str] | None = None) -> str:
    """Save the runs as one PNG, one row each, titled by `titles` or each run's "title"."""
    figure, axes = plt.subplots(len(runs), 1, figsize=(11, 2.6 * len(runs)))
    if len(runs) == 1:
        axes = [axes]
    points = [np.asarray(stroke)[:, :2] for run in runs for stroke in run["strokes"]]
    if points:
        x_min, y_min, x_max, y_max = measure_frame(points)
    else:
        x_min, x_max, y_min, y_max = 0, 1000, -1000, 0
    for index, (axis, run) in enumerate(zip(axes, runs)):
        title = titles[index] if titles and index < len(titles) else run.get("title", "")
        for stroke in run["strokes"]:
            stroke = np.array(stroke)
            axis.plot(stroke[:, 0], stroke[:, 1], "-", color="#1a1a2e", lw=1.6, solid_capstyle="round")
        axis.axhline(0, color="#999", lw=0.6, ls="--")
        axis.set_title(title, fontsize=10, loc="left")
        axis.set_xlim(x_min, x_max)
        axis.set_ylim(y_max, y_min)  # y-down
        axis.set_aspect("equal")
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def measure_frame(strokes: list[np.ndarray]) -> tuple[float, float, float, float]:
    """(x_min, y_min, x_max, y_max) of the strokes with MARGIN around them."""
    points = np.concatenate([stroke[:, :2] for stroke in strokes])
    return (points[:, 0].min() - MARGIN, points[:, 1].min() - MARGIN,
            points[:, 0].max() + MARGIN, points[:, 1].max() + MARGIN)


def list_pen_segments(strokes: list[np.ndarray], frame: tuple, scale: float) -> list[tuple]:
    """Every pen-down segment, in the order the pen draws it: (time it ends, start xy, end xy),
    in pixels of a canvas `scale` pixels a font unit whose corner is the frame's."""
    x_min, y_min = frame[0], frame[1]
    segments = []
    for stroke in strokes:
        pixels = [((x - x_min) * scale, (y - y_min) * scale) for x, y in stroke[:, :2]]
        segments += [(stroke[index, 2], pixels[max(index - 1, 0)], pixels[index]) for index in range(len(stroke))]
    segments.sort(key=lambda segment: segment[0])
    return segments


def save_gif(run: dict, path: str, settings: AnimationSettings = AnimationSettings()) -> str:
    """Save a GIF of the pen writing the run's strokes at the pen's own speed. A run of several
    lines lists every line's baseline in `baselines`."""
    strokes = [np.array(stroke, float) for stroke in run["strokes"]]
    if not strokes:
        raise ValueError("no strokes to animate")
    frame = measure_frame(strokes)
    x_min, y_min, x_max, y_max = frame
    scale = settings.width_px / (x_max - x_min)
    size = (settings.width_px, max(2, round((y_max - y_min) * scale)))
    canvas_scale = SUPERSAMPLE * scale
    canvas = Image.new("L", (size[0] * SUPERSAMPLE, size[1] * SUPERSAMPLE), PAPER)
    pen = ImageDraw.Draw(canvas)
    for baseline in run.get("baselines", [run.get("baseline", 0.0)]):
        baseline_y = (baseline - y_min) * canvas_scale
        for x in range(0, canvas.width, 12 * SUPERSAMPLE):
            pen.line([(x, baseline_y), (x + 6 * SUPERSAMPLE, baseline_y)], fill=RULE, width=SUPERSAMPLE)
    width = max(1, round(settings.line_px * SUPERSAMPLE))
    segments = list_pen_segments(strokes, frame, canvas_scale)
    total_time = segments[-1][0] / settings.speed
    frame_count = max(2, int(np.ceil(total_time * settings.fps)) + 1)
    frames, next_segment = [], 0
    for frame_number in range(frame_count):
        time_now = frame_number / settings.fps * settings.speed
        while next_segment < len(segments) and segments[next_segment][0] <= time_now:
            _, start, end = segments[next_segment]
            pen.line([start, end], fill=INK, width=width)
            radius = width / 2
            pen.ellipse([end[0] - radius, end[1] - radius, end[0] + radius, end[1] + radius], fill=INK)
            next_segment += 1
        frames.append(canvas.reduce(SUPERSAMPLE))
    durations = [int(1000 / settings.fps)] * (len(frames) - 1) + [int(1000 * settings.hold_seconds)]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    return path


def build_animated_svg(run: dict, settings: SvgSettings = SvgSettings()) -> str:
    """The run as an SVG in which the pen writes each stroke at its own recorded times (SMIL
    animation of the stroke's dash offset: no script, plays once when shown)."""
    strokes = [np.array(stroke, float) for stroke in run["strokes"]]
    if not strokes:
        raise ValueError("no strokes to animate")
    x_min, y_min, x_max, y_max = measure_frame(strokes)
    view_width, view_height = x_max - x_min, y_max - y_min
    parts = [(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x_min:.0f} {y_min:.0f} {view_width:.0f} {view_height:.0f}" '
              f'width="{settings.width_px}" height="{settings.width_px * view_height / view_width:.0f}" '
              f'style="background:#fff;max-width:100%;height:auto">'),
             f'<line x1="{x_min:.0f}" y1="0" x2="{x_max:.0f}" y2="0" stroke="#ddd" stroke-width="3" stroke-dasharray="30 30"/>']
    parts += [build_svg_stroke(stroke, settings) for stroke in strokes]
    parts.append("</svg>")
    return "".join(parts)


def build_svg_stroke(stroke: np.ndarray, settings: SvgSettings) -> str:
    """One stroke drawn over its recorded times; a dot appears at its time."""
    speed, line_width = settings.speed, settings.line_width
    begin = stroke[0, 2] / speed
    if len(stroke) == 1 or np.allclose(stroke[:, :2], stroke[0, :2]):     # a dot
        x, y = stroke[0, :2]
        return (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{line_width / 2:.1f}" fill="#1a1a2e" opacity="0">'
                f'<set attributeName="opacity" to="1" begin="{begin:.3f}s" fill="freeze"/></circle>')
    keep = np.unique(np.linspace(0, len(stroke) - 1, min(len(stroke), settings.max_keyframes)).round().astype(int))
    points = stroke[keep]
    lengths = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points[:, :2], axis=0).T))])
    total_length = max(lengths[-1], 1e-3)
    duration = max((points[-1, 2] - points[0, 2]) / speed, 1e-3)
    key_times = np.clip((points[:, 2] - points[0, 2]) / speed / duration, 0, 1)
    key_times = np.maximum.accumulate(key_times)
    key_times[0], key_times[-1] = 0.0, 1.0
    path = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in points[:, :2])
    offsets = ";".join(f"{total_length - length:.1f}" for length in lengths)
    times = ";".join(f"{key:.4f}" for key in key_times)
    return (f'<path d="{path}" {SVG_INK} stroke-width="{line_width}" stroke-dasharray="{total_length:.1f} {total_length + 1:.1f}" '
            f'stroke-dashoffset="{total_length:.1f}"><animate attributeName="stroke-dashoffset" values="{offsets}" '
            f'keyTimes="{times}" begin="{begin:.3f}s" dur="{duration:.3f}s" fill="freeze"/></path>')
