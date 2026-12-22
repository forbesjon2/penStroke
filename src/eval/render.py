"""Rendering: PNG figures and GIF animations of generated runs."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def render_runs(runs: list[dict], path: str, titles: list[str] | None = None,
                pad: float = 60.0, show_real: list[dict] | None = None) -> str:
    """Render generated runs (and optionally real samples) as stacked PNG."""
    n_rows = len(runs) + (len(show_real) if show_real else 0)
    fig, axes = plt.subplots(n_rows, 1, figsize=(11, 2.6 * n_rows))
    if n_rows == 1:
        axes = [axes]
    all_pts = [np.array(p) for r in runs for st in r["strokes"] for p in [np.array(st)[:, :2]]]
    if show_real:
        all_pts += [np.array(st)[:, :2] for r in show_real for st in r]
    if all_pts:
        allp = np.concatenate(all_pts)
        xmin, xmax = allp[:, 0].min() - pad, allp[:, 0].max() + pad
        ymin, ymax = allp[:, 1].min() - pad, allp[:, 1].max() + pad
    else:
        xmin, xmax, ymin, ymax = 0, 1000, -1000, 0
    rows = []
    if show_real:
        rows += [(f"real: {t}", r) for t, r in zip(titles or [], show_real)] if titles else []
    for i, r in enumerate(runs):
        t = titles[i] if titles and i < len(titles) else r.get("title", "")
        rows.append((t, r["strokes"]))
    for ax, (title, strokes) in zip(axes, rows):
        for st in strokes:
            a = np.array(st)
            ax.plot(a[:, 0], a[:, 1], "-", color="#1a1a2e", lw=1.6, solid_capstyle="round")
        ax.axhline(0, color="#999", lw=0.6, ls="--")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymax, ymin)  # y-down
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


INK = 26                        # grey levels: frames are greyscale (small, fast GIFs)
PAPER = 255
RULE = 221                      # the baseline, faint
SUPERSAMPLE = 3                 # frames are drawn this many times larger, then reduced: smooth lines


def _bounds(strokes: list[np.ndarray], pad: float) -> tuple[float, float, float, float]:
    points = np.concatenate([stroke[:, :2] for stroke in strokes])
    return (points[:, 0].min() - pad, points[:, 1].min() - pad, points[:, 0].max() + pad, points[:, 1].max() + pad)


def animate(run: dict, path: str, fps: int = 30, speed: float = 1.0,
            frame_w: int = 900, pad: float = 60.0, hold: float = 1.5, line_px: float = 2.8) -> str:
    """Animate a run's strokes at the pen's own speed (speed=2 plays twice as fast); save a GIF
    that holds the finished writing for `hold` seconds before it loops. A run of several lines
    lists every line's baseline in `baselines`."""
    from PIL import ImageDraw
    strokes = [np.array(st, float) for st in run["strokes"]]
    if not strokes:
        raise ValueError("no strokes to animate")
    x_min, y_min, x_max, y_max = _bounds(strokes, pad)
    scale = frame_w / (x_max - x_min)
    size = (frame_w, max(2, round((y_max - y_min) * scale)))
    big = SUPERSAMPLE * scale
    canvas = Image.new("L", (size[0] * SUPERSAMPLE, size[1] * SUPERSAMPLE), PAPER)
    pen = ImageDraw.Draw(canvas)
    for baseline in run.get("baselines", [run.get("baseline", 0.0)]):
        baseline_y = (baseline - y_min) * big
        for x in range(0, canvas.width, 12 * SUPERSAMPLE):
            pen.line([(x, baseline_y), (x + 6 * SUPERSAMPLE, baseline_y)], fill=RULE, width=SUPERSAMPLE)
    width = max(1, round(line_px * SUPERSAMPLE))
    # every pen-down segment, in the order the pen draws it: (time it ends, start xy, end xy)
    segments = []
    for stroke in strokes:
        xy = [((x - x_min) * big, (y - y_min) * big) for x, y in stroke[:, :2]]
        segments += [(stroke[k, 2], xy[max(k - 1, 0)], xy[k]) for k in range(len(stroke))]
    segments.sort(key=lambda segment: segment[0])
    total_time = segments[-1][0] / speed
    frame_count = max(2, int(np.ceil(total_time * fps)) + 1)
    frames, next_segment = [], 0
    for frame in range(frame_count):
        time_now = frame / fps * speed
        while next_segment < len(segments) and segments[next_segment][0] <= time_now:
            _, start, end = segments[next_segment]
            pen.line([start, end], fill=INK, width=width)
            radius = width / 2
            pen.ellipse([end[0] - radius, end[1] - radius, end[0] + radius, end[1] + radius], fill=INK)
            next_segment += 1
        frames.append(canvas.reduce(SUPERSAMPLE))
    durations = [int(1000 / fps)] * (len(frames) - 1) + [int(1000 * hold)]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    return path


def animated_svg(run: dict, width_px: int = 900, pad: float = 60.0, speed: float = 1.0,
                 line_units: float = 14.0, max_keys: int = 80) -> str:
    """The run as an SVG in which the pen writes each stroke at its own recorded times (SMIL
    animation of the stroke's dash offset: no script, plays once when shown)."""
    strokes = [np.array(st, float) for st in run["strokes"]]
    if not strokes:
        raise ValueError("no strokes to animate")
    x_min, y_min, x_max, y_max = _bounds(strokes, pad)
    view_w, view_h = x_max - x_min, y_max - y_min
    parts = [(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x_min:.0f} {y_min:.0f} {view_w:.0f} {view_h:.0f}" '
              f'width="{width_px}" height="{width_px * view_h / view_w:.0f}" style="background:#fff;max-width:100%;height:auto">'),
             f'<line x1="{x_min:.0f}" y1="0" x2="{x_max:.0f}" y2="0" stroke="#ddd" stroke-width="3" stroke-dasharray="30 30"/>']
    ink = 'fill="none" stroke="#1a1a2e" stroke-linecap="round" stroke-linejoin="round"'
    for stroke in strokes:
        parts.append(_svg_stroke(stroke, speed, line_units, max_keys, ink))
    parts.append("</svg>")
    return "".join(parts)


def _svg_stroke(stroke: np.ndarray, speed: float, line_units: float, max_keys: int, ink: str) -> str:
    begin = stroke[0, 2] / speed
    if len(stroke) == 1 or np.allclose(stroke[:, :2], stroke[0, :2]):     # a dot
        x, y = stroke[0, :2]
        return (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{line_units / 2:.1f}" fill="#1a1a2e" opacity="0">'
                f'<set attributeName="opacity" to="1" begin="{begin:.3f}s" fill="freeze"/></circle>')
    keep = np.unique(np.linspace(0, len(stroke) - 1, min(len(stroke), max_keys)).round().astype(int))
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
    return (f'<path d="{path}" {ink} stroke-width="{line_units}" stroke-dasharray="{total_length:.1f} {total_length + 1:.1f}" '
            f'stroke-dashoffset="{total_length:.1f}"><animate attributeName="stroke-dashoffset" values="{offsets}" '
            f'keyTimes="{times}" begin="{begin:.3f}s" dur="{duration:.3f}s" fill="freeze"/></path>')
