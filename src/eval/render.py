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


def animate(run: dict, path: str, fps: int = 30, speed: float = 1.0,
            frame_w: int = 900, pad: float = 60.0) -> str:
    """Animate a run's strokes at the pen's own speed; save GIF."""
    strokes = [np.array(st) for st in run["strokes"]]
    if not strokes:
        raise ValueError("no strokes to animate")
    allp = np.concatenate([s[:, :2] for s in strokes])
    xmin, xmax = allp[:, 0].min() - pad, allp[:, 0].max() + pad
    ymin, ymax = allp[:, 1].min() - pad, allp[:, 1].max() + pad
    total_t = max(s[:, 2].max() for s in strokes) / speed
    n_frames = max(2, int(total_t * fps))
    images = []
    for f in range(n_frames):
        t_now = (f + 1) / fps * speed
        fig = plt.figure(figsize=(frame_w / 100, (ymax - ymin) / (xmax - xmin) * frame_w / 100 + 0.4))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymax, ymin)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.axhline(0, color="#ddd", lw=0.5, ls="--")
        for s in strokes:
            m = s[:, 2] <= t_now
            if m.any():
                ax.plot(s[m, 0], s[m, 1], "-", color="#1a1a2e", lw=2.0, solid_capstyle="round")
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        plt.close(fig)
        images.append(Image.fromarray(buf))
    images[0].save(path, save_all=True, append_images=images[1:], duration=int(1000 / fps), loop=0)
    return path