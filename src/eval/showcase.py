"""The animation on the README and the model card: the model writing lines of characters, one
line after another, in one writer's hand.

    python -m src.eval.showcase --checkpoint results/checkpoints/hws-v2.3-large-final.pt \
        --out results/v2/penstroke-v2.3.gif
"""
from __future__ import annotations

import argparse

from src.eval.render import AnimationSettings, save_gif
from src.hws import write
from src.write_options import WriteOptions

SHOWCASE_LINES = (
    "0 1 2 3 4 5 6 7 8 9",
    "a b c d e f g h A B C D E",
    "α β γ θ λ π σ Σ ∫ ∞ √x",        # a root covers what follows it: √x, not a bare √
    "+ − × ÷ = ≤ ≥ ≠ ≈ → ∂",
)
LINE_PITCH_IN_CAP_HEIGHTS = 1.9
PAUSE_BETWEEN_LINES_SECONDS = 0.3
NEATNESS = 0.9                       # as the legibility scores are measured (src/v2/evaluate.py)


def stack_lines(line_runs: list[dict], line_pitch: float, pause_seconds: float) -> dict:
    """One run made of several written lines: each line sits `line_pitch` below the last and is
    written `pause_seconds` after the last one ends."""
    strokes, baselines, start_time = [], [], 0.0
    for line_number, run in enumerate(line_runs):
        offset = line_number * line_pitch
        line_strokes = [[[x, y + offset, t + start_time] for x, y, t in stroke] for stroke in run["strokes"]]
        strokes += line_strokes
        baselines.append(run["baseline"] + offset)
        start_time = max(point[2] for stroke in line_strokes for point in stroke) + pause_seconds
    return {"strokes": strokes, "baseline": baselines[0], "baselines": baselines}


def write_showcase(lines: tuple[str, ...], options: WriteOptions) -> dict:
    """Write each line with the options and stack the lines into one run."""
    line_runs = [write(line, options) for line in lines]
    cap_height = max(run["cap_height"] for run in line_runs)
    return stack_lines(line_runs, LINE_PITCH_IN_CAP_HEIGHTS * cap_height, PAUSE_BETWEEN_LINES_SECONDS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="the GIF to write")
    parser.add_argument("--checkpoint", default=None, help="model file (default: the newest full model)")
    parser.add_argument("--style", default="trn_UJI_W01", help="the writer")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--neatness", type=float, default=NEATNESS, help="0 (sloppy) to 1 (neat)")
    # the speed model is fitted to Pendigits' recorded 0.1 s a point, about 13 times slower than
    # PluColl's 100 Hz pen: 10 plays at about a real hand's pace
    parser.add_argument("--speed", type=float, default=10.0, help="playback speed (1 = the modelled pen's)")
    args = parser.parse_args()
    options = WriteOptions(style=args.style, seed=args.seed, neatness=args.neatness, backend="v2",
                           checkpoint=args.checkpoint)
    run = write_showcase(SHOWCASE_LINES, options)
    print(save_gif(run, args.out, AnimationSettings(speed=args.speed)))


if __name__ == "__main__":
    main()
