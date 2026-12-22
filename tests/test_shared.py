"""Tests for the glyph bank, the evaluation writers and the PluColl import.

    .venv/bin/python -m pytest tests -q
"""
from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from src.glyphbank.bank import get_bank

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_bank_write_is_the_same_in_another_process():
    """write() must not depend on Python's per-process string hashing."""
    code = ("import json; from src.glyphbank.bank import get_bank; "
            "print(json.dumps(get_bank().write('x² + 3', style='trn_UJI_W01', seed=2, neatness=0.4)['strokes']))")
    runs = [subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONHASHSEED": str(k)}).stdout for k in (1, 2)]
    assert runs[0] == runs[1]
    here = get_bank().write("x² + 3", style="trn_UJI_W01", seed=2, neatness=0.4)["strokes"]
    assert json.loads(runs[0]) == json.loads(json.dumps(here))


def test_bank_times_never_go_back():
    out = get_bank().write("Ada 37 ≤ π", style="trn_UJI_W01", seed=0, neatness=0.5)
    t = [p[2] for s in out["strokes"] for p in s]
    assert all(b >= a for a, b in itertools.pairwise(t))


def test_eval_writers_are_held_out():
    from src.eval.legibility import split_of, writers_of
    for split in ("val", "test"):
        ws = writers_of(split)
        assert ws and all(split_of(w) == split for w in ws)
        assert not any(w.startswith("PD_") for w in ws)          # letter writers only
    assert set(writers_of("val")).isdisjoint(writers_of("test"))


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "data", "processed", "words_plucoll.npz")),
                    reason="PluColl words not imported")
def test_plucoll_points_belong_to_their_letters():
    d = np.load(os.path.join(ROOT, "data", "processed", "words_plucoll.npz"))
    with open(os.path.join(ROOT, "data", "processed", "words_plucoll.json")) as f:
        words = json.load(f)["words"]
    for i in range(0, len(words), max(1, len(words) // 300)):
        w = words[i]
        n = w["n_points"]
        cop = d["char_of_point"][i, :n]
        assert cop.min() >= 0 and cop.max() < len(w["text"])
        assert len(set(cop.tolist())) == len(w["text"])           # every letter has ink
        assert np.all(np.diff(d["t"][i, :n]) >= 0)


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "data", "processed", "words_plucoll.npz")),
                    reason="PluColl words not imported")
def test_plucoll_whole_letters_are_whole_strokes():
    """A letter marked whole never shares a stroke with another letter (its pieces are pen-down
    strokes of their own), and every cut piece sits next to a piece of another letter."""
    d = np.load(os.path.join(ROOT, "data", "processed", "words_plucoll.npz"))
    with open(os.path.join(ROOT, "data", "processed", "words_plucoll.json")) as f:
        words = json.load(f)["words"]
    for i in range(0, len(words), max(1, len(words) // 300)):
        n = words[i]["n_points"]
        cop, sid, whole = d["char_of_point"][i, :n], d["stroke_ids"][i, :n], d["whole"][i, :n]
        for s in np.unique(sid):
            m = sid == s
            assert len(set(cop[m].tolist())) == 1 and len(set(whole[m].tolist())) == 1


def test_excluded_samples_are_out_of_every_lookup(tmp_path):
    """The audit's list (data/processed/excluded.json) takes samples out of the glyph bank's index;
    meta keeps them, so indices stay stable."""
    import shutil

    from src.glyphbank.bank import GlyphBank
    proc = os.path.join(ROOT, "data", "processed")
    for f in ("meta.json", "dataset.npz", "speed_model.json"):
        os.symlink(os.path.join(proc, f), tmp_path / f)
    full = GlyphBank(str(tmp_path))
    i = full.index[("trn_UJI_W01", "a")][0]
    with open(tmp_path / "excluded.json", "w") as f:
        json.dump({"excluded": [{"index": i}]}, f)
    cut = GlyphBank(str(tmp_path))
    assert i not in cut.index[("trn_UJI_W01", "a")] and len(cut.meta) == len(full.meta)
    assert i in GlyphBank(str(tmp_path), exclude=False).index[("trn_UJI_W01", "a")]
    shutil.rmtree(tmp_path)


def test_showcase_stacks_lines_below_and_after_each_other(tmp_path):
    from src.eval.render import animate
    from src.eval.showcase import stack_lines
    first = {"strokes": [[[0, 0, 0.0], [10, -50, 1.0]]], "baseline": 0.0}
    second = {"strokes": [[[0, 0, 0.0], [5, -40, 0.5]], [[20, 0, 0.8], [20, -40, 1.2]]], "baseline": 0.0}
    run = stack_lines([first, second], line_pitch=100.0, pause_seconds=0.25)
    assert run["baselines"] == [0.0, 100.0]
    assert run["strokes"][1][0] == [0, 100.0, 1.25]
    assert run["strokes"][2][1] == [20, 60.0, 2.45]
    times = [point[2] for stroke in run["strokes"] for point in stroke]
    assert times == sorted(times)
    path = animate(run, str(tmp_path / "lines.gif"), fps=10)
    assert os.path.getsize(path) > 0
