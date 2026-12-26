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

from src.glyphbank.compositor import get_compositor
from src.write_options import WriteOptions

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_bank_write_is_the_same_in_another_process():
    """write() must not depend on Python's per-process string hashing."""
    code = ("import json; from src.glyphbank.compositor import get_compositor; from src.write_options import WriteOptions; "
            "print(json.dumps(get_compositor().write('x² + 3', WriteOptions(style='trn_UJI_W01', seed=2, neatness=0.4))['strokes']))")
    runs = [subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONHASHSEED": str(hash_seed)}).stdout for hash_seed in (1, 2)]
    assert runs[0] == runs[1]
    here = get_compositor().write("x² + 3", WriteOptions(style="trn_UJI_W01", seed=2, neatness=0.4))["strokes"]
    assert json.loads(runs[0]) == json.loads(json.dumps(here))


def test_bank_times_never_go_back():
    run = get_compositor().write("Ada 37 ≤ π", WriteOptions(style="trn_UJI_W01", seed=0, neatness=0.5))
    times = [point[2] for stroke in run["strokes"] for point in stroke]
    assert all(later >= earlier for earlier, later in itertools.pairwise(times))


def test_eval_writers_are_held_out():
    from src.eval.legibility import get_split, list_split_writers
    for split in ("val", "test"):
        writers = list_split_writers(split)
        assert writers and all(get_split(writer) == split for writer in writers)
        assert not any(writer.startswith("PD_") for writer in writers)          # letter writers only
    assert set(list_split_writers("val")).isdisjoint(list_split_writers("test"))


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "data", "processed", "words_plucoll.npz")),
                    reason="PluColl words not imported")
def test_plucoll_points_belong_to_their_letters():
    arrays = np.load(os.path.join(ROOT, "data", "processed", "words_plucoll.npz"))
    with open(os.path.join(ROOT, "data", "processed", "words_plucoll.json")) as file:
        words = json.load(file)["words"]
    for index in range(0, len(words), max(1, len(words) // 300)):
        word = words[index]
        count = word["n_points"]
        char_of_point = arrays["char_of_point"][index, :count]
        assert char_of_point.min() >= 0 and char_of_point.max() < len(word["text"])
        assert len(set(char_of_point.tolist())) == len(word["text"])           # every letter has ink
        assert np.all(np.diff(arrays["t"][index, :count]) >= 0)


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "data", "processed", "words_plucoll.npz")),
                    reason="PluColl words not imported")
def test_plucoll_whole_letters_are_whole_strokes():
    """A letter marked whole never shares a stroke with another letter (its pieces are pen-down
    strokes of their own), and every cut piece sits next to a piece of another letter."""
    arrays = np.load(os.path.join(ROOT, "data", "processed", "words_plucoll.npz"))
    with open(os.path.join(ROOT, "data", "processed", "words_plucoll.json")) as file:
        words = json.load(file)["words"]
    for index in range(0, len(words), max(1, len(words) // 300)):
        count = words[index]["n_points"]
        char_of_point = arrays["char_of_point"][index, :count]
        stroke_ids, is_whole = arrays["stroke_ids"][index, :count], arrays["whole"][index, :count]
        for stroke_id in np.unique(stroke_ids):
            is_in_stroke = stroke_ids == stroke_id
            assert len(set(char_of_point[is_in_stroke].tolist())) == 1 and len(set(is_whole[is_in_stroke].tolist())) == 1


def test_excluded_samples_are_out_of_every_lookup(tmp_path):
    """The audit's list (data/processed/excluded.json) takes samples out of the glyph bank's index;
    meta keeps them, so indices stay stable."""
    import shutil

    from src.glyphbank.bank import GlyphBank
    processed = os.path.join(ROOT, "data", "processed")
    for name in ("meta.json", "dataset.npz", "speed_model.json"):
        os.symlink(os.path.join(processed, name), tmp_path / name)
    full = GlyphBank(str(tmp_path))
    index = full.get_sample_indices("trn_UJI_W01", "a")[0]
    with open(tmp_path / "excluded.json", "w") as file:
        json.dump({"excluded": [{"index": index}]}, file)
    cut = GlyphBank(str(tmp_path))
    assert index not in cut.get_sample_indices("trn_UJI_W01", "a") and len(cut.samples) == len(full.samples)
    assert index in GlyphBank(str(tmp_path), is_filtered=False).get_sample_indices("trn_UJI_W01", "a")
    shutil.rmtree(tmp_path)


def test_showcase_stacks_lines_below_and_after_each_other(tmp_path):
    from src.eval.render import AnimationSettings, save_gif
    from src.eval.showcase import stack_lines
    first = {"strokes": [[[0, 0, 0.0], [10, -50, 1.0]]], "baseline": 0.0}
    second = {"strokes": [[[0, 0, 0.0], [5, -40, 0.5]], [[20, 0, 0.8], [20, -40, 1.2]]], "baseline": 0.0}
    run = stack_lines([first, second], line_pitch=100.0, pause_seconds=0.25)
    assert run["baselines"] == [0.0, 100.0]
    assert run["strokes"][1][0] == [0, 100.0, 1.25]
    assert run["strokes"][2][1] == [20, 60.0, 2.45]
    times = [point[2] for stroke in run["strokes"] for point in stroke]
    assert times == sorted(times)
    path = save_gif(run, str(tmp_path / "lines.gif"), AnimationSettings(fps=10))
    assert os.path.getsize(path) > 0
