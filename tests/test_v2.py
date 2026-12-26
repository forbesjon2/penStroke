"""Tests for the 2.x line (src/v2): data encoding, the model's cache and caps, and layout.

    .venv/bin/python -m pytest tests -q
"""
from __future__ import annotations

import itertools
import json
import os

import numpy as np
import pytest
import torch

from src.glyphbank import compositor
from src.glyphbank.bank import get_bank
from src.glyphbank.symbols import GlyphRequest
from src.paths import PROCESSED_DIR, json_path_for
from src.v2 import layout
from src.v2.char_data import CharData, SamplingShares, TrainingSampler
from src.v2.data import draw_bank_glyph
from src.v2.encoding import (
    CAP_MIN,
    MAX_POINTS,
    decode_points,
    encode_strokes,
    get_length_cap,
    measure_density,
)
from src.v2.model import (
    INPUT_WIDTH,
    MOVE_DOWN,
    MOVE_FIRST,
    MOVE_JUMP,
    PEN_CONTINUES,
    PEN_ENDS,
    PEN_LIFTS,
    CharWriter,
    ModelConfig,
    StyleSamples,
)
from src.v2.sample import SamplingRequest
from src.write_options import WriteOptions

WRITER = "trn_UJI_W09"          # a test-split letter writer
FONT_UNITS_PER_CAP = 700


# ---- data ---------------------------------------------------------------------------------------
def test_encode_decode_round_trip():
    strokes = [np.array([[0.0, 0.0], [10.0, -5.0], [20.0, -7.0]]), np.array([[5.0, -50.0]]),
               np.array([[30.0, 0.0], [31.0, 2.0]])]
    encoded = encode_strokes(strokes)
    assert encoded.kinds.tolist() == [MOVE_FIRST, MOVE_DOWN, MOVE_DOWN, MOVE_JUMP, MOVE_JUMP, MOVE_DOWN]
    assert encoded.states.tolist() == [PEN_CONTINUES, PEN_CONTINUES, PEN_LIFTS, PEN_LIFTS, PEN_CONTINUES, PEN_ENDS]
    np.testing.assert_allclose(np.cumsum(encoded.moves, 0), encoded.points)
    decoded = decode_points(encoded.points, encoded.kinds)
    assert len(decoded) == 3 and all(np.allclose(back, original) for back, original in zip(decoded, strokes))


def test_caps_scale_with_density_and_stay_in_bounds():
    caps = {"a": 100.0, ".": 3.0}
    assert get_length_cap(caps, "a", 1.0) == 100
    assert get_length_cap(caps, "a", 2.0) == 200
    assert get_length_cap(caps, "a", 5.0) == MAX_POINTS
    assert get_length_cap(caps, ".", 1.0) == CAP_MIN
    assert measure_density([("a", 50), ("b", 100)], {"a": 50.0, "b": 50.0}) == pytest.approx(1.5)


def test_check_mark_ends_at_its_top():
    strokes = draw_bank_glyph(get_bank(), GlyphRequest(WRITER, 0, 0, 0.5), "√")
    assert len(strokes) == 1
    stroke = strokes[0]
    assert stroke[-1, 1] <= stroke[:, 1].min() + 0.03 * FONT_UNITS_PER_CAP     # ends at (about) its highest point
    assert stroke[:, 0].min() == pytest.approx(0.0)


# ---- model --------------------------------------------------------------------------------------
def make_tiny_model(char_count=5):
    torch.manual_seed(0)
    config = ModelConfig(char_count, width=32, head_count=4, layer_count=2, feed_forward_width=64,
                         style_layer_count=1, mixture_count=3, max_length=40, style_sample_length=12, dropout=0.0)
    return CharWriter(config).eval()


def test_cached_steps_match_the_full_pass():
    model = make_tiny_model()
    rows = torch.randn(2, 7, INPUT_WIDTH)
    condition = torch.randn(2, 32)
    with torch.no_grad():
        full = model(rows, condition)
        cache = model.make_decode_cache()
        steps = torch.stack([model.step(rows[:, position:position + 1], condition, cache) for position in range(7)], 1)
    torch.testing.assert_close(full, steps, atol=1e-5, rtol=1e-4)


def test_style_ignores_padding_and_order():
    model = make_tiny_model()
    rows = torch.randn(1, 3, 12, 3)
    lengths = torch.tensor([[12, 5, 8]])
    chars = torch.tensor([[1, 2, 3]])
    is_valid = torch.tensor([[True, True, True]])
    with torch.no_grad():
        plain = model.encode_style(StyleSamples(rows, lengths, chars, is_valid))
        padded_rows = rows.clone()
        padded_rows[0, 1, 5:] = 99.0                                          # padding past a sample's length
        padded = model.encode_style(StyleSamples(padded_rows, lengths, chars, is_valid))
        order = [2, 0, 1]
        reordered = model.encode_style(StyleSamples(rows[:, order], lengths[:, order], chars[:, order], is_valid))
        # a sample marked invalid doesn't count
        with_invalid = model.encode_style(StyleSamples(
            torch.cat([rows, torch.randn(1, 1, 12, 3)], 1), torch.cat([lengths, torch.tensor([[12]])], 1),
            torch.cat([chars, torch.tensor([[4]])], 1), torch.tensor([[True, True, True, False]])))
    torch.testing.assert_close(plain, padded)
    torch.testing.assert_close(plain, reordered, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(plain, with_invalid, atol=1e-5, rtol=1e-4)


@pytest.fixture()
def tiny_checkpoint(tmp_path):
    chars = ["a", "b", "1", "√", "/"]
    config = ModelConfig(len(chars), width=32, head_count=4, layer_count=2, feed_forward_width=64,
                         style_layer_count=1, mixture_count=3, max_length=258, style_sample_length=96)
    model = CharWriter(config)
    path = tmp_path / "hws-v2.99-final.pt"
    torch.save({"model": model.state_dict(), "cfg": config.to_stored(), "chars": chars,
                "stats": {"mean": [[0, 0]] * 3, "std": [[30, 30]] * 3},
                "caps": dict.fromkeys(chars, 30.0), "char_median": dict.fromkeys(chars, 40.0)}, path)
    return str(path)


def test_untrained_model_is_stopped_by_the_cap(tiny_checkpoint):
    from src.v2.sample import ModelWriter
    writer = ModelWriter(tiny_checkpoint)
    chars = ["a", "b", "1"] * 4
    written = writer.write_chars(chars, SamplingRequest(WRITER, seed=0, neatness=0.5))
    _, density = writer.get_style(WRITER)
    for (strokes, info), char in zip(written, chars):
        assert info["points"] <= get_length_cap(writer.caps, char, density)
        assert sum(len(stroke) for stroke in strokes) == info["points"]
    again = writer.write_chars(chars, SamplingRequest(WRITER, seed=0, neatness=0.5))
    assert all(len(first[0]) == len(second[0]) and all(np.array_equal(x, y) for x, y in zip(first[0], second[0]))
               for first, second in zip(written, again))


# ---- layout -------------------------------------------------------------------------------------
def test_parse_latex_and_unicode():
    tree = layout.parse(r"\frac{a}{\sqrt[3]{x}} + x^{2}_n")
    assert isinstance(tree.items[0], layout.FractionNode)
    assert isinstance(tree.items[0].denominator, layout.GroupNode)
    assert isinstance(tree.items[0].denominator.items[0], layout.RootNode)
    unicode_tree = layout.parse("√(x+1)A̅B̅x²³½")
    kinds = [type(node).__name__ for node in unicode_tree.items]
    assert kinds == ["RootNode", "LineNode", "CharNode", "ScriptNode", "SlashedFractionNode"]
    assert [node.char for node in unicode_tree.items[0].body.items] == ["x", "+", "1"]   # parentheses dropped
    assert [node.char for node in unicode_tree.items[1].body.items] == ["A", "B"]        # one overline for the run
    assert [node.char for node in unicode_tree.items[3].body.items] == ["2", "3"]
    with pytest.raises(ValueError):
        layout.parse(r"\nosuchcommand{x}")
    with pytest.raises(ValueError):
        layout.parse(r"\frac{a}{b")


def bank_options(seed=0, neatness=0.9):
    return WriteOptions(WRITER, seed, neatness, backend="v2-glyphbank")


def model_options(checkpoint):
    return WriteOptions(WRITER, 0, 0.9, backend="v2", checkpoint=checkpoint)


def compose_from_bank(text, seed=0):
    items, metrics = layout.compose(text, bank_options(seed))
    return items, metrics["cap_height"]


def measure_ink_box(items):
    points = np.concatenate([stroke for item in items for stroke in item.strokes])
    return points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max()


def is_bar(item) -> bool:
    return item.label.startswith("bar")


def test_root_bar_spans_the_radicand():
    from src.v2.evaluate import check_bars
    for text in (r"\sqrt{x+1}", r"\sqrt{b^2 - 4ac}", r"\sqrt{\frac{1}{2}}", r"\sqrt[3]{27} = 3"):
        items, cap_height = compose_from_bank(text)
        bar_position = [item.label for item in items].index("bar:root")
        check, bar = items[bar_position - 1], items[bar_position]
        assert check.label == "√" and bar.is_joined                             # one pen stroke with the check
        np.testing.assert_allclose(bar.strokes[0][0], check.strokes[-1][-1])
        radicand = [item for item in items[bar_position + 1:] if not is_bar(item)][:1 + text.count("+") * 2]
        radicand_left = measure_ink_box(radicand)[0]
        assert bar.span[0] <= radicand_left + 1e-6
        (bar_check,) = check_bars([(bar.label, bar.strokes, bar.span)], cap_height)
        assert bar_check["covers"] and bar_check["clear"] and bar_check["overhang"] > 0
        assert check.strokes[-1][:, 1].max() >= bar.span[3] - 0.05 * cap_height  # the check reaches its bottom
    written = layout.write(r"\sqrt{x}", bank_options())
    assert len(written["strokes"]) == 1 + sum(len(strokes) for label, strokes in written["items"] if label == "x")


def test_fraction_bar_between_and_wider():
    items, cap_height = compose_from_bank(r"\frac{x - 1}{2}")
    bar_position = [item.label for item in items].index("bar:frac")
    bar = items[bar_position].strokes[0]
    numerator_left, _, numerator_right, numerator_bottom = measure_ink_box(items[:bar_position])
    denominator_left, denominator_top, denominator_right, _ = measure_ink_box(items[bar_position + 1:])
    bar_y = bar[:, 1].mean()
    assert numerator_bottom < bar_y < denominator_top
    assert bar[:, 0].min() < min(numerator_left, denominator_left)
    assert bar[:, 0].max() > max(numerator_right, denominator_right)
    assert np.ptp(bar[:, 1]) < 0.1 * cap_height                                  # roughly level


def test_overline_spans_its_run():
    for text in (r"\overline{AB}", "A̅B̅"):
        items, cap_height = compose_from_bank(text)
        bars = [item for item in items if item.label == "bar:over"]
        assert len(bars) == 1
        left, top, right, _ = measure_ink_box([item for item in items if not is_bar(item)])
        bar = bars[0].strokes[0]
        assert bar[:, 0].min() < left + 0.05 * cap_height and bar[:, 0].max() > right - 0.05 * cap_height
        assert bar[:, 1].max() < top


def test_plain_text_spacing_matches_the_bank_rule():
    items, _ = compose_from_bank("cab 37")
    spans = [(points[:, 0].min(), points[:, 0].max()) for points in (np.concatenate(item.strokes) for item in items)]
    gaps = [right_span[0] - left_span[1] for left_span, right_span in itertools.pairwise(spans)]
    assert all(gap == pytest.approx(compositor.CHAR_GAP, abs=1e-6) for position, gap in enumerate(gaps) if position != 2)
    assert gaps[2] > compositor.CHAR_GAP + 0.5 * get_bank().measure_style(WRITER).median_digit_width


def test_write_is_deterministic_and_timed_in_order():
    text = r"x^2 + \frac{1}{2}"
    first = layout.write(text, bank_options(seed=3, neatness=0.7))
    second = layout.write(text, bank_options(seed=3, neatness=0.7))
    assert first["strokes"] == second["strokes"]
    times = [point[2] for stroke in first["strokes"] for point in stroke]
    assert all(later >= earlier for earlier, later in itertools.pairwise(times))
    other_seed = layout.write(text, bank_options(seed=4, neatness=0.7))
    assert first["strokes"] != other_seed["strokes"]


def test_model_source_through_layout(tiny_checkpoint):
    items, _ = layout.compose(r"\sqrt{ab} / 1", model_options(tiny_checkpoint))
    assert [item.label for item in items][:5] == ["√", "bar:root", "a", "b", "/"]
    with pytest.raises(ValueError):
        layout.compose("z", model_options(tiny_checkpoint))


# the released 2.x data (README, "Download"); tests that read it skip without it
CHARS_PATH = os.path.join(PROCESSED_DIR, "v2_chars-2.2.npz")
needs_data = pytest.mark.skipif(not os.path.exists(CHARS_PATH), reason="2.x data not downloaded")


def save_tiny_generated_set(path, char_id, writer_id):
    points = np.zeros((3, MAX_POINTS, 2), np.float32)
    points[:, :2] = [[0, 0], [100, -100]]
    stroke_ids = np.full((3, MAX_POINTS), -1, np.int16)
    stroke_ids[:, :2] = 0
    np.savez(path, pts=points, sids=stroke_ids, n=np.full(3, 2, np.int32), char=np.full(3, char_id, np.int32),
             writer=np.full(3, writer_id, np.int32), own=np.zeros(3, bool))


@needs_data
def test_generated_characters_are_mixed_in_at_their_share(tmp_path):
    char_data = CharData(CHARS_PATH)
    char_id = char_data.chars.index("a")
    writer_id = next(writer for writer in char_data.list_writers_in("train") if char_data.has_samples(writer, char_id))
    generated_path = tmp_path / "gen.npz"
    save_tiny_generated_set(generated_path, char_id, writer_id)
    with_generated = CharData(CHARS_PATH, str(generated_path))
    split_index = {"chars": {"core": {char_id: [writer_id]}}, "pools": {writer_id: {"core": [char_id]}}}
    for share, expected in ((0.0, 0.0), (1.0, 1.0)):
        sampler = TrainingSampler(with_generated, SamplingShares(generated_share=share))
        picked = [index for seed in range(40)
                  for index in sampler.pick_group(np.random.default_rng(seed), split_index, 4)[0]]
        assert np.mean([index >= with_generated.sample_count for index in picked]) == expected
        assert all(with_generated.get_char_id(index) == char_id for index in picked)
    # generated ones aren't in the data pool
    assert (len(with_generated.get_sample_indices(writer_id, char_id))
            == len(char_data.get_sample_indices(writer_id, char_id)))


def test_stroke_helpers():
    from src.strokes import resample_stroke, smooth_stroke, thin_strokes
    line = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0], [6, 0]], float)
    thinned = thin_strokes([line], 3)[0]
    assert thinned[0].tolist() == [0, 0] and thinned[-1].tolist() == [6, 0] and len(thinned) == 3
    resampled = resample_stroke(np.array([[0, 0], [10, 0], [10, 10]], float), 2.0)
    assert np.allclose(np.hypot(*np.diff(resampled, axis=0).T), 2.0)             # even steps along the path
    stair = np.array([[0, 0], [1, 0], [1, 1], [2, 1], [2, 2], [3, 2]], float)
    smoothed = smooth_stroke(stair)
    assert (smoothed[0] == stair[0]).all() and (smoothed[-1] == stair[-1]).all()
    assert np.abs(np.diff(smoothed, 2, axis=0)).sum() < np.abs(np.diff(stair, 2, axis=0)).sum()


EXTRA_PATH = os.path.join(PROCESSED_DIR, "v2_extra.npz")


@pytest.mark.skipif(not os.path.exists(EXTRA_PATH), reason="extra sources not built")
def test_build_with_extra_writers(tmp_path):
    """The extra sources join as their own writers, in their own split, as own samples."""
    from src.v2 import data
    with open(json_path_for(EXTRA_PATH)) as file:
        extra_info = json.load(file)
    out_path = str(tmp_path / "chars.npz")
    info = data.build(out_path, extra=EXTRA_PATH)
    char_data = CharData(out_path)
    for writer in (extra_info["writers"][0], extra_info["writers"][-1]):
        writer_id = char_data.writers.index(writer)
        assert info["split"][writer] == extra_info["split"][writer]
        indices = [index for indices in char_data.get_samples_by_char(writer_id).values() for index in indices]
        assert indices and all(char_data.is_own(index) for index in indices)
    assert info["manifest"]["extra"]["npz_sha256"] == extra_info["manifest"]["npz_sha256"]
    extra_writer_ids = {char_data.writers.index(writer) for writer in extra_info["writers"]}
    assert not set(char_data.list_writers_in("test")) & extra_writer_ids


# ---- accents and look-alikes by layout, characters from pen paths, focus -------------------------
def test_charset_composes_accents_and_look_alikes():
    from src.v2 import charset as cs2
    assert cs2.get_accent_parts("é") == ("e", "́")
    assert cs2.get_accent_parts("Ǫ́") == ("O", "̨́")
    assert cs2.get_accent_parts("ø") is None and cs2.get_accent_parts("e") is None
    assert cs2.WRITTEN_AS["Χ"] == "X" and cs2.WRITTEN_AS["∑"] == "Σ" and "ℓ" not in cs2.WRITTEN_AS
    vocab = set(cs2.list_model_chars())
    assert not {"é", "Ñ", "ç", "Χ", "∑", "Α"} & vocab
    assert {"e", "N", "c", "X", "Σ", "A", "ø", "ß"} <= vocab


def test_layout_places_accents_on_the_model_base(tiny_checkpoint):
    tree = layout.parse("á ∕")
    options = model_options(tiny_checkpoint)
    assert layout.list_asked_chars(tree, options, is_composing=True) == ["a", "/"]
    assert layout.list_asked_chars(tree, options, is_composing=False) == ["á", "∕"]
    items, _ = layout.compose("á", options)
    source = layout.get_source("model", tiny_checkpoint)
    base = source.write_chars(["a"], SamplingRequest(WRITER, 0, 0.9, tag="á"))[0][0]
    strokes = items[0].strokes
    assert items[0].label == "á" and len(strokes) > len(base)
    body, accent = np.concatenate(strokes[:len(base)]), np.concatenate(strokes[len(base):])
    assert accent[:, 1].max() < body[:, 1].min()                  # above the letter's ink
    margin = 0.1 * FONT_UNITS_PER_CAP
    assert body[:, 0].min() - margin < accent[:, 0].mean() < body[:, 0].max() + margin


def test_layout_assembles_divide_from_the_minus_and_dots():
    asked = []
    glyphs = {"−": [np.array([[0.0, -300.0], [200.0, -300.0]])], ".": [np.array([[0.0, 0.0], [6.0, 4.0]])]}

    def next_glyph(char):
        asked.append(char)
        return glyphs[char]
    strokes = layout.Layout(bank_options(), next_glyph, is_composing=True).get_char_strokes("÷")
    assert asked == ["−", ".", "."] and len(strokes) == 3
    bar, top_dot, bottom_dot = strokes
    for dot, side in ((top_dot, -1), (bottom_dot, 1)):
        center = (dot.min(0) + dot.max(0)) / 2
        assert center[0] == pytest.approx(100.0)                                   # over the bar's middle
        assert side * (center[1] - bar[:, 1].mean()) > 0.15 * get_bank().measure_style(WRITER).cap_height


def test_layout_assembles_times_from_the_letter_x():
    asked = []

    def next_glyph(char):
        asked.append(char)
        return [np.array([[0.0, -400.0], [300.0, 0.0]]), np.array([[300.0, -400.0], [0.0, 0.0]])]
    composer = layout.Layout(bank_options(), next_glyph, is_composing=True)
    strokes = composer.get_char_strokes("×")
    points = np.concatenate(strokes)
    assert asked == ["x"] and len(strokes) == 2
    assert np.ptp(points[:, 1]) == pytest.approx(layout.TIMES_HEIGHT * composer.cap_height)
    assert points[:, 1].mean() == pytest.approx(-layout.AXIS * composer.cap_height)    # on the math axis
    assert points[:, 0].min() == pytest.approx(0.0)


def test_derive_transforms_keep_the_usual_direction():
    from src.v2.derive import apply_transforms
    v_shape = np.array([[0, 0], [50, 100], [100, 0]], float)       # a V, drawn left to right
    turned = apply_transforms([v_shape], ("rot180",))[0]            # an upside-down V, still left to right
    assert turned[0, 0] < turned[-1, 0] and turned[1, 1] < turned[0, 1]
    bar = np.array([[0, 0], [100, 0]], float)
    mirrored = apply_transforms([bar], ("mirror",))[0]
    assert mirrored[0, 0] < mirrored[-1, 0]
    upright = apply_transforms([bar], (("rot", -90),))[0]           # turned upright: drawn top to bottom
    assert upright[0, 1] < upright[-1, 1]
    dotted_i = [np.array([[0, -300], [0, 0]], float), np.array([[0, -420], [3, -418]], float)]
    assert len(apply_transforms(dotted_i, ("nodot",))) == 1


def test_derive_recipes_from_pen_paths():
    from src.v2.derive import RecipeMaker
    dash = [np.array([[0, 0], [30, 2], [60, -1], [90, 1], [120, 0]], float)]
    capital_a = [np.array([[0, 0], [60, -350], [120, -700], [180, -350], [240, 0]], float),
                 np.array([[60, -350], [180, -350]], float)]
    colon = [np.array([[0, -300], [3, -297]], float), np.array([[0, 0], [3, 3]], float)]
    own_samples = {"-": [dash], ".": [[np.array([[0, 0], [4, 3]], float)]], ":": [colon], "A": [capital_a]}
    maker = RecipeMaker(own_samples, np.random.default_rng(0))
    plus_minus, _ = maker.make("±")
    assert len(plus_minus) == 3                                    # "+" (two dashes) over a dash
    assert plus_minus[2][:, 1].mean() > max(plus_minus[0][:, 1].max(), plus_minus[1][:, 1].max())
    divide, _ = maker.make("÷")
    assert len(divide) == 3 and {len(stroke) for stroke in divide} >= {2}
    for_all, _ = maker.make("∀")
    points = np.concatenate(for_all)
    middle = (points[:, 0].min() + points[:, 0].max()) / 2
    assert for_all[0][np.argmax(for_all[0][:, 1]), 0] == pytest.approx(middle, abs=0.2 * np.ptp(points[:, 0]))
    assert maker.make("∫") is None                                 # no S, s, f or j
    assert not maker.can_make("Σ") and maker.can_make("+") and maker.can_make("≈") is False


@needs_data
def test_focus_characters_are_picked_at_their_share():
    char_data = CharData(CHARS_PATH)
    char_a, char_b = char_data.chars.index("a"), char_data.chars.index("b")
    writer_id = next(writer for writer in char_data.list_writers_in("train")
                     if char_data.has_samples(writer, char_a) and char_data.has_samples(writer, char_b))
    split_index = {"chars": {"core": {char_a: [writer_id], char_b: [writer_id]}},
                   "pools": {writer_id: {"core": [char_a, char_b]}},
                   "focus": [(char_b, [writer_id])], "focus_pools": {writer_id: [char_b]}}
    for share, low, high in ((1.0, 1.0, 1.0), (0.0, 0.3, 0.7)):
        sampler = TrainingSampler(char_data, SamplingShares(focus_share=share))
        picked = [char_data.get_char_id(index) for seed in range(30)
                  for index in sampler.pick_group(np.random.default_rng(seed), split_index, 8)[0]]
        assert low <= np.mean(np.array(picked) == char_b) <= high


def test_removed_characters_are_not_written(tiny_checkpoint):
    from src.v2 import charset as cs2
    assert cs2.is_removed("ł") and cs2.is_removed("ð") and not cs2.is_removed("ø") and not cs2.is_removed("é")
    assert not {"ł", "Ŀ", "ſ", "ℵ"} & set(cs2.list_model_chars())
    with pytest.raises(ValueError):
        layout.compose("ał", model_options(tiny_checkpoint))


def test_reader_forms_are_known_and_drawn_where_they_sit():
    from src import charset as cs
    from src.v2.reader import FORMS, FormDrawer
    usual_extent = (-500.0, 250.0)
    assert set(FORMS) <= set(cs.list_all_chars())
    drawer = FormDrawer(30.0, np.random.default_rng(0))
    for char, forms in FORMS.items():
        for form in forms:
            top, bottom = form[2] if len(form) > 2 else usual_extent
            points = np.concatenate(drawer.draw(form, usual_extent))
            height = bottom - top
            assert top - 0.35 * height < points[:, 1].min(), (char, points[:, 1].min())
            assert points[:, 1].max() < bottom + 0.35 * height, (char, points[:, 1].max())
            assert points[:, 0].min() == 0.0


def test_preallocated_cache_writes_the_same(tiny_checkpoint, monkeypatch):
    from src.v2 import sample
    writer = sample.ModelWriter(tiny_checkpoint)
    chars = [char for char in "aAb1" if writer.can_write(char)]
    request = SamplingRequest("trn_UJI_W01", seed=3)
    monkeypatch.setattr(sample, "IS_CACHE_PREALLOCATED", False)
    grown = writer.write_chars(chars, request)
    monkeypatch.setattr(sample, "IS_CACHE_PREALLOCATED", True)
    preallocated = writer.write_chars(chars, request)
    for (grown_strokes, _), (preallocated_strokes, _) in zip(grown, preallocated):
        assert len(grown_strokes) == len(preallocated_strokes)
        assert all(np.allclose(x, y, atol=1e-4) for x, y in zip(grown_strokes, preallocated_strokes))
    pairs = [(char, "trn_UJI_W01") for char in chars] + [(char, "trn_UJI_W02") for char in chars]
    assert len(writer.write_pairs(pairs, SamplingRequest(seed=3))) == 2 * len(chars)


def list_stroke_lists(written):
    return [[np.asarray(stroke).tolist() for stroke in strokes] for strokes, _ in written]


def test_released_weights_write_the_same(tiny_checkpoint, tmp_path):
    """A checkpoint exported by src/weights.py (safetensors, no pickle) writes exactly what the
    training checkpoint writes, and a .pt path that isn't there finds its released twin."""
    from src import weights
    from src.v2.sample import ModelWriter
    released = tmp_path / "released"
    released.mkdir()
    weights.save_released_copy(tiny_checkpoint, str(released / "hws-v2.99-final.safetensors"))
    request = SamplingRequest(WRITER, seed=1, neatness=0.5)
    from_training = ModelWriter(tiny_checkpoint).write_chars(["a", "b", "1"], request)
    from_released = ModelWriter(str(released / "hws-v2.99-final.pt")).write_chars(["a", "b", "1"], request)
    assert list_stroke_lists(from_training) == list_stroke_lists(from_released)


@pytest.mark.parametrize("bits", [8, 4])
def test_quantized_state_round_trips_within_half_a_step(bits):
    from src import quantize
    generator = torch.Generator().manual_seed(0)
    state = {"layer.weight": torch.randn(40, 259, generator=generator),       # columns not a multiple of 32
             "narrow.weight": torch.randn(16, 3, generator=generator),        # fewer, and odd, columns
             "layer.bias": torch.randn(40, generator=generator)}
    tensors, record = quantize.quantize_state(state, bits)
    restored = quantize.dequantize_state(tensors, record)
    assert set(restored) == set(state) and torch.equal(restored["layer.bias"], state["layer.bias"])
    levels = 127 if bits == 8 else 7
    for name in ("layer.weight", "narrow.weight"):
        assert restored[name].shape == state[name].shape
        largest_step = state[name].abs().max() / levels
        assert (restored[name] - state[name]).abs().max() <= largest_step / 2 * 1.01


def test_quantized_copy_loads_writes_and_is_not_the_default(tiny_checkpoint, tmp_path, monkeypatch):
    from src import quantize, weights
    from src.v2 import sample
    released = tmp_path / "released"
    released.mkdir()
    full_path = released / "hws-v2.99-large-final.safetensors"
    weights.save_released_copy(tiny_checkpoint, str(full_path))
    copy_path = str(released / "hws-v2.99-small-int4-final.safetensors")
    quantize.save_quantized_copy(tiny_checkpoint, copy_path, 4)
    assert os.path.getsize(copy_path) < os.path.getsize(full_path) / 3
    written = sample.ModelWriter(copy_path).write_chars(["a", "b"], SamplingRequest(WRITER, seed=0, neatness=0.5))
    assert all(info["points"] > 0 for _, info in written)
    monkeypatch.setattr(sample, "CHECKPOINT_DIR", str(released))
    assert sample.find_latest_checkpoint().endswith("hws-v2.99-large-final.safetensors")
    assert sample.is_quantized_copy(copy_path) and not sample.is_quantized_copy(sample.find_latest_checkpoint())
