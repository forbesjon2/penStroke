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

from src.glyphbank import bank as gb
from src.v2 import data as D
from src.v2 import layout as L
from src.v2.model import CONTINUE, DOWN, END, FIRST, IN_DIM, JUMP, UP, CharWriter

WRITER = "trn_UJI_W09"          # a test-split letter writer


# ---- data ---------------------------------------------------------------------------------------
def test_encode_decode_round_trip():
    S = [np.array([[0.0, 0.0], [10.0, -5.0], [20.0, -7.0]]), np.array([[5.0, -50.0]]),
         np.array([[30.0, 0.0], [31.0, 2.0]])]
    p, moves, kinds, states = D.encode(S)
    assert kinds.tolist() == [FIRST, DOWN, DOWN, JUMP, JUMP, DOWN]
    assert states.tolist() == [CONTINUE, CONTINUE, UP, UP, CONTINUE, END]
    np.testing.assert_allclose(np.cumsum(moves, 0), p)
    back = D.decode(p, kinds)
    assert len(back) == 3 and all(np.allclose(a, b) for a, b in zip(back, S))


def test_caps_scale_with_density_and_stay_in_bounds():
    caps = {"a": 100.0, ".": 3.0}
    assert D.cap_for(caps, "a", 1.0) == 100
    assert D.cap_for(caps, "a", 2.0) == 200
    assert D.cap_for(caps, "a", 5.0) == D.MAX_POINTS
    assert D.cap_for(caps, ".", 1.0) == D.CAP_MIN
    assert D.density_of([("a", 50), ("b", 100)], {"a": 50.0, "b": 50.0}) == pytest.approx(1.5)


def test_check_mark_ends_at_its_top():
    S = D.bank_glyph(gb.get_bank(), WRITER, "√", 0, 0, 0.5)
    assert len(S) == 1
    s = S[0]
    assert s[-1, 1] <= s[:, 1].min() + 0.03 * 700       # ends at (about) its highest point
    assert s[:, 0].min() == pytest.approx(0.0)


# ---- model --------------------------------------------------------------------------------------
def tiny(n_chars=5):
    torch.manual_seed(0)
    return CharWriter(n_chars, d=32, heads=4, layers=2, ff=64, ref_layers=1, n_mix=3, max_len=40, ref_len=12,
                      dropout=0.0).eval()


def test_cached_steps_match_the_full_pass():
    m = tiny()
    rows = torch.randn(2, 7, IN_DIM)
    cond = torch.randn(2, 32)
    with torch.no_grad():
        full = m(rows, cond)
        caches = [{} for _ in m.blocks]
        steps = torch.stack([m.step(rows[:, t:t + 1], cond, caches, t) for t in range(7)], 1)
    torch.testing.assert_close(full, steps, atol=1e-5, rtol=1e-4)


def test_style_ignores_padding_and_order():
    m = tiny()
    rr = torch.randn(1, 3, 12, 3)
    ln = torch.tensor([[12, 5, 8]])
    ch = torch.tensor([[1, 2, 3]])
    ok = torch.tensor([[True, True, True]])
    with torch.no_grad():
        a = m.style(rr, ln, ch, ok)
        rr2 = rr.clone()
        rr2[0, 1, 5:] = 99.0                                   # padding past a sample's length
        b = m.style(rr2, ln, ch, ok)
        perm = [2, 0, 1]
        c = m.style(rr[:, perm], ln[:, perm], ch[:, perm], ok)
        # a sample marked invalid doesn't count
        rr3 = torch.cat([rr, torch.randn(1, 1, 12, 3)], 1)
        d = m.style(rr3, torch.cat([ln, torch.tensor([[12]])], 1), torch.cat([ch, torch.tensor([[4]])], 1),
                    torch.tensor([[True, True, True, False]]))
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a, c, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(a, d, atol=1e-5, rtol=1e-4)


@pytest.fixture()
def tiny_ckpt(tmp_path):
    chars = ["a", "b", "1", "√", "/"]
    m = CharWriter(len(chars), d=32, heads=4, layers=2, ff=64, ref_layers=1, n_mix=3, max_len=258, ref_len=96)
    p = tmp_path / "hws-v2.99-final.pt"
    torch.save({"model": m.state_dict(), "cfg": m.cfg, "chars": chars,
                "stats": {"mean": [[0, 0]] * 3, "std": [[30, 30]] * 3},
                "caps": {c: 30.0 for c in chars}, "char_median": {c: 40.0 for c in chars}}, p)
    return str(p)


def test_untrained_model_is_stopped_by_the_cap(tiny_ckpt):
    from src.v2.sample import V2Writer
    w = V2Writer(tiny_ckpt)
    out = w.write_chars(["a", "b", "1"] * 4, WRITER, seed=0, neatness=0.5)
    _, density = w.style(WRITER)
    for (S, info), c in zip(out, ["a", "b", "1"] * 4):
        assert info["points"] <= D.cap_for(w.caps, c, density)
        assert sum(len(s) for s in S) == info["points"]
    again = w.write_chars(["a", "b", "1"] * 4, WRITER, seed=0, neatness=0.5)
    assert all(len(a[0]) == len(b[0]) and all(np.array_equal(x, y) for x, y in zip(a[0], b[0]))
               for a, b in zip(out, again))


# ---- layout -------------------------------------------------------------------------------------
def test_parse_latex_and_unicode():
    t = L.parse(r"\frac{a}{\sqrt[3]{x}} + x^{2}_n")
    assert isinstance(t.items[0], L.Frac) and isinstance(t.items[0].den, L.Group)
    assert isinstance(t.items[0].den.items[0], L.Root)
    u = L.parse("√(x+1)A̅B̅x²³½")
    kinds = [type(n).__name__ for n in u.items]
    assert kinds == ["Root", "Line", "Char", "Script", "Slashed"]
    assert [c.ch for c in u.items[0].body.items] == ["x", "+", "1"]       # parentheses dropped
    assert [c.ch for c in u.items[1].body.items] == ["A", "B"]            # one overline for the run
    assert [c.ch for c in u.items[3].body.items] == ["2", "3"]
    with pytest.raises(ValueError):
        L.parse(r"\nosuchcommand{x}")
    with pytest.raises(ValueError):
        L.parse(r"\frac{a}{b")


def bank_items(text, seed=0):
    items, m = L.compose(text, WRITER, seed, 0.9, source="glyphbank")
    return items, m["cap_height"]


def ink(items):
    p = np.concatenate([s for it in items for s in it.strokes])
    return p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()


def test_root_bar_spans_the_radicand():
    from src.v2.evaluate import bar_checks
    for text in (r"\sqrt{x+1}", r"\sqrt{b^2 - 4ac}", r"\sqrt{\frac{1}{2}}", r"\sqrt[3]{27} = 3"):
        items, cap = bank_items(text)
        labels = [it.label for it in items]
        k = labels.index("bar:root")
        check, bar = items[k - 1], items[k]
        assert check.label == "√" and bar.joins                       # one pen stroke with the check
        np.testing.assert_allclose(bar.strokes[0][0], check.strokes[-1][-1])
        x0, _y0, _x1, _y1 = ink([it for it in items[k + 1:] if not it.label.startswith("bar")][:1 + text.count("+") * 2])
        assert bar.span[0] <= x0 + 1e-6
        (c,) = bar_checks([(bar.label, bar.strokes, bar.span)], cap)
        assert c["covers"] and c["clear"] and c["overhang"] > 0
        assert check.strokes[-1][:, 1].max() >= bar.span[3] - 0.05 * cap  # the check reaches its bottom
    out = L.write(r"\sqrt{x}", WRITER, seed=0, neatness=0.9, source="glyphbank")
    assert len(out["strokes"]) == 1 + sum(len(it[1]) for it in out["items"] if it[0] == "x")


def test_fraction_bar_between_and_wider():
    items, cap = bank_items(r"\frac{x - 1}{2}")
    k = [it.label for it in items].index("bar:frac")
    bar = items[k].strokes[0]
    num, den = items[:k], items[k + 1:]
    nx0, _ny0, nx1, ny1 = ink(num)
    dx0, dy0, dx1, _dy1 = ink(den)
    by = bar[:, 1].mean()
    assert ny1 < by < dy0
    assert bar[:, 0].min() < min(nx0, dx0) and bar[:, 0].max() > max(nx1, dx1)
    assert np.ptp(bar[:, 1]) < 0.1 * cap                                # roughly level


def test_overline_spans_its_run():
    for text in (r"\overline{AB}", "A̅B̅"):
        items, cap = bank_items(text)
        bars = [it for it in items if it.label == "bar:over"]
        assert len(bars) == 1
        x0, y0, x1, _y1 = ink([it for it in items if not it.label.startswith("bar")])
        b = bars[0].strokes[0]
        assert b[:, 0].min() < x0 + 0.05 * cap and b[:, 0].max() > x1 - 0.05 * cap and b[:, 1].max() < y0


def test_plain_text_spacing_matches_the_bank_rule():
    items, _cap = bank_items("cab 37")
    boxes = [(s[:, 0].min(), s[:, 0].max()) for s in (np.concatenate(it.strokes) for it in items)]
    gaps = [b[0] - a[1] for a, b in itertools.pairwise(boxes)]
    assert all(g == pytest.approx(gb.CHAR_GAP, abs=1e-6) for k, g in enumerate(gaps) if k != 2)
    assert gaps[2] > gb.CHAR_GAP + 0.5 * gb.get_bank().style_metrics(WRITER).median_digit_width


def test_write_is_deterministic_and_timed_in_order():
    a = L.write(r"x^2 + \frac{1}{2}", WRITER, seed=3, neatness=0.7, source="glyphbank")
    b = L.write(r"x^2 + \frac{1}{2}", WRITER, seed=3, neatness=0.7, source="glyphbank")
    assert a["strokes"] == b["strokes"]
    t = [p[2] for s in a["strokes"] for p in s]
    assert all(y >= x for x, y in itertools.pairwise(t))
    c = L.write(r"x^2 + \frac{1}{2}", WRITER, seed=4, neatness=0.7, source="glyphbank")
    assert a["strokes"] != c["strokes"]


def test_model_source_through_layout(tiny_ckpt):
    items, _ = L.compose(r"\sqrt{ab} / 1", WRITER, 0, 0.9, source="model", checkpoint=tiny_ckpt)
    assert [it.label for it in items][:5] == ["√", "bar:root", "a", "b", "/"]
    with pytest.raises(ValueError):
        L.compose("z", WRITER, 0, 0.9, source="model", checkpoint=tiny_ckpt)


# the released 2.x data (README, "Download"); tests that read it skip without it
CHARS = os.path.join(D.PROC, "v2_chars-2.2.npz")
needs_data = pytest.mark.skipif(not os.path.exists(CHARS), reason="2.x data not downloaded")


@needs_data
def test_generated_characters_are_mixed_in_at_their_share(tmp_path):
    cd = D.CharData(CHARS, CHARS.replace(".npz", ".json"))
    tr = cd.writers_in("train")
    c = cd.chars.index("a")
    w = next(x for x in tr if (x, c) in cd.by_wc)
    p = tmp_path / "gen.npz"
    pts = np.zeros((3, D.MAX_POINTS, 2), np.float32)
    pts[:, :2] = [[0, 0], [100, -100]]
    sids = np.full((3, D.MAX_POINTS), -1, np.int16)
    sids[:, :2] = 0
    np.savez(p, pts=pts, sids=sids, n=np.full(3, 2, np.int32), char=np.full(3, c, np.int32),
             writer=np.full(3, w, np.int32), own=np.zeros(3, bool))
    for share, expect in ((0.0, 0.0), (1.0, 1.0)):
        g = D.CharData(CHARS, CHARS.replace(".npz", ".json"), gen=str(p), gen_share=share)
        idx = {"chars": {"core": {c: [w]}}, "pools": {w: {"core": [c]}}}
        items = [i for _ in range(40) for i in g.sample_group(np.random.default_rng(_), idx, 4)[0]]
        assert np.mean([i >= g.n_data for i in items]) == expect
        assert all(g.char[i] == c for i in items)
    assert len(g.by_wc[(w, c)]) == len(cd.by_wc[(w, c)])      # generated ones aren't in the data pool


def test_extra_source_helpers():
    from src.v2 import extra as E
    s = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0], [6, 0]], float)
    t = E.thin([s], 3)[0]
    assert t[0].tolist() == [0, 0] and t[-1].tolist() == [6, 0] and len(t) == 3
    r = E.resample(np.array([[0, 0], [10, 0], [10, 10]], float), 2.0)
    assert np.allclose(np.hypot(*np.diff(r, axis=0).T), 2.0)               # even steps along the path
    stair = np.array([[0, 0], [1, 0], [1, 1], [2, 1], [2, 2], [3, 2]], float)
    sm = E.smooth(stair)
    assert (sm[0] == stair[0]).all() and (sm[-1] == stair[-1]).all()
    assert np.abs(np.diff(sm, 2, axis=0)).sum() < np.abs(np.diff(stair, 2, axis=0)).sum()


@pytest.mark.skipif(not os.path.exists(os.path.join(D.PROC, "v2_extra.npz")), reason="extra sources not built")
def test_build_with_extra_writers(tmp_path):
    """The extra sources join as their own writers, in their own split, as own samples."""
    with open(os.path.join(D.PROC, "v2_extra.json")) as f:
        em = json.load(f)
    out = str(tmp_path / "chars.npz")
    meta = D.build(out, out.replace(".npz", ".json"), os.path.join(D.PROC, "v2_extra.npz"))
    cd = D.CharData(out, out.replace(".npz", ".json"))
    for w in (em["writers"][0], em["writers"][-1]):
        k = cd.writers.index(w)
        assert meta["split"][w] == em["split"][w]
        mine = [i for (ww, _c), ii in cd.by_wc.items() if ww == k for i in ii]
        assert mine and cd.own[mine].all()
    assert meta["manifest"]["extra"]["npz_sha256"] == em["manifest"]["npz_sha256"]
    assert not set(cd.writers_in("test")) & {cd.writers.index(w) for w in em["writers"]}


# ---- accents and look-alikes by layout, characters from pen paths, focus -------------------------
def test_charset_composes_accents_and_look_alikes():
    from src.v2 import charset as cs2
    assert cs2.accent_parts("é") == ("e", "́")
    assert cs2.accent_parts("Ǫ́") == ("O", "̨́")
    assert cs2.accent_parts("ø") is None and cs2.accent_parts("e") is None
    assert cs2.WRITTEN_AS["Χ"] == "X" and cs2.WRITTEN_AS["∑"] == "Σ" and "ℓ" not in cs2.WRITTEN_AS
    vocab = set(cs2.model_chars())
    assert not {"é", "Ñ", "ç", "Χ", "∑", "Α"} & vocab
    assert {"e", "N", "c", "X", "Σ", "A", "ø", "ß"} <= vocab


def test_layout_places_accents_on_the_model_base(tiny_ckpt):
    tree = L.parse("á ∕")
    assert L._collect(tree, WRITER, 0, 0.9, None, composes=True) == ["a", "/"]
    assert L._collect(tree, WRITER, 0, 0.9, None, composes=False) == ["á", "∕"]
    items, _ = L.compose("á", WRITER, 0, 0.9, source="model", checkpoint=tiny_ckpt)
    src = L.get_source("model", tiny_ckpt)
    base = src.w.write_chars(["a"], WRITER, 0, 0.9, tag="á")[0][0]
    S = items[0].strokes
    assert items[0].label == "á" and len(S) > len(base)
    body, accent = np.concatenate(S[:len(base)]), np.concatenate(S[len(base):])
    assert accent[:, 1].max() < body[:, 1].min()                  # above the letter's ink
    assert body[:, 0].min() - 0.1 * 700 < accent[:, 0].mean() < body[:, 0].max() + 0.1 * 700


def test_derive_transforms_keep_the_usual_direction():
    from src.v2 import derive as dv
    v = np.array([[0, 0], [50, 100], [100, 0]], float)             # a V, drawn left to right
    a = dv.transform([v], ("rot180",))[0]                           # an upside-down V, still left to right
    assert a[0, 0] < a[-1, 0] and a[1, 1] < a[0, 1]
    bar = np.array([[0, 0], [100, 0]], float)
    assert dv.transform([bar], ("mirror",))[0][0, 0] < dv.transform([bar], ("mirror",))[0][-1, 0]
    down = dv.transform([bar], (("rot", -90),))[0]                 # turned upright: drawn top to bottom
    assert down[0, 1] < down[-1, 1]
    dot_i = [np.array([[0, -300], [0, 0]], float), np.array([[0, -420], [3, -418]], float)]
    assert len(dv.transform(dot_i, ("nodot",))) == 1


def test_derive_recipes_from_pen_paths():
    from src.v2 import derive as dv
    dash = [np.array([[0, 0], [30, 2], [60, -1], [90, 1], [120, 0]], float)]
    A = [np.array([[0, 0], [60, -350], [120, -700], [180, -350], [240, 0]], float), np.array([[60, -350], [180, -350]], float)]
    own = {"-": [dash], ".": [[np.array([[0, 0], [4, 3]], float)]], ":": [[np.array([[0, -300], [3, -297]], float),
                                                                         np.array([[0, 0], [3, 3]], float)]], "A": [A]}
    mk = dv.Maker(own, np.random.default_rng(0))
    pm, _ = mk.make("±")
    assert len(pm) == 3                                            # "+" (two dashes) over a dash
    assert pm[2][:, 1].mean() > max(pm[0][:, 1].max(), pm[1][:, 1].max())
    div, _ = mk.make("÷")
    assert len(div) == 3 and {len(s) for s in div} >= {2}
    fa, _ = mk.make("∀")
    p = np.concatenate(fa)
    assert fa[0][np.argmax(fa[0][:, 1]), 0] == pytest.approx((p[:, 0].min() + p[:, 0].max()) / 2, abs=0.2 * np.ptp(p[:, 0]))
    assert mk.make("∫") is None                                    # no S, s, f or j
    assert not mk.can("Σ") and mk.can("+") and mk.can("≈") is False


@needs_data
def test_focus_characters_are_picked_at_their_share():
    cd = D.CharData(CHARS, CHARS.replace(".npz", ".json"))
    tr = cd.writers_in("train")
    a, b = cd.chars.index("a"), cd.chars.index("b")
    w = next(x for x in tr if (x, a) in cd.by_wc and (x, b) in cd.by_wc)
    idx = {"chars": {"core": {a: [w], b: [w]}}, "pools": {w: {"core": [a, b]}},
           "focus": [(b, [w])], "focus_pools": {w: [b]}}
    for share, lo, hi in ((1.0, 1.0, 1.0), (0.0, 0.3, 0.7)):
        cd.focus_share = share
        picks = [cd.char[i] for k in range(30) for i in cd.sample_group(np.random.default_rng(k), idx, 8)[0]]
        assert lo <= np.mean(np.array(picks) == b) <= hi


def test_removed_characters_are_not_written(tiny_ckpt):
    from src.v2 import charset as cs2
    assert cs2.removed("ł") and cs2.removed("ð") and not cs2.removed("ø") and not cs2.removed("é")
    assert not {"ł", "Ŀ", "ſ", "ℵ"} & set(cs2.model_chars())
    with pytest.raises(ValueError):
        L.compose("ał", WRITER, 0, 0.9, source="model", checkpoint=tiny_ckpt)


def test_reader_forms_are_known_and_drawn_where_they_sit():
    from src import charset as cs
    from src.v2 import reader as R
    known = set(cs.all_chars())
    assert set(R.FORMS) <= known
    rng = np.random.default_rng(0)
    for c, forms in R.FORMS.items():
        for f in forms:
            top, bottom = f[2] if len(f) > 2 else (-500.0, 250.0)
            S = R.pen_path(f, (-500.0, 250.0), 30.0, rng)
            y = np.concatenate(S)[:, 1]
            h = bottom - top
            assert y.min() > top - 0.35 * h and y.max() < bottom + 0.35 * h, (c, y.min(), y.max())
            assert np.concatenate(S)[:, 0].min() == 0.0


def test_preallocated_cache_writes_the_same(tiny_ckpt):
    from src.v2 import sample as SM
    w = SM.V2Writer(tiny_ckpt)
    chars = [c for c in "aAb1" if w.can_write(c)]
    style = "trn_UJI_W01"
    SM.PREALLOC = False
    a = w.write_chars(chars, style, seed=3)
    SM.PREALLOC = True
    b = w.write_chars(chars, style, seed=3)
    for (sa, _), (sb, _) in zip(a, b):
        assert len(sa) == len(sb) and all(np.allclose(x, y, atol=1e-4) for x, y in zip(sa, sb))
    many = w.write_many([(c, style) for c in chars] + [(c, "trn_UJI_W02") for c in chars], seed=3)
    assert len(many) == 2 * len(chars)


def test_released_weights_write_the_same(tiny_ckpt, tmp_path):
    """A checkpoint exported by src/weights.py (safetensors, no pickle) writes exactly what the
    training checkpoint writes, and a .pt path that isn't there finds its released twin."""
    from src import weights
    from src.v2.sample import V2Writer
    rel = tmp_path / "released"
    rel.mkdir()
    weights.export(tiny_ckpt, str(rel / "hws-v2.99-final.safetensors"))
    a = V2Writer(tiny_ckpt).write_chars(["a", "b", "1"], WRITER, seed=1, neatness=0.5)
    b = V2Writer(str(rel / "hws-v2.99-final.pt")).write_chars(["a", "b", "1"], WRITER, seed=1, neatness=0.5)
    assert [[np.asarray(s).tolist() for s in S] for S, _ in a] == [[np.asarray(s).tolist() for s in S] for S, _ in b]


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


def test_quantized_copy_loads_writes_and_is_not_the_default(tiny_ckpt, tmp_path, monkeypatch):
    from src import quantize, weights
    from src.v2 import sample as SM
    released = tmp_path / "released"
    released.mkdir()
    weights.export(tiny_ckpt, str(released / "hws-v2.99-large-final.safetensors"))
    copy_path = str(released / "hws-v2.99-small-int4-final.safetensors")
    quantize.write_quantized_copy(tiny_ckpt, copy_path, 4)
    assert os.path.getsize(copy_path) < os.path.getsize(released / "hws-v2.99-large-final.safetensors") / 3
    written = SM.V2Writer(copy_path).write_chars(["a", "b"], WRITER, seed=0, neatness=0.5)
    assert all(info["points"] > 0 for _, info in written)
    monkeypatch.setattr(SM, "CKPT_DIR", str(released))
    assert SM.latest_checkpoint().endswith("hws-v2.99-large-final.safetensors")
    assert SM.is_quantized_copy(copy_path) and not SM.is_quantized_copy(SM.latest_checkpoint())
