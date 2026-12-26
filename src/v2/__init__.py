r"""Model line 2.x: a small model that writes one character at a time, and layout code that
places the characters.

    from src.hws import WriteOptions, write
    out = write(r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}", WriteOptions(style="trn_UJI_W01", backend="v2"))

The model (src/v2/model.py) is given a character and a few of the writer's own samples of
other characters (their style), and writes that one character's pen path. It never moves on
to a next character, so it can't overlap or skip one, and each character's length is capped
(src/v2/sample.py) instead of trusting it to stop.

Layout (src/v2/layout.py) places the characters with the glyph bank's spacing rule, and draws
everything that spans characters: the bar of a square root, a fraction bar, an overline. The
model (or the glyph bank) draws only the fixed part, such as the radical's check mark; the
bar is drawn by layout to the measured width of what it covers, with a little wobble.
"""
