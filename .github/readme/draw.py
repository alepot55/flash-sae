#!/usr/bin/env python3
"""Draw the two figures of the README.

    pip install fonttools brotli
    python .github/readme/draw.py Archivo-Variable.woff2

The milliseconds are read from scripts/generate_figures.py. A README cannot load a font, so the
text is set as outlines of Archivo (SIL Open Font License, https://github.com/Omnibus-Type/Archivo).
Each figure comes in light and dark, for a wide and for a narrow column.
"""
import json
import pathlib
import re
import sys

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

HERE = pathlib.Path(__file__).resolve().parent
SOURCE = (HERE.parents[1] / "scripts/generate_figures.py").read_text()
PYTORCH, FLASH = (
    json.loads(re.search(rf"{name}_times = (\[.*?\])", SOURCE)[1]) for name in ("pytorch", "flash")
)
FEATURES, ACTIVE = 65536, 64
THEMES = {
    "light": dict(ink="#000000", mute="#59636e", field="#ececec", out="#00854a"),
    "dark": dict(ink="#f0f6fc", mute="#9198a1", field="#21262d", out="#2ea56a"),
}


class Face:
    def __init__(self, weight):
        self.font = instantiateVariableFont(TTFont(sys.argv[1]), dict(wght=weight, wdth=88))
        self.cmap, self.glyphs = self.font.getBestCmap(), self.font.getGlyphSet()
        self.upm = self.font["head"].unitsPerEm

    def set(self, s, x, y, size, fill, align=0.0):
        """one line of text; align 0 starts at x, 1 ends at it"""
        k = size / self.upm
        x -= align * k * sum(self.glyphs[self.cmap[ord(c)]].width for c in s)
        pen = SVGPathPen(self.glyphs, ntos=lambda v: f"{v:.1f}".rstrip("0").rstrip("."))
        for c in s:
            glyph = self.glyphs[self.cmap[ord(c)]]
            glyph.draw(TransformPen(pen, (k, 0, 0, -k, x, y)))
            x += glyph.width * k
        return f'<path fill="{fill}" d="{pen.getCommands()}"/>'


def box(x, y, w, h, fill):
    return f'<path fill="{fill}" d="M{x:.1f} {y:.1f}h{w:.1f}v{h:.1f}h-{w:.1f}z"/>'


def features(c, narrow):
    """65,536 cells, the 64 one token uses, and the time of the decoder on all and on those"""
    w, size, columns = (400, 18, 256) if narrow else (846, 16, 512)
    cell = w / columns
    h = FEATURES / columns * cell
    out = box(0, 0, w, h, c["field"])
    # which 64 changes with every token: these follow an R2 sequence. Drawn larger than a cell
    side, lit = 6, ""
    for i in range(1, ACTIVE + 1):
        x, y = 0.7548776662466927 * i % 1 * (w - side), 0.5698402909980532 * i % 1 * (h - side)
        lit += f"M{x // cell * cell:.1f} {y // cell * cell:.1f}h{side}v{side}h-{side}z"
    out += f'<path fill="{c["out"]}" d="{lit}"/>'
    rows = [("PyTorch, all 65,536", PYTORCH[1], "ink"), ("Flash-SAE, the 64 in use", FLASH[1], "out")]
    y = h + (30 if narrow else 24)
    for name, ms, tone in rows:
        if narrow:
            out += SANS.set(name, 0, y, size, c["ink"])
            out += BOLD.set(f"{ms:.1f} ms", w, y, size, c[tone], 1)
            out += box(0, y + 8, ms / PYTORCH[1] * w, 20, c[tone])
            y += 58
        else:
            bar = ms / PYTORCH[1] * (w - 260)
            out += SANS.set(name, 0, y + 15, size, c["ink"])
            out += box(196, y, bar, 20, c[tone])
            out += BOLD.set(f"{ms:.1f} ms", 196 + bar + 8, y + 15, size, c[tone])
            y += 28
    return w, y - (28 if narrow else 6), out


def forward(c, narrow):
    """encoder and decoder of the two versions on one scale of time"""
    w, size, bar = (400, 18, 48) if narrow else (846, 16, 56)
    out, y = "", size
    for name, (encoder, decoder, total), tone in (("PyTorch", PYTORCH, "ink"), ("Flash-SAE", FLASH, "out")):
        k = (w - 3) / PYTORCH[2]
        out += BOLD.set(name, 0, y, size, c["ink"])
        out += BOLD.set(f"{total:.1f} ms", w, y, size, c["ink"], 1)
        out += box(0, y + 9, encoder * k, bar, c["field"])
        out += box(encoder * k + 3, y + 9, decoder * k, bar, c[tone])
        below = y + 9 + bar + size + 3
        out += SANS.set(f"Encoder {encoder:.1f} ms", 0, below, size, c["mute"])
        out += SANS.set(f"Decoder {decoder:.1f} ms", encoder * k + 3, below, size, c[tone])
        y = below + size * 2.4
    return w, below + 6, out


if __name__ == "__main__":
    SANS, BOLD = Face(500), Face(600)
    for draw in (features, forward):
        for theme, colours in THEMES.items():
            for size in ("wide", "narrow"):
                w, h, body = draw(colours, size == "narrow")
                (HERE / f"{draw.__name__}-{size}-{theme}.svg").write_text(
                    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h:.0f}" '
                    f'width="{w}" height="{h:.0f}">{body}</svg>\n'
                )
