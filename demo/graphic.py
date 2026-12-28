"""Build the two shareable first-edition images from the actual predictor."""

import ast
from io import StringIO
from pathlib import Path
from textwrap import dedent
from tokenize import generate_tokens, NAME, NUMBER

from PIL import Image, ImageDraw
from table_extract_hl import hl1k_v1 as small
from demo.render import BASE, INK, MUTED, FIRE, TEAL, OUT, raw, empty, layout, font

CODE = Path(small.__file__).read_bytes()
assert len(CODE) == 997
SOURCE = CODE.decode()
lines = SOURCE.splitlines()
operator = next(
    n for n in ast.walk(ast.parse(SOURCE)) if isinstance(n, ast.FunctionDef) and n.name == "E"
)
excerpt = dedent("\n".join(lines[operator.lineno - 1 : operator.end_lineno]))
shifts = ast.literal_eval(operator.body[0].iter)
CORAL = "#ff995f"
AQUA = "#62dfc9"
ICE = "#b4cadc"


def text(im, x, y, value, size, color, kind="body", anchor="lm"):
    d = ImageDraw.Draw(im)
    face = font(size, kind)
    box = d.textbbox((x, y), value, font=face, anchor=anchor)
    assert 0 <= box[0] <= box[2] <= im.width and 0 <= box[1] <= box[3] <= im.height, box
    d.text((x, y), value, font=face, anchor=anchor, fill=color)
    return box[2]


def syntax(im, x, y, code, size, leading):
    step = font(size, "code").getlength("0")
    for token in generate_tokens(StringIO(code).readline):
        if not token.string.strip():
            continue
        color = BASE
        if token.type == NUMBER:
            color = CORAL
        elif token.type == NAME:
            color = (
                AQUA
                if token.string
                in ("def", "for", "if", "return", "else", "import", "from", "lambda", "in")
                else BASE
            )
        elif token.string in ("(", ")", ":", ",", "[", "]"):
            color = ICE
        row, col = token.start
        text(
            im,
            round(x + step * col),
            y + (row - 1) * leading,
            token.string,
            size,
            color,
            "code",
            "ls",
        )


def masthead(im, dark=False):
    d = ImageDraw.Draw(im)
    a, b = (CORAL, AQUA) if dark else (FIRE, TEAL)
    for rect, color in [
        ((90, 65, 114, 118), a),
        ((120, 65, 175, 89), b),
        ((120, 95, 144, 118), b),
        ((150, 95, 175, 118), b),
    ]:
        d.rounded_rectangle(rect, 5, color)
    text(im, 204, 88, "HL 1 KB  /  v1", 60, BASE if dark else INK, "bold")
    text(im, im.width - 90, 91, "Python + NumPy   /   997 bytes", 42, b, "code", "rm")


def mechanism():
    im = Image.new("RGB", (1920, 1440), BASE)
    d = ImageDraw.Draw(im)
    masthead(im)
    text(im, 87, 230, "From pixels to table structure", 108, INK, "bold")
    count = len(list(layout.cells()))
    text(im, 92, 353, "One grayscale crop", 48, MUTED, "bold")
    x = text(im, 1040, 353, f"{count} cells", 48, TEAL, "bold")
    text(im, x + 26, 353, f"including {len(layout.spans)} merged cells", 48, FIRE, "bold")
    for x, image in ((90, raw), (1040, empty)):
        im.paste(image.resize((790, 385), Image.Resampling.LANCZOS), (x, 415))
    d.line((912, 607, 1005, 607), INK, 10)
    d.line((967, 568, 1006, 607, 967, 646), INK, 10)
    d.rectangle((0, 875, im.width, im.height), fill=INK)
    text(im, 90, 972, "Four shifts test 11 pixels", 70, BASE, "bold")
    text(im, 92, 1051, "Keep an edge if 11 adjacent pixels agree.", 47, ICE)
    syntax(im, 94, 1164, excerpt, 46, 68)
    text(im, 94, 1380, "hl1k_v1.py    /    R = numpy.roll", 36, ICE, "code")
    lo = hi = 0
    for row, shift in enumerate(shifts):
        old = lo, hi
        lo, hi = min(lo, lo + shift), max(hi, hi + shift)
        y = 988 + row * 101
        text(im, 1188, y, f"{shift:+d}", 46, CORAL, "code", "rm")
        for k in range(-5, 6):
            x = 1208 + (k + 5) * 45
            fill = "#2a435e"
            if lo <= k <= hi:
                fill = AQUA if old[0] <= k <= old[1] else CORAL
            d.rounded_rectangle((x, y - 24, x + 37, y + 24), 6, fill)
        text(im, 1830, y, f"{hi - lo + 1} px", 37, BASE, "code", "rm")
    assert (lo, hi) == (-5, 5)
    text(im, 1495, 1380, "Orange marks new positions", 36, ICE, "body", "mm")
    im.save(OUT / "hl1k-v1.png")


def full_source():
    im = Image.new("RGB", (2160, 2320), INK)
    masthead(im, dark=True)
    text(im, 90, 220, "Table structure from a grayscale crop", 86, BASE, "bold")
    d = ImageDraw.Draw(im)
    d.line((90, 315, 2070, 315), "#47617b", 3)
    syntax(im, 90, 396, SOURCE, 35, 49)
    d.line((90, 2140, 2070, 2140), "#47617b", 3)
    text(im, 90, 2220, "hl1k_v1.py", 43, AQUA, "code")
    text(im, 2070, 2220, "Full predictor  /  No fitted weights", 43, ICE, "code", "rm")
    im.save(OUT / "hl1k-v1-source.png")


if __name__ == "__main__":
    mechanism()
    full_source()
