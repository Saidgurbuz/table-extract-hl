"""Silent walkthrough of the small predictor on examples/ferry.png."""

from functools import lru_cache
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg
import numpy as np

from table_extract_hl import extract, load
from table_extract_hl import hl1k_v1 as small

S = 1200
FPS = 24
LENGTH = 24
BASE = "#fbfaf6"
INK = "#122842"
MUTED = "#4f6176"
TEAL = "#007469"
MINT = "#b7ede0"
FIRE = "#c44316"
PEACH = "#ffd4b3"
GRAY = "#dde2e6"
OUT = Path("demo")
X, Y = 120, 355

gray = load("examples/ferry.png")
layout = extract(gray, "hl1k_v1")
assert layout.structure == (6, 5, ((0, 0, 2, 1), (0, 1, 1, 2), (0, 3, 1, 2)))
assert layout.k == 0
assert layout.structure == extract(gray, "hl16k_v1").structure
W, H = gray.shape[::-1]
raw = Image.fromarray(gray).convert("RGB")
source = Path(small.__file__).read_text().splitlines()


def edge_signals(a):
    """Brightness steps, then the same shift-and-intersect as small.E."""
    edge = abs(a - np.roll(a, 1, 0)) > 8
    active = edge
    for shift in (1, -2, 4, -3):
        active = active & np.roll(active, shift, 1)
    return edge, active


a = 255 - gray.astype(np.int16)
h0, h = edge_signals(a)
v0, v = edge_signals(a.T)


def colored(mask, color):
    return Image.composite(
        Image.new("RGB", raw.size, color),
        Image.new("RGB", raw.size, "white"),
        Image.fromarray(mask.astype("uint8") * 255),
    )


steps = colored(h0 | v0.T, INK)
rules = colored(h | v.T, TEAL)


def partition(show_text):
    tile = Image.new("RGB", raw.size, "white")
    d = ImageDraw.Draw(tile)
    for i, j, r, c in layout.cells():
        rect = layout.x[j] + 3, layout.y[i] + 3, layout.x[j + c] - 3, layout.y[i + r] - 3
        fill = PEACH if r * c > 1 else MINT
        d.rounded_rectangle(rect, 8, fill)
    if show_text:
        tile.paste(INK, (0, 0, W, H), Image.fromarray(np.where(gray < 120, 255 - gray, 0)))
    return tile


result = partition(True)
empty = partition(False)


@lru_cache(None)
def face(name):
    return subprocess.check_output(["fc-match", "-f", "%{file}", name], text=True)


@lru_cache(None)
def font(size, kind):
    family = {
        "bold": "Cantarell:style=Extra Bold",
        "body": "Cantarell",
        "code": "Source Code Pro:style=Semibold",
    }[kind]
    return ImageFont.truetype(face(family), size)


def label(im, xy, text, size, color=INK, kind="body", anchor="lm"):
    d = ImageDraw.Draw(im)
    f = font(size, kind)
    box = d.textbbox(xy, text, font=f, anchor=anchor)
    assert box[0] >= 0 and box[2] <= S, (box, text)
    d.text(xy, text, fill=color, font=f, anchor=anchor)


def ramp(t, start, stop):
    x = min(1, max(0, (t - start) / (stop - start)))
    return x * x * (3 - 2 * x)


def wipe(im, before, after, p):
    im.paste(before, (X, Y))
    cut = round(p * W)
    if cut:
        im.paste(after.crop((0, 0, cut, H)), (X, Y))
    if 0 < cut < W:
        ImageDraw.Draw(im).line((X + cut, Y - 15, X + cut, Y + H + 15), FIRE, 5)


def base():
    im = Image.new("RGB", (S, S), BASE)
    d = ImageDraw.Draw(im)
    for box, color in [
        ((72, 59, 92, 104), FIRE),
        ((97, 59, 143, 79), TEAL),
        ((97, 84, 117, 104), TEAL),
        ((122, 84, 143, 104), TEAL),
    ]:
        d.rounded_rectangle(box, 4, color)
    label(im, (165, 79), "HL 1 KB  /  v1", 48, INK, "bold")
    label(im, (1128, 80), "997 bytes  /  NumPy", 34, TEAL, "code", "rm")
    d.line((72, 140, 1128, 140), GRAY, 2)
    return im


background = base()


def scene(title, caption, lines, focus=0):
    im = background.copy()
    label(im, (72, 207), title, 68, INK, "bold")
    label(im, (74, 282), caption, 40, MUTED)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((68, 912, 1132, 1122), 26, "#edf0ef")
    for i, line in enumerate(lines):
        y = 1014 + (i - (len(lines) - 1) / 2) * 56
        if i == focus:
            d.rounded_rectangle((70, y - 22, 77, y + 24), 3, FIRE)
        label(im, (104, y), line, 37, FIRE if i == focus else INK, "code")
    return im


def code(prefix):
    return next(s.strip() for s in source if s.strip().startswith(prefix))


def shifts(im, t):
    lo, hi = 0, 0
    for n, s in enumerate((1, -2, 4, -3)):
        old = lo, hi
        lo, hi = min(lo, lo + s), max(hi, hi + s)
        p = ramp(t, 6.1 + n * 1.2, 6.65 + n * 1.2)
        y = 395 + n * 119
        label(im, (91, y), f"{s:+d}", 40, FIRE, "code")
        d = ImageDraw.Draw(im)
        for k in range(-5, 6):
            x = 212 + (k + 5) * 71
            box = (x, y - 31, x + 60, y + 31)
            d.rounded_rectangle(box, 9, GRAY)
            if not p and n > 0:
                continue
            if old[0] <= k <= old[1]:
                d.rounded_rectangle(box, 9, TEAL)
            elif lo <= k <= hi and p:
                delta = round((1 - p) * s * 71)
                d.rounded_rectangle((x - delta, y - 31, x + 60 - delta, y + 31), 9, FIRE)
        label(im, (1110, y), f"{hi - lo + 1} px", 33, TEAL if p else GRAY, "code", "rm")


def cuts(im, t):
    d = ImageDraw.Draw(im)
    for data, vertical in [(h, False), (v, True)]:
        for i, value in enumerate(data.mean(1)):
            amount = round(32 * value * ramp(t, 13, 13.65))
            if amount:
                box = (
                    (X + i, Y - 6, X + i, Y - 6 - amount)
                    if vertical
                    else (X - 6, Y + i, X - 6 - amount, Y + i)
                )
                d.line(box, TEAL, 3)
    for vertical, edges in enumerate((layout.y, layout.x)):
        for n, edge in enumerate(edges):
            p = ramp(t, 13.6 + vertical * 0.7 + n * 0.075, 14.2 + vertical * 0.7 + n * 0.075)
            if p:
                box = (
                    (X + edge, Y, X + edge, Y + round(H * p))
                    if vertical
                    else (X, Y + edge, X + round(W * p), Y + edge)
                )
                d.line(box, TEAL, 4)


def render(t):
    if t < 3.5 or t >= 23:
        im = scene(
            "From pixels to cells",
            "One table crop. No OCR. No fitted weights.",
            ["turn, y, x, spans = predict(gray)", "6 rows   ×   5 columns   ·   3 merged cells"],
            1,
        )
        p = ramp(t, 0.05, 1.65) if t < 3.5 else 0
        wipe(im, raw, result, p)
    elif t < 6:
        im = scene(
            "Find changes in brightness",
            "Check adjacent pixels in both directions.",
            [code("e=E("), code("u=W(")],
        )
        wipe(im, result, steps, ramp(t, 3.5, 5))
    elif t < 11:
        im = scene(
            "Four shifts test 11 pixels",
            "Keep a pixel only if all 11 positions pass.",
            [code("def E"), " " + code("for k in"), " " + code("return a")],
            1,
        )
        shifts(im, t)
    elif t < 13:
        im = scene(
            "Keep the long edges",
            "Most letter strokes fail the 11-pixel test.",
            [code("e=E("), code("u=W(")],
        )
        wipe(im, steps, rules, ramp(t, 11, 12.45))
    elif t < 16.5:
        im = scene(
            "Trace the grid",
            "Look for edges covering over 29% of a line.",
            [code("e=E("), code("u=W(")],
            1,
        )
        im.paste(rules, (X, Y))
        cuts(im, t)
    elif t < 20:
        im = scene(
            "Which borders are missing?",
            "Join adjacent slots across weak borders.",
            ["lengths = add.reduceat(e, u[:-1], 1)", "missing = lengths < diff(u) * 0.08"],
            1,
        )
        im.paste(rules, (X, Y))
        cuts(im, t)
        d = ImageDraw.Draw(im)
        for i, j, r, c in layout.spans:
            if r == 2:
                line = (
                    X + layout.x[j],
                    Y + layout.y[i + 1],
                    X + layout.x[j + 1],
                    Y + layout.y[i + 1],
                )
            else:
                line = (
                    X + layout.x[j + 1],
                    Y + layout.y[i],
                    X + layout.x[j + 1],
                    Y + layout.y[i + 1],
                )
            d.line(line, FIRE, 8)
        wipe_p = ramp(t, 17.9, 19.45)
        if wipe_p:
            im.paste(empty.crop((0, 0, round(W * wipe_p), H)), (X, Y))
    else:
        first = layout.html().split("<tr>")[1].split("</tr>")[0]
        im = scene(
            "27 cells, including 3 spans",
            "The HTML describes the layout. Text stays empty.",
            [s + "</td>" for s in first.split("</td>") if s],
            min(2, int((t - 20) / 0.8)),
        )
        focus = min(2, int((t - 20) / 0.8))
        i, j, r, c = layout.spans[focus]
        active = empty.copy()
        ImageDraw.Draw(active).rounded_rectangle(
            (layout.x[j] + 3, layout.y[i] + 3, layout.x[j + c] - 3, layout.y[i + r] - 3),
            8,
            outline=FIRE,
            width=6,
        )
        wipe(im, active, raw, ramp(t, 22.4, 23))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 1190, round(S * t / LENGTH), 1200), TEAL)
    return im


def palette():
    sample = Image.new("RGB", (640, 640 * 5))
    for i, t in enumerate((0.85, 4.1, 10.7, 17.2, 20.5)):
        sample.paste(render(t).resize((640, 640), Image.Resampling.LANCZOS), (0, 640 * i))
    return sample.quantize(colors=192)


def main():
    render(2).save(OUT / "poster.png")
    if "preview" in sys.argv:
        sheet = Image.new("RGB", (1500, 1500))
        for i, t in enumerate((0.65, 2, 5, 10.4, 12, 16, 17, 19.5, 21)):
            sheet.paste(render(t).resize((500, 500)), ((i % 3) * 500, (i // 3) * 500))
        sheet.save(OUT / "preview.png")
        return
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{S}x{S}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-threads",
        "4",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(OUT / "hl1k-v1.mp4"),
    ]
    frames = []
    colors = palette()
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
        for n in range(FPS * LENGTH):
            frame = render(n / FPS)
            p.stdin.write(frame.tobytes())
            if n % 3 == 0:
                thumb = frame.resize((640, 640), Image.Resampling.LANCZOS)
                frames.append(thumb.quantize(palette=colors, dither=Image.Dither.NONE))
        p.stdin.close()
        if p.wait():
            raise RuntimeError("ffmpeg failed")
    frames[0].save(
        OUT / "walkthrough.gif",
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=[120, 130] * (len(frames) // 2),
        optimize=True,
    )


if __name__ == "__main__":
    main()
