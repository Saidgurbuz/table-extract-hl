"""Render the Refined walkthrough from an instrumented run on an original crop."""

import subprocess
import sys
from functools import cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from demo.evidence import Evidence, leaves, model

S = 1440
FPS = 24
LENGTH = 32
OUT = Path("demo")
PAPER = "#f7f8fc"
NAVY = "#101e3b"
SLATE = "#4c607a"
BLUE = "#2754e8"
SKY = "#dce7ff"
LIME = "#96f2d1"
TEAL = "#007c69"
AMBER = "#ffb16b"
FIRE = "#c64711"
WHITE = "#ffffff"

run = Evidence()
rows, columns = run.cuts
pred = run.prediction
rowspan, colspan = run.spans
shown = -1
native = rows["raw"][shown]
aux = [values[shown] for values in rows["votes"]]
start = native + np.mean(aux)
finish = rows["value"][shown]
edge = int(rows["p"][shown])
assert start < 0 < finish and edge == pred.y[-2]
row_votes = leaves(rows["feat"], model.CUTS)[shown]
span_votes = leaves(rowspan["native"], model.MERGES)
span_id = next(i for i, ref in enumerate(zip(*rowspan["first"])) if ref == (1, 3, 0))
assert len(row_votes) == 117 and span_votes.shape[1] == 138
assert len(rows["p"]) == 10 and len(columns["p"]) == 15
interval_count = len(span_votes) + len(colspan["values"])

X, Y, W, H = 120, 355, 1200, 638
source = Image.fromarray(run.image)
tile = ImageOps.colorize(source, NAVY, WHITE).resize((W, H), Image.Resampling.LANCZOS)
mask = Image.fromarray(np.uint8(run.ink) * 255).resize((W, H), Image.Resampling.NEAREST)
xs = [round(n * W / source.width) for n in pred.x]
ys = [round(n * H / source.height) for n in pred.y]


@cache
def font(size, style):
    family = {
        "bold": "Cantarell:style=Extra Bold",
        "body": "Cantarell",
        "mono": "Source Code Pro:style=Semibold",
    }[style]
    path = subprocess.check_output(["fc-match", "-f", "%{file}", family], text=True)
    return ImageFont.truetype(path, size)


def label(im, x, y, value, size, color=NAVY, style="body", anchor="lm"):
    draw = ImageDraw.Draw(im)
    f = font(size, style)
    box = draw.textbbox((x, y), value, anchor=anchor, font=f)
    assert 0 <= box[0] and box[2] <= im.width and 0 <= box[1] and box[3] <= im.height, (value, box)
    draw.text((x, y), value, anchor=anchor, font=f, fill=color)


def ease(t, lo, hi):
    z = min(1, max(0, (t - lo) / (hi - lo)))
    return z * z * (3 - 2 * z)


def shell():
    im = Image.new("RGB", (S, S), PAPER)
    draw = ImageDraw.Draw(im)
    for x in range(24, S, 28):
        for y in range(340, 1068, 28):
            draw.ellipse((x - 1, y - 1, x + 1, y + 1), "#d0dbed")
    for i in range(3):
        draw.rounded_rectangle((80, 62 + i * 22, 103, 79 + i * 22), 4, BLUE)
        draw.rounded_rectangle((139, 62 + i * 22, 162, 79 + i * 22), 4, BLUE)
    draw.rounded_rectangle((110, 62, 132, 123), 4, TEAL)
    label(im, 188, 88, "Refined", 64, NAVY, "bold")
    label(im, 1362, 95, "15,904 bytes  /  NumPy", 42, BLUE, "mono", "rm")
    draw.line((80, 165, 1360, 165), "#d6dfea", 3)
    draw.rectangle((0, 1090, S, S), NAVY)
    return im


base = shell()


def panel(title, t):
    im = base.copy()
    label(im, 78, 242, title, 81, NAVY, "bold")
    d = ImageDraw.Draw(im)
    d.line((80, 165, 80 + round(1280 * t / LENGTH), 165), BLUE, 6)
    return im


def caption(im, main, sub):
    label(im, 80, 1193, main, 60, WHITE, "bold")
    label(im, 82, 1316, sub, 49, "#c5d3f4")


def borders(im):
    d = ImageDraw.Draw(im)
    for i in [-1, 1]:
        for j in [-1, 1]:
            x = X - 17 if i == -1 else X + W + 17
            y = Y - 17 if j == -1 else Y + H + 17
            d.line((x - i * 37, y, x, y, x, y - j * 37), BLUE, 4)


def fills(with_text=True):
    out = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(out)
    for i, j, r, c in pred.cells():
        shade = LIME if r > 1 else SKY
        d.rounded_rectangle((xs[j] + 4, ys[i] + 4, xs[j + c] - 4, ys[i + r] - 4), 12, shade)
    if with_text:
        out.paste(
            NAVY, (0, 0, W, H), ImageOps.invert(source).resize((W, H), Image.Resampling.LANCZOS)
        )
    return out


result = fills()
bare = fills(False)


def wipe(im, a, b, p):
    im.paste(a, (X, Y))
    x = round(W * p)
    if x:
        im.paste(b.crop((0, 0, x, H)), (X, Y))
    if 0 < x < W:
        d = ImageDraw.Draw(im)
        d.line((X + x, Y - 13, X + x, Y + H + 13), BLUE, 5)
        d.ellipse((X + x - 8, Y - 18, X + x + 8, Y - 2), BLUE)
    borders(im)


def projections(im, p):
    d = ImageDraw.Draw(im)
    for axis, data in enumerate([run.ink.mean(1), run.ink.mean(0)]):
        for i, v in enumerate(data / data.max()):
            v = round(v * 70 * p)
            if v:
                u = round((W if axis else H) * i / len(data))
                if axis:
                    d.line((X + u, Y + H + 8, X + u, Y + H + 8 + v), BLUE, 2)
                else:
                    d.line((X - 8, Y + u, X - 8 - v, Y + u), BLUE, 2)


def components(im, t):
    p = ease(t, 3, 5.5)
    im.paste(tile, (X, Y))
    boxes = Image.new("RGB", (W, H), "#f0f4ff")
    boxes.paste(BLUE, (0, 0, W, H), mask)
    d = ImageDraw.Draw(boxes)
    for x, y, w, h, _ in run.boxes:
        d.rectangle(
            (round(x * 1.2) - 1, round(y * 1.2) - 1, round((x + w) * 1.2), round((y + h) * 1.2)),
            outline="#91adee",
            width=2,
        )
    wipe(im, tile, boxes, p)
    projections(im, p)
    caption(
        im,
        "Measure ink without reading words.",
        f"Typical print height here is {run.views[0][3]} pixels.",
    )


def grid(im, t):
    im.paste(tile, (X, Y))
    projections(im, 1 - ease(t, 8, 9))
    d = ImageDraw.Draw(im)
    for axis, data in enumerate((rows, columns)):
        for i, (loc, value) in enumerate(zip(data["p"], data["value"])):
            a = 6 + axis * 0.85 + i * 0.044
            p = ease(t, a, a + 0.7)
            pos = round(1.2 * loc)
            if p and (value > 0 or t < 8.9):
                end = round((H if axis else W) * p)
                color = BLUE if value > 0 else FIRE
                if t < 8:
                    color = SLATE
                if value <= 0:
                    end = round(end * (1 - ease(t, 8.25, 8.9)))
                if loc == edge and not axis:
                    color = FIRE
                for step in range(0, end, 22):
                    u, v = step, min(step + 13, end)
                    d.line(
                        (X + pos, Y + u, X + pos, Y + v)
                        if axis
                        else (X + u, Y + pos, X + v, Y + pos),
                        color,
                        3,
                    )
    borders(im)
    caption(im, "10 row cuts and 15 column cuts to test.", "Which gaps actually separate cells?")


def magnify(im, t):
    # Continuous crop from the entire original to the last two rows.
    p = ease(t, 9, 10.05) * (1 - ease(t, 19.8, 20.9))
    y0 = round(378 * p)
    y1 = source.height
    height = round((y1 - y0) * 1.2)
    y = Y + round((H - height) / 2 - 84 * p)
    view = tile.crop((0, H - height, W, H))
    im.paste(view, (X, y))
    d = ImageDraw.Draw(im)
    if p < 1:
        for z in pred.y[1:-2]:
            if z >= y0:
                off = y + round(1.2 * (z - y0))
                d.line((X, off, X + W, off), BLUE, 3)
        for z in xs[1:-1]:
            d.line((X + z, y, X + z, y + height), BLUE, 3)
    line = y + round(1.2 * (edge - y0))
    color = TEAL if start + (finish - start) * ease(t, 17, 18.9) > 0 else FIRE
    d.line((X, line, X + W, line), color, 5)
    d.ellipse((X - 10, line - 10, X + 10, line + 10), color)
    if p == 1:
        label(im, X, y - 66, f"Candidate boundary  /  y = {edge} px", 41, color, "mono")
    return y + height


def votes(im, v, y, p):
    d = ImageDraw.Draw(im)
    spacing = W / len(v)
    d.line((X, y, X + W, y), "#96a9c9", 3)
    for i, n in enumerate(v):
        x = round(X + spacing * (i + 0.5))
        z = ease(p * 1.2, i / len(v), i / len(v) + 0.2)
        color = TEAL if n > 0 else FIRE
        if not n:
            d.ellipse((x - 2, y - 2, x + 2, y + 2), SLATE)
        elif z:
            d.line(
                (x, y, x, y - round(float(n) * z * 116 / max(abs(v)))),
                color,
                max(3, round(spacing) - 3),
            )


def scores(im, t):
    if t >= 10.05 and t < 13:
        p = ease(t, 10.05, 12)
        votes(im, row_votes, 827, p)
        label(im, 120, 1006, "Signed tree votes", 40, SLATE, "mono")
        v = int(row_votes[: round(len(row_votes) * p)].sum())
        label(im, 1320, 1002, f"sum {v:+d}", 48, NAVY, "mono", "rm")
    caption(
        im,
        "117 trees score this cut.",
        "Four yes-or-no tests select each vote."
        if t < 11.8
        else f"Native score = 4/3 × ({int(row_votes.sum())}) + 1 = {native:+.2f}",
    )


def scales(im, t):
    if t < 16.5:
        for j, (_, a, b, _) in enumerate(run.views):
            x = 120 + 415 * j
            k = ease(t, 13 + 0.22 * j, 13.7 + 0.22 * j)
            crop = Image.fromarray(b[round(378 * len(b) / 532) :, : round(b.shape[1] * 0.4)])
            view = ImageOps.colorize(crop.convert("L"), WHITE, BLUE).resize(
                (370, 143), Image.Resampling.NEAREST
            )
            im.paste(Image.blend(Image.new("RGB", view.size, PAPER), view, k), (x, 792))
            label(im, x, 741, ["1.0×", "0.6×", "1.3×"][j], 42, SLATE, "mono")
            if k:
                label(im, x, 996, f"{[native, *aux][j]:+.2f}", 55, BLUE, "mono")
    caption(
        im, "Match the cut at three scales.", f"Native score + mean of the other two = {start:+.2f}"
    )


def correction(im, t):
    p = ease(t, 17, 18.9)
    total = start + (finish - start) * p
    if t < 19.8:
        d = ImageDraw.Draw(im)

        def z(n):
            return round(1070 + n * 270)

        y = 885
        d.line((X, y, X + W, y), "#a6b2c9", 5)
        for n in range(-3, 1):
            x = z(n)
            d.line((x, y - 16, x, y + 16), SLATE, 4)
            label(im, x, y + 77, str(n), 42, SLATE, "mono", "mm")
        color = FIRE if total <= 0 else TEAL
        d.line((z(start), y, z(total), y), color, 12)
        d.ellipse((z(total) - 16, y - 16, z(total) + 16, y + 16), color)
        label(im, z(total), y - 82, f"{total:+.2f}", 60, color, "mono", "mm")
    caption(
        im,
        "Recheck weak scores using context.",
        f"Learned correction {finish - start:+.2f}   /   Keep scores above zero.",
    )


def line_grid(im, show=True):
    im.paste(tile, (X, Y))
    d = ImageDraw.Draw(im)
    for xx in xs:
        d.line((X + xx, Y, X + xx, Y + H), BLUE, 3)
    for yy in ys:
        d.line((X, Y + yy, X + W, Y + yy), TEAL if yy == ys[-2] else BLUE, 4)
    if show:
        for i, j, r, c in pred.spans:
            d.line((X, Y + ys[i + 1], X + xs[1], Y + ys[i + 1]), FIRE, 9)
    borders(im)


def merge(im, t):
    p = ease(t, 23.5, 24.25)
    if p < 1:
        line_grid(im)
        caption(im, "Each site has two observations.", "Should its label occupy both rows?")
        return
    top = Y + 30
    bottom = ys[3]
    im.paste(tile.crop((0, 0, W, bottom)), (X, top))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((X, top + ys[1], X + xs[1], top + bottom), 12, outline=TEAL, width=7)
    d.line((X + xs[1], top + ys[2], X + W, top + ys[2]), BLUE, 4)
    votes(im, span_votes[span_id], 851, ease(t, 24.2, 26.2))
    label(im, 120, 1004, "Rowspan  /  North", 45, NAVY, "mono")
    if t > 26:
        label(im, 1320, 1004, f"score {rowspan['values'][span_id]:+.1f}", 48, TEAL, "mono", "rm")
    caption(
        im,
        "138 trees score each candidate span.",
        f"{interval_count} candidate intervals on this grid.",
    )


def render(t):
    if t < 3 or t >= 30:
        im = panel("A table from pixels alone", t)
        p = ease(t, 0, 1.5) if t < 3 else 1 - ease(t, 30.3, 31.9)
        wipe(im, tile, result, p)
        caption(im, "7 rows. 5 columns. 3 merged cells.", "One crop. No OCR or neural network.")
    elif t < 6:
        im = panel("Separate ink from lines", t)
        components(im, t)
    elif t < 9:
        im = panel("Find possible boundaries", t)
        grid(im, t)
    elif t < 21:
        title = (
            "Should this row split?"
            if t < 13
            else "Check the same gap again"
            if t < 16.5
            else "One cut changes the grid"
        )
        im = panel(title, t)
        magnify(im, t)
        if t < 13:
            scores(im, t)
        elif t < 16.5:
            scales(im, t)
        else:
            correction(im, t)
    elif t < 27:
        im = panel("Which cells belong together?" if t < 24.25 else "Two rows share one label", t)
        merge(im, t)
    else:
        im = panel("32 cells from 35 slots", t)
        wipe(im, result, bare, ease(t, 27.15, 28.45) * (1 - ease(t, 29.05, 30)))
        caption(im, "The output is the layout.", 'Each site becomes a <td rowspan="2">.')
    return im


def diagram():
    im = Image.new("RGB", (S, 1850), NAVY)
    im.paste(panel("The cut that saved row seven", 0).crop((0, 0, S, 1090)), (0, 0))
    im.paste(result, (X, Y))
    d = ImageDraw.Draw(im)
    x0 = X + xs[1]
    y0 = Y + ys[-2]
    d.line((x0, y0, X + W + 32, y0), TEAL, 6)
    d.ellipse((X + W + 20, y0 - 11, X + W + 42, y0 + 11), TEAL)
    label(im, 120, 1042, "7 rows   ×   5 columns   /   3 rowspans", 43, BLUE, "mono")
    label(im, 85, 1170, f"Row boundary at y = {edge} px", 62, WHITE, "bold")
    label(im, 86, 1260, "117 decision trees score the gap at three scales.", 47, "#dce7ff")
    for j, (scale, n) in enumerate(zip(("1.0×", "0.6×", "1.3×"), [native, *aux])):
        x = 88 + j * 428
        label(im, x, 1367, scale, 42, "#adbeeb", "mono")
        label(im, x + 145, 1368, f"{n:+.2f}", 57, WHITE, "mono")
    d.line((85, 1451, 1355, 1451), "#53668a", 3)
    for j, (name, n, shade) in enumerate(
        [
            ("Combined", start, AMBER),
            ("Correction", finish - start, WHITE),
            ("Keep cut", finish, LIME),
        ]
    ):
        x = 88 + j * 446
        label(im, x, 1535, name, 50, shade, "bold")
        label(im, x, 1630, f"{n:+.2f}", 82, shade, "mono")
    label(im, 86, 1760, "The correction moves this score above zero.", 49, WHITE)
    im.save(OUT / "refined-cut.png")


def main():
    diagram()
    render(2).save(OUT / "refined.png")
    times = (0.8, 2, 4.5, 7.95, 10.5, 12.5, 15, 17.5, 19.45, 22, 26.6, 28.8)
    if "preview" in sys.argv:
        sheet = Image.new("RGB", (1500, 2000))
        for i, t in enumerate(times):
            sheet.paste(render(t).resize((500, 500)), (500 * (i % 3), 500 * (i // 3)))
        sheet.save(OUT / "preview.png")
        return
    colors = Image.new("RGB", (720 * 3, 720 * 4))
    for i, t in enumerate(times):
        colors.paste(render(t).resize((720, 720)), (720 * (i % 3), 720 * (i // 3)))
    palette = colors.quantize(colors=224)
    frames = []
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
        "-threads",
        "4",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(OUT / "refined.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(FPS * LENGTH):
            frame = render(i / FPS)
            proc.stdin.write(frame.tobytes())
            if i % 3 == 0:
                thumb = frame.resize((720, 720), Image.Resampling.LANCZOS)
                frames.append(thumb.quantize(palette=palette, dither=Image.Dither.NONE))
        proc.stdin.close()
        assert proc.wait() == 0
    frames[0].save(
        OUT / "refined.gif",
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=[120, 130] * (len(frames) // 2),
        optimize=True,
    )


if __name__ == "__main__":
    main()
