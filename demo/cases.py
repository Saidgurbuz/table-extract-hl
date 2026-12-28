"""Compare the same logical rectangles across models, with a reference and the actual crop."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from PIL.PngImagePlugin import PngInfo

from demo.benchmark import EDGE, INK, SLATE, WHITE, font
from table_extract_hl import extract

OUT = Path(__file__).resolve().parent / "cases"
GREEN = "#007058"
GREEN_BG = "#97e7d3"
ORANGE = "#a03c14"
ORANGE_BG = "#ffbc91"
COBALT = "#1646c6"
GRID = "#7a90a6"
NAMES = {
    "image": "Input image",
    "truth": "Ground truth",
    "hl16k": "Ours · 16 KB",
    "hl1k": "Ours · 1 KB",
    "accurate": "TableFormer Accurate",
    "fast": "TableFormer Fast",
    "v2": "TableFormer V2 preview",
    "rapid": "SLANet Plus",
    "rapid_en": "SLANet English mobile",
    "tatr": "TATR v1.1-all",
    "lens_s": "TinyLens Small",
    "lens_b": "TinyLens Base",
}
ALL = tuple(NAMES)


def normalize(grid):
    if grid is None:
        return None
    h, w, z = grid
    assert h > 0 and w > 0
    cells = set()
    for r, c, dh, dw in z:
        assert 0 <= r < r + dh <= h and 0 <= c < c + dw <= w and dh * dw > 1
        more = {(a, b) for a in range(r, r + dh) for b in range(c, c + dw)}
        assert not cells & more
        cells.update(more)
    return h, w, tuple(sorted(map(tuple, z)))


def verify(data, pixels):
    assert sha256(pixels.tobytes()).hexdigest() == data["pixels"]
    gt = normalize(data["truth"])
    assert set(data["models"]) == set(ALL[2:])
    for method, result in data["models"].items():
        current = normalize(result["structure"])
        if method in ("hl16k", "hl1k"):
            assert normalize(extract(pixels, method).structure) == current
        assert (current == gt) == bool(result["exact"])
        assert len(set(current[2] if current else ()) & set(gt[2])) == result["matches"]
        for key in ("teds", "grits"):
            assert 0 <= result[key] <= 1
            if result["exact"]:
                assert result[key] == 1


def draw_grid(pen, rectangle, shape, reference=None):
    left, top, right, bottom = rectangle
    h, w, spans = normalize(shape)
    true = set(normalize(reference)[2]) if reference else set(spans)
    x = [round(left + (right - left) * i / w) for i in range(w + 1)]
    y = [round(top + (bottom - top) * i / h) for i in range(h + 1)]
    pen.rectangle(rectangle, fill="#f6f9fc")
    for a in x:
        pen.line((a, top, a, bottom), GRID, 2)
    for a in y:
        pen.line((left, a, right, a), GRID, 2)
    for i, j, r, c in spans:
        color = GREEN_BG if (i, j, r, c) in true else ORANGE_BG
        pen.rectangle(
            (x[j], y[i], x[j + c], y[i + r]), fill=color, outline=INK, width=3
        )
    # In a same-shape near miss, identify the extra divider inside an annotated
    # merge. Only ordinary slots get this outline so the predicted grid stays legible.
    if reference and [h, w] == list(reference[:2]):
        used = {
            (i, j)
            for a, b, r, c in spans
            for i in range(a, a + r)
            for j in range(b, b + c)
        }
        for a, b, r, c in sorted(true.difference(spans)):
            if any((i, j) in used for i in range(a, a + r) for j in range(b, b + c)):
                continue
            for i in range(a + 1, a + r):
                pen.line((x[b] + 1, y[i], x[b + c] - 1, y[i]), "#e45512", 7)
            for j in range(b + 1, b + c):
                pen.line((x[j], y[a] + 1, x[j], y[a + r] - 1), "#e45512", 7)
    pen.rectangle(rectangle, outline=INK, width=3)


def chart(data, source, all_models=False):
    """Even-size grid slots show topology, never estimated pixel positions."""
    keys = ALL if all_models else ALL[:5] + (data.get("other", "rapid"),)
    ncols = 3 if all_models else 2
    cw = 905 if all_models else 935
    gap = 62
    row = 517 if all_models else 527
    margin = 72
    start = 226
    W = ncols * cw + (ncols - 1) * gap + 2 * margin
    extra = (
        0
        if all_models
        else min(201, max(0, round(cw * source.height / source.width) - 330))
    )
    H = start + row * (len(keys) // ncols) - 12 + extra
    canvas = Image.new("RGB", (W, H), WHITE)
    g = ImageDraw.Draw(canvas)
    h, w, z = data["truth"]
    n = len(z)

    def text(x, y, s, size=46, style="name", color=INK, right=False, space=None):
        anchor = "rm" if right else "lm"
        f = font(style, size)
        b = g.textbbox((x, y), s, font=f, anchor=anchor)
        assert 0 < b[0] and b[2] < W and 0 < b[1] and b[3] < H, (s, b)
        if space:
            assert b[2] - b[0] <= space, (s, b, space)
        g.text((x, y), s, font=f, fill=color, anchor=anchor)
        return b

    def key(x, label, color):
        g.rounded_rectangle((x, 136, x + 39, 175), 7, color, INK, width=2)
        return text(x + 57, 154, label, 40, "name", SLATE)[2]

    title = data["headline"]
    size = 85
    while font("strong", size).getlength(title) > W - 2 * margin:
        size -= 2
    text(margin - 3, 69, title, size, "strong")
    next_x = key(margin, "Correct merge", GREEN_BG)
    next_x = key(next_x + 65, "Merge error", ORANGE_BG)
    opposite = text(
        W - margin,
        154,
        "Logical grids   ·   " + str(h) + " rows   ×   " + str(w) + " columns",
        40,
        "name",
        SLATE,
        True,
    )
    assert next_x + 30 < opposite[0]
    for position, k in enumerate(keys):
        ix = position % ncols
        iy = position // ncols
        x = margin + ix * (cw + gap)
        y = start + iy * row + (extra if iy else 0)
        g.line((x, y - 14, x + cw, y - 14), INK if not iy else EDGE, 4 if not iy else 3)
        inp = k == "image"
        ref = k == "truth"
        result = None if inp or ref else data["models"][k]
        color = COBALT if k.startswith("hl") else INK
        first = text(x, y + 38, NAMES[k], 48 if not all_models else 45, "strong", color)
        shape = None if inp else data["truth"] if ref else result["structure"]
        if inp:
            msg = f"{source.width} × {source.height} px"
        elif ref:
            msg = f"{n} merges" if n != 1 else "1 merge"
        elif result["exact"]:
            msg = "Exact"
        elif not shape:
            msg = "Invalid"
        else:
            msg = f"{shape[0]} × {shape[1]}"
        last = text(
            x + cw,
            y + 38,
            msg,
            42,
            "name",
            SLATE
            if inp or ref
            else GREEN
            if result["exact"]
            else SLATE
            if shape and shape[:2] == [h, w]
            else ORANGE,
            True,
        )
        assert last[0] > first[2] + 17, (NAMES[k], msg)
        top = y + 84
        bh = row - 213 + (0 if iy else extra)
        if inp:
            factor = min(cw / source.width, bh / source.height)
            dims = round(source.width * factor), round(source.height * factor)
            img = source.resize(dims, Image.Resampling.LANCZOS)
            canvas.paste(img, (x + (cw - img.width) // 2, top + (bh - img.height) // 2))
            caption = data["source"]
        else:
            if shape:
                draw_grid(
                    g, (x, top, x + cw, top + bh), shape, None if ref else data["truth"]
                )
            else:
                text(x + 9, top + bh // 2, "No valid grid", 45, "strong", SLATE)
            if ref:
                caption = f"{h * w - sum(r * c - 1 for i, j, r, c in z)} cells in the annotated table"
            elif not shape:
                caption = "Scored as zero"
            else:
                correct = result["matches"]
                missed = n - correct
                false_positives = len(shape[2]) - correct
                caption = f"{correct}/{n} merges correct"
                if n == 1:
                    caption = (
                        "Header merge recovered"
                        if correct
                        else "Missed the header merge"
                    )
                if false_positives:
                    caption += f"   ·   {false_positives} extra"
                elif missed and n != 1:
                    caption += f"   ·   {missed} missed"
                elif shape[:2] != [h, w]:
                    caption += "   ·   wrong shape"
        text(x, top + bh + 53, caption, 41, "name", SLATE, space=cw)
    return canvas


def render(base=OUT):
    for file in sorted(base.glob("*/predictions.json")):
        data = json.loads(file.read_text())
        source = Image.open(file.with_name("input.png")).convert("L")
        verify(data, np.array(source))
        for flag in (False, True):
            output = file.with_name("all.png" if flag else "comparison.png")
            info = PngInfo()
            info.add_itxt("Title", data["headline"])
            info.add_itxt("Source", data["source"])
            info.add_itxt("Description", data["credit"])
            if data["name"][1:].isdigit() and data["name"].startswith("s"):
                info.add_itxt(
                    "License", "https://github.com/IBM/SynthTabNet/blob/main/LICENSE.md"
                )
            chart(data, source, flag).save(output, optimize=True, pnginfo=info)
        print(file.parent.name, "checked", flush=True)


if __name__ == "__main__":
    render()
