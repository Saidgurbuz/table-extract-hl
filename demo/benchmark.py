"""Render publication tables from the aggregate CSV. No dataset files or network needed."""

import csv
import subprocess
from functools import cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "demo"
W, H = 2240, 1496
INK = "#0f203d"
SLATE = "#405674"
BLUE = "#1845d9"
ICE = "#ebf1ff"
MINT = "#8cf0cd"
EDGE = "#cfd9e5"
WHITE = "#ffffff"
ORDER = (
    "HL 16 KB",
    "HL 1 KB",
    "SLANet Plus (ONNX)",
    "SLANet English mobile",
    "TinyLens Small",
    "TinyLens Base",
    "TATR v1.1-all",
    "TableFormer Fast",
    "TableFormer Accurate",
    "TableFormer V2 preview",
)
FONTS = {
    "strong": "Cantarell:style=Extra Bold",
    "name": "Cantarell:style=Bold",
    "regular": "Cantarell",
    "fig": "Source Code Pro:style=Semibold",
    "num": "Source Code Pro:style=Medium",
}


@cache
def font(style, size):
    filename = subprocess.check_output(["fc-match", "-f", "%{file}", FONTS[style]], text=True)
    return ImageFont.truetype(filename, size)


def read():
    with (ROOT / "docs/comparison.csv").open() as fp:
        items = list(csv.DictReader(fp))
    data = {(r["model"], r["sample"]): r for r in items}
    assert len(data) == len(items)
    for name in ORDER:
        item = data[name, "Equal mean"]
        components = [data[name, k] for k in ("Docling", "SynthTabNet", "PubTabNet")]
        assert int(item["n"]) == sum(int(z["n"]) for z in components) == 2714
        for field in ("exact", "teds", "grits", "merge_f1"):
            assert abs(sum(float(c[field]) for c in components) / 3 - float(item[field])) < 0.011
    for name, file in [("HL 16 KB", "hl16k.py"), ("HL 1 KB", "hl1k.py")]:
        assert (
            int(data[name, "Docling"]["bytes"]) == (ROOT / "table_extract_hl" / file).stat().st_size
        )
    return data


def file_size(n):
    n = int(n)
    if n < 1000000:
        return f"{n:,} B"
    return f"{n / 1e6:.1f} MB"


def render(mode, small=False):
    data = read()
    img = Image.new("RGB", (W, H), WHITE)
    g = ImageDraw.Draw(img)

    def label(x, y, text, sz=52, style="regular", color=INK, right=False, space=0):
        anchor = "rm" if right else "lm"
        face = font(style, sz)
        bounds = g.textbbox((x, y), text, anchor=anchor, font=face)
        assert 0 <= bounds[0] and bounds[2] < W and bounds[3] < H and bounds[1] >= 0, (text, bounds)
        if space:
            assert bounds[2] - bounds[0] < space, (text, bounds, space)
        g.text((x, y), text, anchor=anchor, font=face, fill=color)
        return bounds

    if mode == "benchmark":
        title = "Table structure in 16 KB"
        subtitle = "15,904 bytes of Python, including the learned weights. Runs with NumPy."
        info = "2,714 held-out tables  ·  Docling, SynthTabNet and PubTabNet weighted equally"
        headers = ("Model", "File size", "CPU ms", "TEDS-S", "GriTS-Top", "Exact %")
    elif mode == "benchmark-docling":
        title = "How much of the grid is right?"
        subtitle = "Docling validation  ·  1,215 held-out table images  ·  Structure only"
        info = "Exact requires both counts and every merge. Merge F1 matches whole spans."
        headers = ("Model", "File size", "CPU ms", "TEDS-S", "Merge F1", "Exact %")
    else:
        title = "Which tables are hardest?"
        subtitle = "Exact layouts (%)  ·  One misplaced merge fails the whole grid"
        info = "Mean gives Docling (1,215), SynthTabNet (731) and PubTabNet (768) equal weight."
        headers = ("Model", "File size", "Docling", "SynthTabNet", "PubTabNet", "Mean")
    label(85, 106, title, 106, "strong", space=2040)
    label(90, 217, subtitle, 52, "regular", SLATE, space=W - 176)
    edges = (
        [94, 965, 1250, 1555, 1870, 2142]
        if mode != "benchmark-sources"
        else [94, 960, 1230, 1590, 1940, 2142]
    )
    g.line((92, 290, W - 92, 290), INK, 4)
    for j, h in enumerate(headers):
        label(
            edges[j], 346, h, 47, "name", SLATE, j > 0, edges[j] - edges[j - 1] - 15 if j else 650
        )
    row_y = 402
    height = 94
    rows = []
    for name in ORDER:
        scores = data[name, "Docling" if mode == "benchmark-docling" else "Equal mean"]
        label_name = {
            "HL 16 KB": "Ours · 16 KB",
            "HL 1 KB": "Ours · 1 KB",
            "SLANet Plus (ONNX)": "SLANet Plus",
        }.get(name, name)
        cell = [label_name, file_size(scores["bytes"])]
        if mode == "benchmark-sources":
            cell.extend(
                data[name, ds]["exact"]
                for ds in ("Docling", "SynthTabNet", "PubTabNet", "Equal mean")
            )
        else:
            ms = float(scores["cpu_p50_ms"])
            cell.extend(
                [
                    f"{ms:,.2f}" if ms < 1000 else f"{ms:,.0f}",
                    scores["teds"],
                    scores["merge_f1" if mode == "benchmark-docling" else "grits"],
                    scores["exact"],
                ]
            )
        rows.append(cell)
    for i, cells in enumerate(rows):
        y0 = row_y + i * height
        if i == 0:
            g.rounded_rectangle((60, y0, W - 60, y0 + height), 16, BLUE)
        elif i == 1:
            g.rounded_rectangle((60, y0 + 3, W - 60, y0 + height), 14, ICE)
        else:
            g.line((92, y0 + height, W - 92, y0 + height), EDGE, 2)
        prev = 0
        for j, txt in enumerate(cells):
            size = 52 if j == 0 else 50
            style = ("strong" if i < 2 else "name") if j == 0 else ("fig" if i < 2 else "num")
            clr = (MINT if j == 1 else WHITE) if i == 0 else BLUE if i == 1 else INK
            box = label(edges[j], y0 + height // 2, txt, size, style, clr, j > 0)
            assert box[0] - prev > 24, (cells, box, prev)
            prev = box[2]
    g.line((92, 1342, W - 92, 1342), INK, 4)
    if mode == "benchmark-sources":
        label(92, 1412, info, 44, "name", INK, space=W - 170)
    else:
        label(92, 1407, info, 39, "name", SLATE, space=1515)
        label(W - 92, 1407, "Median time · 1 CPU core", 39, "name", SLATE, True, 525)
    if small:
        # Scale the newly rendered scientific figure for a local legibility check.
        img.thumbnail((1090, 900), Image.Resampling.LANCZOS)
        img.save(ROOT / ".work" / (mode + "-review.png"))
    else:
        img.save(OUT / (mode + ".png"), optimize=True)


if __name__ == "__main__":
    import sys

    for task in ("benchmark", "benchmark-docling", "benchmark-sources"):
        render(task)
        if "--check" in sys.argv:
            render(task, True)
